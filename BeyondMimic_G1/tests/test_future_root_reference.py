"""Root reference semantics, metadata guards and portable deployment contract."""
import copy
import importlib.util
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import future_reference_workflow as joint
import root_future_workflow as workflow
from future_root_reference import root_vertical_numpy,root_vertical_torch,recipe,validate_recipe
from play_mujoco import Simulation


class RootTests(unittest.TestCase):
    def test_order_per_env_and_no_wrap(self):
        h=torch.arange(6,dtype=torch.float32)**2;v=torch.arange(6,dtype=torch.float32)*.1;frames=torch.tensor([0,3,5]);off=(1,5,10,20)
        got=root_vertical_torch(h,v,frames,off)
        expected=np.stack([root_vertical_numpy(h.numpy(),v.numpy(),int(t),off) for t in frames])
        np.testing.assert_array_equal(got.numpy(),expected)
        np.testing.assert_allclose(got[0,:4].numpy(),[1,.1,25,.5])
        # Tail clamps both samples without looping, keeps recorded last velocity.
        np.testing.assert_allclose(got[-1].numpy(),[0,.5]*4)
        self.assertEqual(got.shape,(3,8))

    def test_height_origin_invariance_and_velocity_keeps_sign(self):
        h=np.arange(25,dtype=np.float32)*.01;v=np.linspace(-1,1,25,dtype=np.float32)
        a=root_vertical_numpy(h,v,10,(1,5,10,20))
        b=root_vertical_numpy(h+10,v,10,(1,5,10,20))
        np.testing.assert_allclose(a,b,atol=1e-6)
        self.assertLess(a[1],0);self.assertGreater(a[-1],0)

    def test_zero_input_and_single_frame_hold(self):
        h=torch.tensor([3.]);v=torch.tensor([0.]);clock=torch.tensor([0])
        self.assertFalse(root_vertical_torch(h,v,clock,(1,5)).any())
        for enabled in [True,False]:
            self.assertEqual(root_vertical_numpy(h,v,0,(1,5),enabled).shape,(4,))
        z=root_vertical_torch(torch.arange(30.),torch.ones(30),torch.tensor([0,5]),(1,5,10,20),False)
        self.assertEqual(z.shape,(2,8));self.assertFalse(z.any())

    def test_invalid_values_and_clock_rejected(self):
        for frames,off in [(torch.tensor([-1]),(1,)),(torch.tensor([5]),(1,)),(torch.tensor([1.5]),(1,)),(torch.tensor([0]),(0,))]:
            with self.assertRaises(ValueError):root_vertical_torch(torch.zeros(5),torch.zeros(5),frames,off)
        for h,v in [(np.zeros(5),np.zeros(4)),(np.array([np.nan]),np.zeros(1))]:
            with self.assertRaises(ValueError):root_vertical_numpy(h,v,0,(1,))
        with self.assertRaises(ValueError):root_vertical_numpy(np.zeros(5),np.zeros(5),-1,(1,))

    def test_random_reset_torch_numpy_parity(self):
        rng=np.random.default_rng(2);h=rng.normal(size=100).astype('float32');v=rng.normal(size=100).astype('float32');frames=np.r_[0,99,rng.integers(0,100,31)]
        expected=np.stack([root_vertical_numpy(h,v,int(t),(1,5,10,20)) for t in frames])
        np.testing.assert_array_equal(root_vertical_torch(torch.from_numpy(h),torch.from_numpy(v),torch.from_numpy(frames),(1,5,10,20)),expected)

    def test_metadata_guards(self):
        f=joint.recipe('on',50,['j']);r=recipe('on',50)
        validate_recipe(r,f)
        for k,v in [('dimension',7),('axis','body_z'),('features',['absolute_z','vx']),('end_behavior','wrap')]:
            with self.assertRaises(ValueError):validate_recipe({**r,k:v},f)
        with self.assertRaises(ValueError):validate_recipe(r,joint.recipe('on',50,['j'],(.02,.1)))

    def test_resolve_resume_and_reference_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'motion.npz'
            def write(names=['pelvis','torso_link'],nan=False):
                pos=np.zeros((30,2,3),dtype='float32')
                if nan:pos[1,0,2]=np.nan
                np.savez(p,joint_pos=np.zeros((30,29)),joint_names=[f'j{i}' for i in range(29)],fps=[50],body_names=names,body_pos_w=pos,body_lin_vel_w=np.zeros_like(pos))
            write();f=joint.resolve(p);r=workflow.resolve(p,f)
            self.assertEqual(workflow.resolve(p,f,saved={'future_root_reference':r}),r)
            with self.assertRaises(ValueError):workflow.resolve(p,f,'off',{'future_root_reference':r})
            with self.assertRaises(ValueError):workflow.resolve(p,f,saved={'future_reference':f})
            write(nan=True)
            with self.assertRaises(ValueError):workflow.resolve(p,f)
            write(names=['root','torso_link'])
            with self.assertRaises(ValueError):workflow.resolve(p,f)

    def test_legacy_and_new_export_contract(self):
        f=joint.recipe('on',50,[f'j{i}' for i in range(29)]);f['implementation_sha256']=joint.implementation_sha256()
        meta={'control_dt':.02,'joint_names':f['joint_names'],'future_reference':f,'observation_names':joint.expected_policy_names(f)}
        self.assertEqual(workflow.validate_export_metadata(meta),f)
        r=recipe('on',50);r['implementation_sha256']=workflow.implementation_sha256()
        meta.update(future_root_reference=r,observation_names=meta['observation_names']+['future_root_vertical'])
        self.assertEqual(workflow.validate_export_metadata(meta),f)
        wrong=copy.deepcopy(meta);wrong['future_root_reference']['implementation_sha256']='bad'
        with self.assertRaises(ValueError):workflow.validate_export_metadata(wrong)
        wrong=copy.deepcopy(meta);wrong['observation_names']=wrong['observation_names'][:-1]
        with self.assertRaises(ValueError):workflow.validate_export_metadata(wrong)

    def test_real_adapter_body_mapping_and_frame_clock(self):
        names=['whole_body_tracking.utils.future_reference','whole_body_tracking.utils.future_root_reference']
        old={n:sys.modules.get(n) for n in names}
        sys.modules[names[0]]=sys.modules['future_reference'];sys.modules[names[1]]=sys.modules['future_root_reference']
        try:
            spec=importlib.util.spec_from_file_location('root_mdp',ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/future_tracking/root_mdp.py')
            mdp=importlib.util.module_from_spec(spec);spec.loader.exec_module(mdp)
            pos=torch.randn(42,3,3);vel=torch.randn(42,3,3);clock=torch.tensor([0,13,41])
            command=SimpleNamespace(time_steps=clock,cfg=SimpleNamespace(body_names=['torso_link','pelvis']),body_indexes=torch.tensor([2,1]),motion=SimpleNamespace(_body_pos_w=pos,_body_lin_vel_w=vel,fps=np.array([50])))
            env=SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _:command))
            torch.testing.assert_close(mdp.future_root_vertical(env,'motion',(.02,.1,.2,.4),True),root_vertical_torch(pos[:,1,2],vel[:,1,2],clock,(1,5,10,20)))
        finally:
            for n in names:
                if old[n] is None:sys.modules.pop(n,None)
                else:sys.modules[n]=old[n]

    def test_cpu_observation_appends_eight_without_changing_prefix(self):
        sim=Simulation.__new__(Simulation);sim.root_id=sim.anchor_id=sim.ref_anchor=0;sim.ref_future_root=1
        sim.meta={};sim.default=np.zeros(29);sim.previous_action=np.zeros(29);sim.qpos_ids=np.arange(7,36);sim.qvel_ids=np.arange(6,35)
        sim.model=SimpleNamespace(body_ipos=np.zeros((2,3)));sim.data=SimpleNamespace(xmat=np.tile(np.eye(3),(2,1,1)),xpos=np.zeros((2,3)),qvel=np.zeros(35),qpos=np.zeros(36))
        sim.motion={'joint_pos':np.zeros((40,29),dtype='float32'),'joint_vel':np.zeros((40,29),dtype='float32'),'body_pos_w':np.zeros((40,2,3),dtype='float32'),'body_quat_w':np.tile([0,0,0,1.],(40,2,1)),'body_lin_vel_w':np.zeros((40,2,3),dtype='float32')}
        sim.motion['body_pos_w'][:,1,2]=np.arange(40)*.01;sim.motion['body_lin_vel_w'][:,1,2]=np.linspace(-1,1,40)
        sim.future=joint.recipe('on',50,[f'j{i}' for i in range(29)]);sim.root_future=None;prefix=sim.observation(11)
        sim.root_future=recipe('on',50);got=sim.observation(11)
        self.assertEqual(got.shape,(284,));np.testing.assert_array_equal(got[:276],prefix)
        np.testing.assert_array_equal(got[-8:],root_vertical_numpy(sim.motion['body_pos_w'][:,1,2],sim.motion['body_lin_vel_w'][:,1,2],11,(1,5,10,20)))
        sim.root_future['mode']='off';self.assertFalse(sim.observation(11)[-8:].any())


if __name__=='__main__':unittest.main()
