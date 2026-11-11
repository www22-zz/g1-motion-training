"""Future contact state/unknown semantics, artifact identity and clock guards."""
import copy
import importlib.util
import json
from pathlib import Path
import sys,tempfile,unittest
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import future_reference_workflow as joint
import root_future_workflow as root
import contact_future_workflow as workflow
from future_contact_reference import contact_window_numpy,contact_window_torch,recipe,validate_recipe,data_sha256
from contact_labels import sha256,PROTOCOL


class ContactWindowTests(unittest.TestCase):
    def test_states_weights_order_and_unknown_is_not_flight(self):
        mask=np.array([[1,1],[1,0],[0,1],[1,1]],dtype='float32');weight=np.ones_like(mask);weight[2,1]=0
        actual=contact_window_numpy(mask,weight,0,(1,2,5))
        np.testing.assert_array_equal(actual,[1,0,1,1,0,.5,1,0,1,1,1,1])
        np.testing.assert_array_equal(contact_window_torch(torch.from_numpy(mask),torch.from_numpy(weight),torch.tensor([0]),(1,2,5))[0],actual)

    def test_per_env_random_resets_and_terminal_clamping(self):
        rng=np.random.default_rng(4);mask=rng.integers(0,2,(100,2)).astype('float32');weight=rng.choice([0.,.25,1.],(100,2)).astype('float32');frames=np.r_[0,99,rng.integers(0,100,30)];off=(1,5,10,20)
        actual=contact_window_torch(torch.from_numpy(mask),torch.from_numpy(weight),torch.from_numpy(frames),off).numpy()
        expected=np.stack([contact_window_numpy(mask,weight,int(i),off) for i in frames]);np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(actual[1],np.tile(np.r_[np.where(weight[-1]>0,mask[-1],.5),weight[-1]],4))
        self.assertEqual(actual.shape,(32,16))

    def test_unknown_raw_labels_cannot_leak(self):
        w=np.zeros((25,2),dtype='float32');a=np.zeros_like(w);b=np.ones_like(w)
        np.testing.assert_array_equal(contact_window_numpy(a,w,0,(1,5,10,20)),contact_window_numpy(b,w,0,(1,5,10,20)))
        self.assertTrue((contact_window_numpy(a,w,0,(1,))[0:2]==.5).all())

    def test_zero_control_same_size_and_single_frame_hold(self):
        c=np.ones((1,2),dtype='float32');w=np.ones_like(c)
        np.testing.assert_array_equal(contact_window_numpy(c,w,0,(1,5)),[1,1,1,1]*2)
        z=contact_window_torch(torch.from_numpy(c),torch.from_numpy(w),torch.tensor([0]),(1,5,10,20),False)
        self.assertEqual(z.shape,(1,16));self.assertFalse(z.any())
        np.testing.assert_array_equal(z[0],contact_window_numpy(c,w,0,(1,5,10,20),False))

    def test_invalid_labels_and_clocks_rejected(self):
        c=np.zeros((5,2),dtype='float32');w=np.ones_like(c)
        for mask,weight in [(c[:,:1],w),(c+2,w),(c,w*-1),(c,w*np.nan),(c,w*2)]:
            with self.assertRaises(ValueError):contact_window_numpy(mask,weight,0,(1,))
        for frame,off in [(-1,(1,)),(5,(1,)),(1.5,(1,)),(0,(0,)),(0,(1.5,))]:
            with self.assertRaises(ValueError):contact_window_numpy(c,w,frame,off)
        with self.assertRaises(ValueError):contact_window_torch(torch.from_numpy(c),torch.from_numpy(w),torch.tensor([-1]),(1,))

    def test_metadata_layout_and_clock_guard(self):
        f=joint.recipe('on',50,['j']);s=recipe('on',50);validate_recipe(s,f)
        for key,value in [('dimension',15),('unknown_state',0),('foot_names',list(reversed(s['foot_names']))),('end_behavior','wrap')]:
            with self.assertRaises(ValueError):validate_recipe({**s,key:value},f)
        with self.assertRaises(ValueError):validate_recipe(s,joint.recipe('on',50,['j'],(.02,.1)))

    def fixture(self,p):
        m=p/'motion.npz';labels=p/'contacts.npz';n=30
        np.savez(m,joint_pos=np.zeros((n,29),dtype='float32'),joint_names=[f'j{i}' for i in range(29)],fps=[50],body_names=['pelvis'],body_pos_w=np.zeros((n,1,3)),body_lin_vel_w=np.zeros((n,1,3)))
        c=np.zeros((n,2),dtype='float32');w=np.ones_like(c);w[5,0]=0
        np.savez(labels,protocol=PROTOCOL,motion_sha256=sha256(m),urdf_sha256=sha256(workflow.URDF),fps=50.,foot_names=['left_ankle_roll_link','right_ankle_roll_link'],contact_mask=c,contact_weight=w,sole_clearance_m=np.ones_like(c)*.04,cylinders=np.zeros((2,7,8)))
        f=joint.resolve(m);r=root.resolve(m,f);s=workflow.resolve(m,labels,f)
        return m,labels,f,r,s,{'mask':torch.from_numpy(c),'weight':torch.from_numpy(w)}

    def test_resume_requires_same_labels_mode_and_identity(self):
        with tempfile.TemporaryDirectory() as t:
            m,l,f,r,s,payload=self.fixture(Path(t))
            self.assertEqual(workflow.resolve(m,l,f,saved={'future_contact_reference':s}),s)
            with self.assertRaises(ValueError):workflow.resolve(m,l,f,mode='off',saved={'future_contact_reference':s})
            with self.assertRaises(ValueError):workflow.resolve(m,l,f,saved={'future_reference':f})
            broken={**s,'implementation_sha256':'bad'}
            with self.assertRaises(ValueError):workflow.resolve(m,l,f,saved={'future_contact_reference':broken})

    def test_portable_data_digest_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as t:
            _,_,_,_,s,payload=self.fixture(Path(t));workflow.validate_payload(s,payload)
            bad=copy.deepcopy(payload);bad['mask'][0,0]=1
            with self.assertRaises(ValueError):workflow.validate_payload(s,bad)
            with self.assertRaises(ValueError):workflow.validate_payload(s,None)
            bad=copy.deepcopy(payload);bad['weight']=bad['weight'][:-1]
            with self.assertRaises(ValueError):workflow.validate_payload(s,bad)

    def test_export_layout_and_source_hash_guards(self):
        with tempfile.TemporaryDirectory() as t:
            m,l,f,r,s,payload=self.fixture(Path(t))
            meta={'control_dt':.02,'joint_names':f['joint_names'],'future_reference':f,'future_root_reference':r,'future_contact_reference':s,'observation_names':joint.expected_policy_names(f)+['future_root_vertical','future_foot_contact'],'motion_sha256':sha256(m),'contact_labels_sha256':sha256(l)}
            workflow.validate_export_metadata(meta)
            for key,value in [('motion_sha256','0'*64),('contact_labels_sha256','0'*64),('observation_names',meta['observation_names'][:-1])]:
                with self.assertRaises(ValueError):workflow.validate_export_metadata({**meta,key:value})
            legacy={**meta,'future_contact_reference':None,'observation_names':meta['observation_names'][:-1]};workflow.validate_export_metadata(legacy)

    def test_actual_adapter_reads_reference_not_simulated_contacts(self):
        aliases=['whole_body_tracking.utils.future_reference','whole_body_tracking.utils.future_contact_reference'];old={k:sys.modules.get(k) for k in aliases}
        sys.modules[aliases[0]]=sys.modules['future_reference'];sys.modules[aliases[1]]=sys.modules['future_contact_reference']
        try:
            spec=importlib.util.spec_from_file_location('contact_window_mdp',ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/future_tracking/contact_mdp.py');mdp=importlib.util.module_from_spec(spec);spec.loader.exec_module(mdp)
            c=torch.randint(0,2,(40,2)).float();w=torch.ones_like(c);w[5]=0;frames=torch.tensor([0,12,39]);command=SimpleNamespace(time_steps=frames,motion=SimpleNamespace(fps=np.array([50])),contact_mask=c,contact_weight=w)
            env=SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _:command))
            actual=mdp.future_foot_contact(env,'motion',(.02,.1,.2,.4),True)
            torch.testing.assert_close(actual,contact_window_torch(c,w,frames,(1,5,10,20)))
        finally:
            for k in aliases:
                if old[k] is None:sys.modules.pop(k,None)
                else:sys.modules[k]=old[k]

    @unittest.skip('Multi-expert scheduler is outside this single-expert handoff')
    def test_scheduler_hold_slices_its_contact_reference(self):
        from mujoco_scheduler import standing_copy
        motion={k:np.zeros((5,1,3)) for k in ('body_pos_w','body_lin_vel_w','body_ang_vel_w')}
        motion.update(joint_pos=np.zeros((5,29)),joint_vel=np.ones((5,29)),body_quat_w=np.zeros((5,1,4)))
        payload={'mask':np.array([[1,1],[0,0],[1,0],[0,1],[1,1]],dtype='float32'),'weight':np.ones((5,2),dtype='float32')}
        sim=SimpleNamespace(motion=motion,previous_action=np.zeros(29),contact_future=recipe('on',50),future_contact_data=payload)
        held=standing_copy(sim,3)
        self.assertEqual(len(held.motion['joint_pos']),1)
        np.testing.assert_array_equal(contact_window_numpy(held.future_contact_data['mask'],held.future_contact_data['weight'],0,(1,5)),[0,1,1,1]*2)
        held.future_contact_data['mask'][0,0]=1
        self.assertEqual(sim.future_contact_data['mask'][3,0],0)


if __name__=='__main__':unittest.main()
