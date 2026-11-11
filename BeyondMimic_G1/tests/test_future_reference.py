"""Future-window time contract, independent Torch/NumPy parity and legacy safety."""
import copy
import io
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import future_reference_workflow as workflow
from future_reference import (OFFSETS_SECONDS, frame_offsets, recipe, validate_recipe,
    joint_delta_torch, joint_delta_numpy, expected_policy_names)
from play_mujoco import Simulation, PortableActor


class WindowTests(unittest.TestCase):
    def test_seconds_use_control_clock_not_video_clock(self):
        self.assertEqual(frame_offsets(OFFSETS_SECONDS,50),(1,5,10,20))
        with self.assertRaises(ValueError): frame_offsets(OFFSETS_SECONDS,30)
        for times in ([],[0],[.1,.02],[.1,.1],[float('nan')],[.021]):
            with self.assertRaises(ValueError): frame_offsets(times,50)

    def test_per_environment_sampling_and_terminal_clamp(self):
        q=torch.arange(45,dtype=torch.float32).reshape(15,3)
        clock=torch.tensor([0,3,13,14])
        before=clock.clone();source=q.clone()
        actual=joint_delta_torch(q,clock,(1,5,10,20))
        expected=np.stack([joint_delta_numpy(q.numpy(),int(i),(1,5,10,20)) for i in clock])
        np.testing.assert_array_equal(actual.numpy(),expected)
        torch.testing.assert_close(actual[0],(q[[1,5,10,14]]-q[0]).flatten())
        self.assertFalse(actual[-1].any())
        torch.testing.assert_close(clock,before);torch.testing.assert_close(q,source)
        # Terminal hold used by the multi-policy dispatcher has one frame.
        self.assertFalse(joint_delta_numpy(q[:1].numpy(),0,(1,5)).any())
        self.assertFalse(joint_delta_torch(q[:1],torch.tensor([0]),(1,5)).any())

    def test_zero_control_same_size_and_no_future_information(self):
        q=torch.randn(36,29);clock=torch.tensor([0,15,35])
        a=joint_delta_torch(q,clock,(1,5,10,20),True)
        b=joint_delta_torch(q,clock,(1,5,10,20),False)
        self.assertEqual(a.shape,b.shape);self.assertEqual(a.shape,(3,116))
        self.assertFalse(b.any());self.assertTrue(a.any())
        np.testing.assert_array_equal(b[0].numpy(),joint_delta_numpy(q.numpy(),0,(1,5,10,20),False))

    def test_invalid_current_clock_fails_instead_of_wrapping(self):
        q=torch.randn(5,29)
        for frames in (torch.tensor([-1]),torch.tensor([5]),torch.tensor([1.5])):
            with self.assertRaises(ValueError): joint_delta_torch(q,frames,(1,))
        for frame in (-1,5,1.5):
            with self.assertRaises(ValueError): joint_delta_numpy(q.numpy(),frame,(1,))

    def test_numpy_matches_torch_with_real_shape_and_random_resets(self):
        rng=np.random.default_rng(42);q=rng.normal(size=(200,29)).astype(np.float32)
        frames=np.r_[rng.integers(0,200,60),199,0]
        np.testing.assert_array_equal(joint_delta_torch(torch.from_numpy(q),torch.from_numpy(frames),(1,5,10,20)).numpy(),
            np.stack([joint_delta_numpy(q,int(i),(1,5,10,20)) for i in frames]))

    def test_metadata_tampering_and_joint_reordering_are_rejected(self):
        meta=recipe('on',50,[f'j{i}' for i in range(29)])
        self.assertEqual(validate_recipe(meta)['dimension'],116)
        for k,v in [('protocol','unknown'),('offsets_frames',[2,5,10,20]),('dimension',117),('end_behavior','wrap')]:
            other={**meta,k:v}
            with self.assertRaises(ValueError): validate_recipe(other)
        with self.assertRaises(ValueError): validate_recipe(meta,60)
        with self.assertRaises(ValueError): validate_recipe(meta,joint_names=list(reversed(meta['joint_names'])))
        self.assertEqual(len(expected_policy_names()),8)
        self.assertEqual(expected_policy_names(meta)[-1],'future_joint_pos')

    def test_resume_inherits_window_and_rejects_method_or_code_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'motion.npz'
            np.savez(p,joint_pos=np.zeros((50,29)),joint_names=np.array([f'j{i}' for i in range(29)]),fps=np.array([50]))
            on=workflow.resolve(p);off=workflow.resolve(p,'off')
            self.assertEqual(on['dimension'],off['dimension'])
            self.assertEqual(workflow.resolve(p,saved={'future_reference':on}),on)
            for args in (dict(mode='off'),dict(offsets=[.02,.1,.2]),):
                with self.assertRaises(ValueError): workflow.resolve(p,saved={'future_reference':on},**args)
            corrupt={**on,'implementation_sha256':'different'}
            with self.assertRaises(ValueError): workflow.resolve(p,saved={'future_reference':corrupt})
            with self.assertRaises(ValueError): workflow.resolve(p,saved={'task':'G1FlatEnvCfg'})

    def test_numpy_joint_names_remain_safe_for_portable_weights_only_load(self):
        names=np.array([f'j{i}' for i in range(29)])
        value=recipe('on',50,names)
        data=io.BytesIO();torch.save({'future_reference':value},data);data.seek(0)
        self.assertEqual(torch.load(data,weights_only=True)['future_reference'],value)

    def test_real_observation_adapter_uses_each_environment_reference_time(self):
        # Execute the actual adapter without importing Isaac's global task registry.
        name='whole_body_tracking.utils.future_reference'
        old=sys.modules.get(name);sys.modules[name]=sys.modules['future_reference']
        try:
            spec=importlib.util.spec_from_file_location('future_mdp',ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/future_tracking/mdp.py')
            mdp=importlib.util.module_from_spec(spec);spec.loader.exec_module(mdp)
            q=torch.randn(42,29);times=torch.tensor([0,13,41])
            command=SimpleNamespace(time_steps=times,motion=SimpleNamespace(joint_pos=q,fps=np.array([50])))
            env=SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _:command))
            torch.testing.assert_close(mdp.future_joint_positions(env,'motion',OFFSETS_SECONDS,True),
                                       joint_delta_torch(q,times,(1,5,10,20)))
        finally:
            if old is None:sys.modules.pop(name,None)
            else:sys.modules[name]=old


class PlaybackTests(unittest.TestCase):
    def test_legacy_layout_remains_supported_and_new_layout_is_checked(self):
        meta=dict(observation_names=expected_policy_names(),control_dt=.02,joint_names=[f'j{i}' for i in range(29)])
        self.assertIsNone(workflow.validate_export_metadata(meta))
        future=recipe('on',50,meta['joint_names']);future['implementation_sha256']=workflow.implementation_sha256()
        meta.update(future_reference=future,observation_names=expected_policy_names(future))
        self.assertEqual(workflow.validate_export_metadata(meta),future)
        meta['observation_names']=expected_policy_names()
        with self.assertRaises(ValueError):workflow.validate_export_metadata(meta)

    def test_simulation_observation_appends_window_without_changing_legacy_prefix(self):
        sim=Simulation.__new__(Simulation)
        sim.root_id=sim.anchor_id=sim.ref_anchor=0
        sim.meta={};sim.default=np.zeros(29);sim.previous_action=np.zeros(29)
        sim.qpos_ids=np.arange(7,36);sim.qvel_ids=np.arange(6,35)
        sim.model=SimpleNamespace(body_ipos=np.zeros((1,3)))
        sim.data=SimpleNamespace(xmat=np.eye(3)[None],xpos=np.zeros((1,3)),qvel=np.zeros(35),qpos=np.zeros(36))
        rng=np.random.default_rng(5)
        sim.motion=dict(joint_pos=rng.normal(size=(40,29)).astype(np.float32),joint_vel=np.zeros((40,29)),
                        body_pos_w=np.zeros((40,1,3)),body_quat_w=np.tile([0,0,0,1.],(40,1,1)))
        sim.future=None;legacy=sim.observation(11)
        self.assertEqual(legacy.shape,(160,))
        sim.future=recipe('on',50,[f'j{i}' for i in range(29)])
        actual=sim.observation(11)
        np.testing.assert_array_equal(actual[:160],legacy)
        np.testing.assert_array_equal(actual[160:],joint_delta_numpy(sim.motion['joint_pos'],11,(1,5,10,20)))
        sim.future['mode']='off';self.assertFalse(sim.observation(11)[160:].any())
        sim.future['mode']='on';self.assertFalse(sim.observation(39)[160:].any())


if __name__=='__main__': unittest.main()
