"""Contact labels and penalty invariants; no simulator or training required."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT/'source/whole_body_tracking/whole_body_tracking/utils'


def load(name):
    spec = importlib.util.spec_from_file_location(name, UTILS/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


labels, terms = load('contact_labels'), load('contact_terms')


class LabelTests(unittest.TestCase):
    def test_initial_flight_is_not_forced_contact(self):
        mask, weight = labels.infer_contacts(np.full((5, 2), .2), 50)
        np.testing.assert_array_equal(mask, 0)
        np.testing.assert_array_equal(weight, 1)

    def test_hysteresis_and_unknown_heights(self):
        h = np.repeat(np.array([0., .02, .04, .02, 0.])[:, None], 2, axis=1)
        mask, weight = labels.infer_contacts(h, 50, transition_seconds=0)
        np.testing.assert_array_equal(mask[:,0], [1, 1, 0, 0, 1])
        self.assertTrue((weight[[1,3]] == 0).all())

    def test_short_flight_is_retained_not_filled(self):
        h = np.zeros((7, 2)); h[3] = .1
        mask, weight = labels.infer_contacts(h, 50)
        self.assertEqual(mask[3].sum(), 0)
        self.assertTrue((weight[3] == 0).all())
        self.assertTrue((mask[[2,4]] == 1).all())

    def test_penetration_is_ignored_not_rewarded(self):
        _, weight = labels.infer_contacts(np.full((5, 2), -.03), 50)
        np.testing.assert_array_equal(weight, 0)

    def test_transition_guard_scales_with_frame_rate(self):
        h = np.zeros((30, 2)); h[15:] = .1
        for fps, expected in [(50, 3), (100, 5)]:
            _, weight = labels.infer_contacts(h, fps, transition_seconds=.02)
            self.assertEqual(int((weight[:,0] == 0).sum()), expected)

    def test_rejects_nonfinite_or_invalid_thresholds(self):
        for kwargs in ({'fps': 0}, {'fps': 50, 'off': float('inf')}, {'fps': 50, 'on': .04, 'off': .03}):
            with self.assertRaises(ValueError):
                labels.infer_contacts(np.zeros((5,2)), **kwargs)

    def test_cylinder_bottom_and_quaternion_sign_invariance(self):
        # Cylinder at z=.04, axis x, radius .01 => bottom z=.03.
        cylinders = np.array([[[0,0,-.06, 1,0,0, .1,.01]]]*2)
        motion = {'body_names': np.array(labels.FOOT_NAMES), 'fps': np.array([50]),
                  'body_pos_w': np.tile([0.,0.,.1], (3,2,1)),
                  'body_quat_w': np.tile([0.,0.,0.,1.], (3,2,1)),
                  'body_lin_vel_w': np.zeros((3,2,3))}
        first = labels.sole_measurements(motion, cylinders)[0]
        np.testing.assert_allclose(first, .03)
        motion['body_quat_w'] *= -1
        np.testing.assert_allclose(labels.sole_measurements(motion, cylinders)[0], first)
        # Rotate foot 90deg about y: cylinder half-length now contributes in z.
        motion['body_quat_w'][:] = [0, np.sqrt(.5), 0, np.sqrt(.5)]
        np.testing.assert_allclose(labels.sole_measurements(motion, cylinders)[0], 0., atol=1e-9)

    def test_segments_are_half_open_and_cover_all_frames(self):
        result = labels.segments(np.array([[1,1],[1,1],[0,1],[0,0]]), 50)
        self.assertEqual([(s['start_frame'],s['end_frame_exclusive']) for s in result], [(0,2),(2,3),(3,4)])

    def test_sidecar_hash_order_and_shape_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            motion, sidecar, urdf = [Path(temp)/x for x in ('motion.npz','contacts.npz','robot.urdf')]
            np.savez(motion, joint_pos=np.zeros((4,29)), fps=np.array([50]))
            urdf.write_text('geometry')
            d = dict(protocol=np.asarray(labels.PROTOCOL), fps=np.array(50.),
                     motion_sha256=np.asarray(labels.sha256(motion)), urdf_sha256=np.asarray(labels.sha256(urdf)),
                     foot_names=np.asarray(labels.FOOT_NAMES), contact_mask=np.ones((4,2)),
                     contact_weight=np.ones((4,2)), sole_clearance_m=np.zeros((4,2)), cylinders=np.zeros((2,7,8)))
            np.savez(sidecar, **d)
            labels.load_labels(sidecar, motion, urdf)
            d['contact_weight'][1,1] = np.nan
            np.savez(sidecar, **d)
            with self.assertRaises(ValueError): labels.load_labels(sidecar,motion,urdf)
            d['contact_weight'][1,1] = 1
            d['foot_names'] = d['foot_names'][::-1]
            np.savez(sidecar, **d)
            with self.assertRaises(ValueError): labels.load_labels(sidecar,motion,urdf)
            d['foot_names'] = np.asarray(labels.FOOT_NAMES)
            np.savez(sidecar, **d)
            urdf.write_text('changed geometry')
            with self.assertRaises(ValueError): labels.load_labels(sidecar,motion,urdf)
            np.savez(motion, joint_pos=np.ones((4,29)),fps=np.array([50]))
            with self.assertRaises(ValueError): labels.load_labels(sidecar,motion)


class PenaltyTests(unittest.TestCase):
    def test_match_mismatch_and_unknown(self):
        target = torch.tensor([[1.,0.],[0.,0.],[1.,1.],[1.,0.]])
        actual = torch.tensor([[True,False],[False,False],[False,False],[False,True]])
        weight = torch.tensor([[1.,1.],[1.,1.],[1.,1.],[0.,0.]])
        value = terms.weighted_mismatch(actual,target,weight)
        torch.testing.assert_close(value,torch.tensor([0.,0.,1.,0.]))
        self.assertTrue(torch.isfinite(value).all())
        # Negative reward coefficient penalizes errors, never rewards ignorance.
        torch.testing.assert_close(-.5*value,torch.tensor([0.,0.,-.5,0.]))

    def test_one_known_foot_does_not_get_double_weight(self):
        actual = torch.tensor([[False,False]])
        target = torch.ones((1,2))
        torch.testing.assert_close(terms.weighted_mismatch(actual,target,torch.tensor([[1.,0.]])),torch.tensor([.5]))


if __name__ == '__main__':
    unittest.main()
