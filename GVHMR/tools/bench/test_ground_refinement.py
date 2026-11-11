"""Physical-time, flight preservation and rejection tests without model weights."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from hmr4d.model.gvhmr.utils.ground_refinement import (
    COCO_IDS, SMPL_IDS, GroundRefinementConfig, infer_contacts, project, refine_trajectory,
)


def sequence(fps=30, jumping=True):
    n = fps*3
    time = np.arange(n)/fps
    joints = np.zeros((n, 22, 3))
    joints[..., 1] = .8
    for j, y in [(1, .8), (2, .8), (4, .45), (5, .45), (7, .10), (8, .10),
                 (10, .02), (11, .02), (16, 1.3), (17, 1.3), (18, 1.),
                 (19, 1.), (20, .85), (21, .85)]:
        joints[:, j, 1] = y
        joints[:, j, 0] = -.12 if j in (1, 4, 7, 10, 16, 18, 20) else .12
    flight = (time > 1) & (time < 1.6) if jumping else np.zeros(n, bool)
    height = np.zeros(n)
    height[flight] = .3*np.sin(np.pi*(time[flight]-1)/.6)
    joints[..., 1] += height[:, None]
    rotation, camera = np.diag([1., -1., -1.]), np.array([0., 1., 5.])
    intrinsics = np.array([[1000., 0, 320], [0, 1000, 240], [0, 0, 1.]])
    kp = np.zeros((n, 17, 3));kp[..., 2] = 1
    kp[:, COCO_IDS, :2] = project(joints[:, SMPL_IDS], rotation, camera, intrinsics)
    stationary = np.full((n, 6), .95);stationary[flight] = .01
    drifting = joints.copy();drifting[..., 1] += (.1*time)[:, None]
    return joints, drifting, kp, stationary, rotation, camera, intrinsics, flight


class GroundTests(unittest.TestCase):
    def refine(self, fps=30, jumping=True, **kwargs):
        true, drifting, kp, stationary, rotation, camera, intrinsics, flight = sequence(fps, jumping)
        delta, report, trace = refine_trajectory(drifting, kp, stationary, rotation, camera,
                                                intrinsics, fps, 300, **kwargs)
        return true, drifting, delta, report, trace, flight

    def test_recovers_vertical_drift_and_preserves_true_jump(self):
        true, drifting, delta, report, trace, flight = self.refine()
        self.assertTrue(report['accepted'], report)
        self.assertLess(report['after_contact_error_m'], .02)
        self.assertLess(report['after_reprojection_px'], report['before_reprojection_px'])
        corrected = drifting+delta[:, None]
        self.assertLess(np.mean(np.abs(corrected[:, 10, 1]-true[:, 10, 1])), .025)
        self.assertGreater(corrected[flight, 10, 1].max(), .25)
        self.assertTrue((trace['contact_weights'][flight] == 0).all())

    def test_jump_apex_does_not_become_support_even_if_network_is_confident(self):
        _, _, kp, probabilities, _, _, _, flight = sequence()
        probabilities[:] = .99
        result = infer_contacts(kp, probabilities, 300, 30)
        self.assertFalse(result['weights'][45].any(), 'Slow foot at elevated apex is not ground support')

    def test_missing_evidence_returns_unchanged_trajectory(self):
        _, drifting, kp, probabilities, rotation, camera, K, _ = sequence()
        kp[..., 2] = 0
        delta, report, trace = refine_trajectory(drifting, kp, probabilities, rotation, camera, K, 30, 300)
        self.assertFalse(report['accepted'])
        self.assertFalse(delta.any())
        self.assertEqual(report['reason'], 'insufficient_contact_evidence')
        self.assertFalse(trace['known'].any())

    def test_single_leg_support_does_not_pull_raised_foot_to_floor(self):
        _, _, kp, probabilities, _, _, _, _ = sequence(jumping=False)
        kp[:, 15, 1] -= 50
        probabilities[:, :2] = .1
        result = infer_contacts(kp, probabilities, 300, 30)
        self.assertFalse(result['weights'][:, 0].any())
        self.assertTrue((result['weights'][:, 1] > 0).all())
        self.assertFalse(result['airborne'].any())

    def test_dense_side_observations_do_not_replace_body17(self):
        _, _, kp, probabilities, _, _, _, _ = sequence(jumping=False)
        dense = np.concatenate([kp, np.zeros((len(kp), 6, 3))], axis=1)
        for ids, ankle in [([17, 18, 19], 15), ([20, 21, 22], 16)]:
            dense[:, ids] = kp[:, [ankle]]
        original = kp.copy()
        result = self.refine(jumping=False, contact_keypoints=dense)
        self.assertTrue(result[3]['accepted'], result[3])
        np.testing.assert_array_equal(kp, original)
        self.assertEqual(result[3]['contact_landmarks'], 'COCO23')

    def test_contacts_alone_cannot_override_missing_body_observations(self):
        _, drifting, kp, probabilities, rotation, camera, K, _ = sequence(jumping=False)
        dense = np.concatenate([kp.copy(), np.zeros((len(kp), 6, 3))], axis=1)
        for ids, ankle in [([17, 18, 19], 15), ([20, 21, 22], 16)]: dense[:, ids] = kp[:, [ankle]]
        kp[..., 2] = 0
        delta, report, _ = refine_trajectory(drifting, kp, probabilities, rotation, camera, K, 30, 300,
                                              contact_keypoints=dense)
        self.assertFalse(delta.any())
        self.assertEqual(report['reason'], 'insufficient_body_projection_evidence')

    def test_camera_behind_body_cannot_publish_a_correction(self):
        _, drifting, kp, probabilities, rotation, camera, K, _ = sequence(jumping=False)
        camera[2] = -5
        delta, report, _ = refine_trajectory(drifting, kp, probabilities, rotation, camera, K, 30, 300)
        self.assertFalse(delta.any())
        self.assertEqual(report['reason'], 'invalid_camera_depth')

    def test_physical_time_is_consistent_at_30_and_60_hz(self):
        a, b = self.refine(30), self.refine(60)
        self.assertTrue(a[3]['accepted'], a[3]);self.assertTrue(b[3]['accepted'], b[3])
        np.testing.assert_allclose(a[2][10:-10], b[2][20:-20:2], atol=.012)

    def test_rejected_proposal_is_not_applied(self):
        def failed(fun, start, **kwargs):
            return SimpleNamespace(x=np.ones_like(start)*2, success=False, message='failed', nfev=1)
        with patch('hmr4d.model.gvhmr.utils.ground_refinement.least_squares', failed):
            _, _, delta, report, _, _ = self.refine()
        self.assertFalse(report['accepted']);self.assertFalse(delta.any())
        self.assertIn('solver_did_not_converge', report['reason'])

    def test_bad_timebase_nonfinite_observations_and_invalid_rotation_fail(self):
        _, drifting, kp, probabilities, rotation, camera, K, _ = sequence()
        for fps in (0, -1, float('nan')):
            with self.assertRaises(ValueError): infer_contacts(kp, probabilities, 300, fps)
        for cfg in (GroundRefinementConfig(contact_sigma_m=0), GroundRefinementConfig(contact_threshold=2)):
            with self.assertRaises(ValueError): cfg.validate()
        with self.assertRaises(ValueError):
            refine_trajectory(drifting, kp, probabilities, rotation*2, camera, K, 30, 300)
        kp[0, 15, 0] = np.nan
        with self.assertRaises(ValueError):
            refine_trajectory(drifting, kp, probabilities, rotation, camera, K, 30, 300)


if __name__ == '__main__':
    unittest.main()
