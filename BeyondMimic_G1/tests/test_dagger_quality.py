"""Check quality metric units, alignment and lag sign on known trajectories."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from multiteacher_dagger.compare_quality import summarize, paired_metrics


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.dt = .02
        self.joints = ['left_knee_joint', 'left_shoulder_pitch_joint', 'waist_yaw_joint']
        self.bodies = ['pelvis', 'left_wrist_yaw_link', 'right_wrist_yaw_link',
                       'left_ankle_roll_link', 'right_ankle_roll_link']
        n = 300
        t = np.arange(n)
        q = np.stack([.4*np.sin(.035*t+.00025*t*t+i) for i in range(3)], axis=-1)
        p = np.repeat(np.array([[[0., 0., .8], [0., .2, 1.1], [0., -.2, 1.1],
                                [0., .1, .05], [0., -.1, .05]]]), n, axis=0)
        rotations = np.repeat(np.eye(3)[None], n, axis=0)
        self.trace = {'frame': np.arange(n), 'q': q.copy(), 'q_ref': q.copy(),
                      'qd': np.gradient(q, self.dt, axis=0), 'qd_ref': np.gradient(q, self.dt, axis=0),
                      'p': p.copy(), 'p_ref': p.copy(), 'root_R': rotations.copy(),
                      'root_R_ref': rotations.copy(), 'contact': np.ones((n, 2), dtype=bool),
                      'contact_ref': np.ones((n, 2)), 'contact_weight': np.ones((n, 2))}

    def test_identical_motion_has_zero_error_and_unit_amplitude(self):
        r = summarize(self.trace, self.joints, self.bodies, self.dt)
        for key in ('joint_rmse_deg', 'body_heading_aligned_mean_cm', 'root_height_mae_cm',
                    'root_orientation_mean_deg', 'reference_contact_mismatch_fraction', 'best_motion_lag_ms'):
            self.assertAlmostEqual(r[key], 0.)
        self.assertAlmostEqual(r['reference_amplitude_gain_median'], 1.)

    def test_translation_and_yaw_removed_only_from_body_pose_metric(self):
        trace = copy.deepcopy(self.trace)
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        trace['p'] = trace['p'] @ rotation.T+np.array([5., 2., 0.])
        trace['root_R'][:] = rotation
        r = summarize(trace, self.joints, self.bodies, self.dt)
        self.assertAlmostEqual(r['body_heading_aligned_mean_cm'], 0., places=10)
        self.assertAlmostEqual(r['root_orientation_mean_deg'], 90.)
        self.assertGreater(r['root_planar_error_mean_cm'], 500.)

    def test_reduced_amplitude_and_positive_delay_are_detected(self):
        reduced = copy.deepcopy(self.trace)
        reduced['q'] *= .5
        r = paired_metrics(reduced, self.trace, self.joints)
        self.assertAlmostEqual(r['student_expert_amplitude_ratio_median'], .5)
        delayed = copy.deepcopy(self.trace)
        delayed['q'] = np.concatenate([self.trace['q'][[0, 0, 0]], self.trace['q'][:-3]])
        r = summarize(delayed, self.joints, self.bodies, self.dt)
        self.assertAlmostEqual(r['best_motion_lag_ms'], 60.)


if __name__ == '__main__':
    unittest.main()
