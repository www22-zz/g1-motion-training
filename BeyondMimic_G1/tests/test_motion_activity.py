"""Activity detection edge cases and duration/sampling-independent diagnostics."""
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import motion_activity_workflow as workflow
from motion_activity import ActivityConfig, ActivityStatistics, infer_activity


def reference(seconds=5, fps=50):
    n = int(seconds*fps)
    positions = np.zeros((n, 5, 3))
    positions[:, 1, 0] = .5
    return dict(fps=np.asarray(fps), joint_pos=np.zeros((n, 4)),
        joint_names=np.array(['left_shoulder_pitch_joint', 'right_hip_pitch_joint',
                              'waist_yaw_joint', 'left_knee_joint']),
        body_pos_w=positions, body_quat_w=np.tile([0., 0., 0., 1.], (n, 5, 1)),
        body_names=np.array(['pelvis', 'left_wrist_yaw_link', 'right_ankle_roll_link',
                             'left_knee_link', 'torso_link']), quaternion_order=np.asarray('xyzw'))


class ActivityTests(unittest.TestCase):
    def test_static_pose_and_small_reconstruction_noise(self):
        motion = reference()
        # A held crouch is static too; detection does not assume standing joints=0.
        motion['joint_pos'][:] = .8
        t = np.arange(250)/50
        motion['joint_pos'] += .002*np.sin(t[:, None]*6)
        motion['body_pos_w'] += .0005*np.sin(t[:, None, None]*6)
        self.assertFalse(infer_activity(motion)['moving'].any())

    def test_stationary_root_arm_only_motion_and_brief_apex(self):
        motion = reference()
        t = np.arange(250)/50
        angle = np.zeros(250)
        active = (t >= 1) & (t <= 3)
        angle[active] = .7*(1-np.cos(np.pi*(t[active]-1)))
        motion['joint_pos'][:, 0] = angle
        labels = infer_activity(motion)['moving']
        self.assertTrue(labels[70:145].all(), 'Limb-only motion/apex must not become static')
        self.assertFalse(labels[:25].any())
        self.assertFalse(labels[-25:].any())

    def test_translation_with_fixed_joints(self):
        motion = reference()
        motion['body_pos_w'][:, :, 0] += np.arange(250)[:, None]/50*.1
        self.assertTrue(infer_activity(motion)['moving'].all())

    def test_root_turn_and_quaternion_sign_equivalence(self):
        motion = reference()
        angle = np.arange(250)/50*.4
        quat = np.c_[np.zeros((250, 2)), np.sin(angle/2), np.cos(angle/2)]
        motion['body_quat_w'][:] = quat[:, None]
        self.assertTrue(infer_activity(motion)['moving'].all())
        static = reference()
        static['body_quat_w'][::2] *= -1
        self.assertFalse(infer_activity(static)['moving'].any())

    def test_short_pause_bridged_but_long_pose_hold_preserved(self):
        motion = reference(8)
        velocity = np.zeros(400)
        velocity[40:100] = .8
        velocity[108:160] = -.8
        velocity[240:310] = .8
        motion['joint_pos'][:, 0] = np.cumsum(velocity)/50
        mask = infer_activity(motion)['moving']
        self.assertTrue(mask[100:108].all())
        self.assertFalse(mask[200:225].any())

    def test_framerate_and_invalid_inputs(self):
        for fps in (25, 50, 100):
            motion = reference(fps=fps)
            motion['joint_pos'][:, 0] = np.arange(5*fps)/fps
            self.assertTrue(infer_activity(motion)['moving'].all())
        with self.assertRaises(ValueError):
            infer_activity(reference(), ActivityConfig(root_linear_off=.2))
        motion = reference(); motion['joint_pos'][10, 0] = np.nan
        with self.assertRaises(ValueError):
            infer_activity(motion)

    def test_statistics_separate_duration_sampling_failure_and_coverage(self):
        stats = ActivityStatistics([False]*100+[True]*3)
        # One moving phase is oversampled; its per-frame weight must stay the same.
        stats.add(np.array([100]*100+[101]), np.array([.1]*100+[.3]),
                  np.array([.01]*100+[.09]), np.zeros(101, dtype=bool))
        stats.add(np.array([102]), np.array([0.]), np.array([0.]), np.array([True]))
        result = stats.summary()
        self.assertAlmostEqual(result['moving_position_error_m'], .2)
        self.assertAlmostEqual(result['moving_position_mse_m2'], .05)
        self.assertEqual(result['moving_failures'], 1)
        self.assertEqual(result['moving_frame_coverage'], 2/3)
        self.assertNotIn('static_position_error_m', result)
        self.assertEqual(result['static_frame_coverage'], 0)

    def test_cache_reuse_changed_reference_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'MOTION_DATA_ROOT': folder}):
            motion = Path(folder)/'sample'/'beyondmimic'/'motion.npz'
            motion.parent.mkdir(parents=True)
            data = reference(); np.savez(motion, **data)
            with redirect_stdout(io.StringIO()):
                first = workflow.ensure_activity_labels(motion)
                before = first.stat().st_mtime_ns
                self.assertEqual(first, workflow.ensure_activity_labels(motion))
                self.assertEqual(before, first.stat().st_mtime_ns)
                data['joint_pos'][:, 0] = np.arange(250)/50
                np.savez(motion, **data)
                second = workflow.ensure_activity_labels(motion)
                self.assertNotEqual(first, second)
                self.assertTrue(first.exists())
                second.write_bytes(second.read_bytes()+b'corrupt')
                with self.assertRaisesRegex(ValueError, 'changed'):
                    workflow.ensure_activity_labels(motion)


if __name__ == '__main__':
    unittest.main()
