import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch

from general_motion_retargeting.params import ROBOT_XML_DICT
from general_motion_retargeting.utils.auto_grounding import auto_ground_motion, load_video_evidence
from general_motion_retargeting.utils.foot_grounding import SoleKinematics
from general_motion_retargeting.utils.standing_transitions import g1_standing_pose


class AutoGroundingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mj.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1']))

    def fixture(self, folder, n=36, fps=30., static=True):
        folder = Path(folder)
        (folder / 'preprocess').mkdir()
        keypoints = torch.zeros(n, 17, 3)
        keypoints[..., 2] = .9
        keypoints[:, 0, 1] = 500
        keypoints[:, [11, 12], 1] = 700
        keypoints[:, [15, 16], 1] = 900
        stationary = torch.full((1, n, 6), .9)
        source = folder / 'hmr4d_results.pt'
        torch.save({'smpl_params_global': {'transl': torch.zeros(n, 3)}, 'fps': fps}, source)
        torch.save({'net_outputs': {'static_conf_logits': torch.logit(stationary)},
                    'inference_fps': fps}, folder / 'hmr4d_results_raw.pt')
        torch.save(keypoints, folder / 'preprocess/vitpose.pt')
        (folder / 'video_timing.json').write_text(json.dumps(
            {'signature': {'settings': {'static_cam': static}}}))
        q = np.tile([0., 0., 0., 1.], (n, 1))
        j = np.tile(g1_standing_pose(self.model), (n, 1))
        p = np.zeros((n, 3))
        p[:, 2] = .121 - SoleKinematics(self.model).evaluate(p[0], q[0], j[0])[:, 2].min()
        return source, {'fps': fps, 'root_pos': p, 'root_rot': q, 'dof_pos': j, 'robot': 'unitree_g1'}, keypoints, stationary

    def test_default_removes_float_with_no_manual_contacts_and_keeps_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, motion, _, _ = self.fixture(tmp)
            original = copy.deepcopy(motion)
            output, report, trace = auto_ground_motion(motion, self.model, source)
            self.assertEqual(report['status'], 'applied', report)
            self.assertLess(report['after']['support_height_p95_m'], .003)
            self.assertTrue(output['foot_grounding']['accepted'])
            for key in ('root_pos', 'root_rot', 'dof_pos'):
                np.testing.assert_array_equal(motion[key], original[key])
            np.testing.assert_array_equal(output['dof_pos'][:, 12:], original['dof_pos'][:, 12:])
            self.assertFalse(trace['airborne'].any())

    def test_flight_and_missing_tracks_do_not_become_contact(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, motion, keypoints, stationary = self.fixture(tmp, n=48)
            flight = slice(18, 30)
            keypoints[flight, [15, 16], 1] = 800
            stationary[:, flight] = .01
            arc = .12 * np.sin(np.linspace(.1, np.pi - .1, 12))
            motion['root_pos'][flight, 2] += arc
            keypoints[36:39, [15, 16], 2] = 0
            torch.save(keypoints, source.parent / 'preprocess/vitpose.pt')
            torch.save({'net_outputs': {'static_conf_logits': torch.logit(stationary)},
                        'inference_fps': 30.}, source.parent / 'hmr4d_results_raw.pt')
            out, report, trace = auto_ground_motion(motion, self.model, source)
            self.assertEqual(report['status'], 'applied', report)
            self.assertTrue(trace['airborne'][flight].all())
            self.assertFalse(trace['support_weights'][flight].any())
            self.assertFalse(trace['support_weights'][36:39].any())
            np.testing.assert_array_equal(out['dof_pos'][flight], motion['dof_pos'][flight])
            heights = trace['after_sole_points'][flight, :, 2].min(1)
            np.testing.assert_allclose(heights, arc + .001, atol=.004)
            self.assertGreater(heights.max(), .11)

    def test_unsupported_camera_and_disabled_modes_keep_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, motion, _, _ = self.fixture(tmp, static=False)
            for mode, reason in [('auto', 'fixed_camera_not_confirmed'), ('off', 'disabled')]:
                out, report, trace = auto_ground_motion(motion, self.model, source, mode=mode)
                self.assertIs(out, motion)
                self.assertEqual(report['status'], 'skipped')
                self.assertEqual(report['reason'], reason)
                self.assertEqual(trace, {})
            _, report, _ = auto_ground_motion(motion, self.model, source, flat_ground=False,
                                              static_camera=True)
            self.assertEqual(report['reason'], 'nonflat_scene_declared')

    def test_unreliable_floor_and_timing_are_not_silently_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, motion, k, _ = self.fixture(tmp)
            k[:, [15, 16], 1] += torch.linspace(0, 150, len(k))[:, None]
            torch.save(k, source.parent / 'preprocess/vitpose.pt')
            with self.assertRaisesRegex(ValueError, 'flat_upright'):
                load_video_evidence(source)
            prediction = torch.load(source, weights_only=True)
            prediction['fps'] = 60.
            torch.save(prediction, source)
            with self.assertRaisesRegex(ValueError, 'timing_mismatch'):
                load_video_evidence(source)

    def test_rejected_proposal_never_replaces_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, motion, _, _ = self.fixture(tmp)
            solver = {'accepted': False, 'reasons': ['support_still_floating']}
            with patch('general_motion_retargeting.utils.auto_grounding.ground_motion',
                       return_value=({'invalid': True}, solver, {'diagnostic': np.zeros(1)})):
                out, report, _ = auto_ground_motion(motion, self.model, source)
            self.assertIs(out, motion)
            self.assertEqual(report['status'], 'rejected')
            self.assertFalse(report['accepted'])


if __name__ == '__main__':
    unittest.main()
