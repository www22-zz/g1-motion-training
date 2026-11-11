import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from general_motion_retargeting.params import ROBOT_XML_DICT
from general_motion_retargeting.utils.standing_transitions import g1_standing_pose
from general_motion_retargeting.utils.transition_drift import (
    DriftConfig, TransitionKinematics, choose_support, core_interval, repair_transition_drift, smoothstep,
)
from scripts.reduce_transition_drift import main


class TransitionDriftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mj.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1']))
        cls.standing = g1_standing_pose(cls.model)

    def sample(self, fps=30., lifted=False, drift=True):
        n, a, b = 94, 25, 68
        p = np.zeros((n, 3))
        q = np.tile([0., 0., 0., 1.], (n, 1))
        j = np.tile(self.standing, (n, 1))
        p[a:b+1, 0] = .1*smoothstep(np.linspace(0, 1, b-a+1))
        p[b+1:, 0] = .1
        if drift:
            p[:a+1, :2] += smoothstep(np.linspace(1, 0, a+1))[:, None]*[.04, -.025]
            p[b:, :2] += smoothstep(np.linspace(0, 1, n-b))[:, None]*[-.04, .02]
        if lifted:
            leg = self.standing.copy()
            leg[[6, 9, 10]] = [-.4, .8, -.4]
            j[:a+1] = self.standing + smoothstep(np.linspace(0, 1, a+1))[:, None]*(leg-self.standing)
            j[a:b+1] = leg
            j[b:] = leg + smoothstep(np.linspace(0, 1, n-b))[:, None]*(self.standing-leg)
        kin = TransitionKinematics(self.model)
        for i in range(n):
            p[i, 2] = .001 - kin.evaluate(p[i], q[i], j[i])[:, 2].min()
        return {'fps': fps, 'root_pos': p, 'root_rot': q, 'dof_pos': j,
                'standing_transitions': {'original_frame_range_zero_based': [a, b],
                                         'standing_hold_seconds_each': .1}}, a, b

    def test_reduces_bookend_drift_and_preserves_action_and_boundary_samples(self):
        for fps in (30., 60.):
            with self.subTest(fps=fps):
                source, a, b = self.sample(fps)
                original = copy.deepcopy(source)
                out, report, _ = repair_transition_drift(source, self.model)
                self.assertTrue(report['accepted'], report['reasons'])
                for segment in report['segments']:
                    self.assertEqual(len(segment['support_feet']), 2)
                    self.assertGreater(max(segment['before_anchor_displacement_m']), .04)
                    self.assertLess(max(segment['after_anchor_displacement_m']), .005)
                    self.assertGreater(segment['minimum_sole_height_m'], -.00001)
                for key in ('root_pos', 'root_rot', 'dof_pos'):
                    np.testing.assert_array_equal(out[key][a:b+1], source[key][a:b+1])
                    np.testing.assert_array_equal(source[key], original[key])
                    np.testing.assert_array_equal(out[key][a-2:a+1], source[key][a-2:a+1])
                    np.testing.assert_array_equal(out[key][b:b+3], source[key][b:b+3])
                np.testing.assert_array_equal(out['dof_pos'][:, 12:], source['dof_pos'][:, 12:])
                np.testing.assert_array_equal(out['root_rot'], source['root_rot'])

    def test_lifted_foot_is_not_selected_as_support_and_core_is_preserved(self):
        motion, a, b = self.sample(lifted=True)
        out, report, trace = repair_transition_drift(motion, self.model)
        self.assertTrue(report['accepted'], report['reasons'])
        for segment in report['segments']:
            self.assertEqual(segment['support_feet'], ['left_ankle_roll_link'])
            self.assertLess(segment['after_anchor_displacement_m'][0], .008)
        np.testing.assert_array_equal(out['dof_pos'][a:b+1], motion['dof_pos'][a:b+1])
        # The joining right foot remains raised, then lands rather than being clamped.
        self.assertGreater(trace['exit_after_points'][0, 1, :, 2].min(), .02)
        self.assertLess(trace['exit_after_points'][-1, 1, :, 2].min(), .006)

    def test_manual_interval_validation_and_repeated_repair_rejection(self):
        source, a, b = self.sample()
        source.pop('standing_transitions')
        with self.assertRaisesRegex(ValueError, 'metadata'):
            core_interval(source)
        self.assertEqual(core_interval(source, a, b), (a, b))
        with self.assertRaises(ValueError):
            core_interval(source, a, None)
        with self.assertRaises(ValueError):
            core_interval(source, b, a)
        source['transition_drift_repair'] = {}
        with self.assertRaisesRegex(ValueError, 'Already repaired'):
            repair_transition_drift(source, self.model)
        with self.assertRaises(ValueError):
            DriftConfig(settle_seconds=-1).validate()

    def test_rolling_or_airborne_foot_cannot_be_forced_into_full_sole_lock(self):
        source, _, _ = self.sample()
        source['root_pos'][:, 2] += .15
        with self.assertRaisesRegex(ValueError, 'support foot|not grounded'):
            repair_transition_drift(source, self.model, entry_support='both')
        source, _, _ = self.sample()
        source['dof_pos'][:, [4, 10]] += .5
        kin = TransitionKinematics(self.model)
        for i in range(len(source['root_pos'])):
            source['root_pos'][i, 2] = 0
            source['root_pos'][i, 2] = .001-kin.evaluate(source['root_pos'][i], source['root_rot'][i], source['dof_pos'][i])[:, 2].min()
        with self.assertRaisesRegex(ValueError, 'rolling'):
            repair_transition_drift(source, self.model, entry_support='both')

    def test_translation_jacobian_and_leg_jacobian_match_fk(self):
        source, _, _ = self.sample()
        kin = TransitionKinematics(self.model)
        p, q, j = [source[key][0].copy() for key in ('root_pos', 'root_rot', 'dof_pos')]
        _, jac = kin.evaluate(p, q, j, True)
        for column in (0, 1, 2, 3, 8, 14):
            pp, pm, jp, jm = p.copy(), p.copy(), j.copy(), j.copy()
            if column < 3:
                pp[column] += 1e-6
                pm[column] -= 1e-6
            else:
                jp[kin.columns[column-3]] += 1e-6
                jm[kin.columns[column-3]] -= 1e-6
            derivative = (kin.evaluate(pp, q, jp)-kin.evaluate(pm, q, jm))/2e-6
            np.testing.assert_allclose(jac[:, :, column], derivative, atol=1e-8)

    def test_auto_support_releases_a_flat_foot_turning_about_its_center(self):
        source, a, _ = self.sample()
        kin = TransitionKinematics(self.model)
        points = kin.evaluate(source['root_pos'][a], source['root_rot'][a], source['dof_pos'][a]).reshape(2, 4, 3)
        center = points.mean(1)
        rotations = Rotation.from_euler('z', [0., .1, .2]).as_matrix()
        core_points = np.einsum('tij,skj->tski', rotations, points-center[:, None]) + center[None, :, None]
        core_rotations = np.repeat(rotations[:, None], 2, axis=1)
        with self.assertRaisesRegex(ValueError, 'No reliable'):
            choose_support(points, core_points, core_rotations, 30., 'auto', DriftConfig())

    def test_cli_safe_output_and_source_hash(self):
        source, _, _ = self.sample()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out = root/'source.pkl', root/'fixed'
            src.write_bytes(pickle.dumps(source))
            checksum = hashlib.sha256(src.read_bytes()).hexdigest()
            command = ['--motion_file', str(src), '--output', str(out)]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(command), 0)
                self.assertEqual(main(command), 2)
            report = json.loads((out/'report.json').read_text())
            self.assertTrue(report['accepted'])
            self.assertEqual(report['input_sha256'][str(src)], checksum)
            self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(), checksum)
            self.assertEqual(hashlib.sha256((out/'motion.pkl').read_bytes()).hexdigest(), report['output_sha256'])


if __name__ == '__main__':
    unittest.main()
