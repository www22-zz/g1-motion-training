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

from general_motion_retargeting.params import ROBOT_XML_DICT
from general_motion_retargeting.utils.foot_grounding import (
    GroundingConfig, SoleKinematics, align_evidence, ground_motion, image_contacts,
)
from general_motion_retargeting.utils.standing_transitions import g1_standing_pose
from scripts.ground_feet import main


class FootGroundingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mj.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1']))
        cls.standing = g1_standing_pose(cls.model)

    def sample(self, n=24, fps=30.):
        j = np.tile(self.standing, (n, 1))
        q = np.tile([0., 0., 0., 1.], (n, 1))
        p = np.zeros((n, 3))
        kin = SoleKinematics(self.model)
        p[:, 2] = .001 - kin.evaluate(p[0], q[0], j[0])[:, 2].min() + .12
        motion = {'root_pos': p, 'root_rot': q, 'dof_pos': j, 'fps': fps}
        evidence = {'support_weights': np.ones((n, 2)), 'flat_weights': np.ones((n, 2)),
                    'airborne': np.zeros(n, dtype=bool)}
        return motion, evidence

    def test_removes_global_float_preserves_upper_body_and_input(self):
        motion, evidence = self.sample()
        original = copy.deepcopy(motion)
        out, report, _ = ground_motion(motion, self.model, evidence)
        self.assertTrue(report['accepted'], report['reasons'])
        self.assertGreater(report['before']['support_height_mae_m'], .1)
        self.assertLess(report['after']['support_height_p95_m'], .003)
        self.assertGreater(report['after']['minimum_sole_height_m'], -.00001)
        np.testing.assert_array_equal(out['dof_pos'][:, 12:], motion['dof_pos'][:, 12:])
        np.testing.assert_array_equal(out['root_rot'], motion['root_rot'])
        np.testing.assert_array_equal(out['root_pos'][:, :2], motion['root_pos'][:, :2])
        for key in ('root_pos', 'root_rot', 'dof_pos'):
            np.testing.assert_array_equal(motion[key], original[key])

    def test_single_support_does_not_force_the_raised_leg_to_floor(self):
        motion, evidence = self.sample()
        # A bent right leg raises its foot by about 9 cm, while the left supports.
        motion['dof_pos'][:, [6, 9, 10]] = [-.5, 1., -.5]
        evidence['support_weights'][:, 1] = 0
        evidence['flat_weights'][:] = 0
        out, report, trace = ground_motion(motion, self.model, evidence)
        self.assertTrue(report['accepted'], report['reasons'])
        heights = trace['after_sole_points'][:, :, 2].reshape(-1, 2, 4).min(2)
        self.assertLess(heights[:, 0].max(), .006)
        self.assertGreater(heights[:, 1].min(), .05)

    def test_flight_keeps_pose_and_clearance_instead_of_being_clamped(self):
        motion, evidence = self.sample(n=30)
        indices = np.arange(10, 20)
        arc = .08 * np.sin(np.linspace(.15, np.pi-.15, len(indices)))
        motion['root_pos'][indices, 2] += arc
        evidence['support_weights'][indices] = 0
        evidence['flat_weights'][indices] = 0
        evidence['airborne'][indices] = True
        out, report, trace = ground_motion(motion, self.model, evidence)
        self.assertTrue(report['accepted'], report['reasons'])
        np.testing.assert_array_equal(out['dof_pos'][indices], motion['dof_pos'][indices])
        after = trace['after_sole_points'][indices, :, 2].min(1)
        np.testing.assert_allclose(after, arc + .001, atol=.003)
        self.assertGreater(after.max(), .07)

    def test_image_evidence_distinguishes_contact_air_and_missing_observation(self):
        k = np.zeros((60, 17, 3))
        k[:, :, 2] = .9
        k[:, 0, 1] = 500
        k[:, [15, 16], 1] = 900
        stationary = np.ones((60, 6)) * .9
        k[20:30, [15, 16], 1] = 800
        stationary[20:30] = .01
        k[40:45, [15, 16], 2] = 0
        e = image_contacts(k, stationary, 30.)
        self.assertTrue(e['airborne'][20:30].all())
        self.assertFalse(e['support_weights'][20:30].any())
        self.assertFalse(e['support_weights'][40:45].any())
        self.assertFalse(e['airborne'][40:45].any())
        self.assertTrue((e['support_weights'][:20] > 0).all())
        stationary[:] = 0
        with self.assertRaisesRegex(ValueError, 'floor evidence'):
            image_contacts(k, stationary, 30.)

    def test_evidence_alignment_with_bookends_and_fractional_rates(self):
        motion, _ = self.sample(n=40, fps=60.)
        motion['standing_transitions'] = {'original_frame_range_zero_based': [10, 29]}
        source = {'support_weights': np.tile([1., 0.], (10, 1)),
                  'flat_weights': np.zeros((10, 2)), 'airborne': np.zeros(10, dtype=bool)}
        aligned = align_evidence(motion, source, 30.)
        np.testing.assert_array_equal(aligned['support_weights'][10:30], np.tile([1., 0.], (20, 1)))
        np.testing.assert_array_equal(aligned['support_weights'][0], [1, 1])
        np.testing.assert_array_equal(aligned['support_weights'][-1], [1, 1])
        with self.assertRaisesRegex(ValueError, 'duration'):
            align_evidence(motion, source, 10.)

    def test_rejects_bad_evidence_and_repeated_grounding(self):
        motion, e = self.sample()
        e['support_weights'][:] = 0
        e['flat_weights'][:] = 0
        with self.assertRaisesRegex(ValueError, 'Too few'):
            ground_motion(motion, self.model, e)
        motion, e = self.sample()
        e['support_weights'][0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Invalid aligned'):
            ground_motion(motion, self.model, e)
        motion, e = self.sample()
        motion['foot_grounding'] = {}
        with self.assertRaisesRegex(ValueError, 'Already grounded'):
            ground_motion(motion, self.model, e)
        with self.assertRaises(ValueError):
            GroundingConfig(max_root_correction_m=-1).validate()

    def test_numerical_ik_limit_tolerance_is_a_feasible_solver_start(self):
        motion, evidence = self.sample(n=12)
        # Input checking allows 1e-5 of IK roundoff. Zero correction is then
        # outside the exact optimization bound; the solver must start inside.
        motion['dof_pos'][:, 2] = self.model.joint('left_hip_yaw_joint').range[0] - 5e-6
        out, report, _ = ground_motion(motion, self.model, evidence)
        self.assertTrue(report['solver_success'], report['solver_message'])
        self.assertTrue((out['dof_pos'][:, 2] >= self.model.joint('left_hip_yaw_joint').range[0]).all())

    def test_jacobian_matches_independent_fk_perturbation(self):
        motion, _ = self.sample()
        kin = SoleKinematics(self.model)
        p, q, j = [motion[k][0].copy() for k in ('root_pos', 'root_rot', 'dof_pos')]
        _, jac = kin.evaluate(p, q, j, True)
        for column in (0, 1, 4, 6, 10, 12):
            plus_p, minus_p = p.copy(), p.copy()
            plus_j, minus_j = j.copy(), j.copy()
            step = 1e-6
            if column == 0:
                plus_p[2] += step
                minus_p[2] -= step
            else:
                plus_j[kin.columns[column-1]] += step
                minus_j[kin.columns[column-1]] -= step
            finite_difference = (kin.evaluate(plus_p, q, plus_j) - kin.evaluate(minus_p, q, minus_j)) / (2*step)
            np.testing.assert_allclose(jac[:, :, column], finite_difference, atol=1e-8)

    def test_cli_reviewed_contact_identity_new_output_and_no_overwrite(self):
        motion, evidence = self.sample()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, contacts, output = root/'motion.pkl', root/'weights.npz', root/'grounded'
            source.write_bytes(pickle.dumps(motion))
            checksum = hashlib.sha256(source.read_bytes()).hexdigest()
            np.savez(contacts, **evidence, fps=30., source_motion_sha256=checksum)
            command = ['--motion_file', str(source), '--contacts', str(contacts),
                       '--output', str(output), '--flat_ground']
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(command), 0)
                self.assertEqual(main(command), 2)
            report = json.loads((output/'report.json').read_text())
            self.assertTrue(report['accepted'])
            self.assertEqual(hashlib.sha256((output/'motion.pkl').read_bytes()).hexdigest(), report['output_sha256'])
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), checksum)
            np.savez(contacts, **evidence, fps=30., source_motion_sha256='wrong')
            command[command.index('--output')+1] = str(root/'wrong_identity')
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(command), 2)
            self.assertFalse((root/'wrong_identity').exists())


if __name__ == '__main__':
    unittest.main()
