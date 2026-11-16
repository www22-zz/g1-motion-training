"""Contract tests for live DAgger labels and teacher-free physical deployment."""
import contextlib
import io
import os
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from multiteacher_dagger.model import OBS_DIM, Replay, Student
from multiteacher_dagger.environment import DaggerDispatcher
from mujoco_scheduler import Dispatcher

SELECTION = Path(os.environ['DAGGER_TEST_SELECTION']) if os.environ.get('DAGGER_TEST_SELECTION') else None


class ConstantStudent(torch.nn.Module):
    def forward(self, obs):
        return torch.full((len(obs), 29), .123, device=obs.device)


class ReplayTests(unittest.TestCase):
    def test_balanced_skill_phase_sampling_and_exact_replay_rng_restore(self):
        replay = Replay(capacity=2000)
        for _ in range(1000):
            replay.add(np.zeros(OBS_DIM), np.zeros(29), 'common', 0.)
        replay.add(np.ones(OBS_DIM), np.ones(29), 'common', .99)
        replay.add(np.full(OBS_DIM, 2), np.ones(29), 'rare', 0.)
        values, _ = replay.sample(4000)
        self.assertTrue(.45 < (values[:, 0] == 2).mean() < .55)
        self.assertTrue(.20 < (values[:, 0] == 1).mean() < .30)
        restored = Replay.restore(replay.state())
        x, a = replay.sample(100)
        xx, aa = restored.sample(100)
        np.testing.assert_array_equal(x, xx)
        np.testing.assert_array_equal(a, aa)


@unittest.skipUnless(SELECTION is not None and SELECTION.is_file(), 'Set DAGGER_TEST_SELECTION to validated local teacher fixtures')
class PhysicalContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.selection = json.loads(SELECTION.read_text())
        with contextlib.redirect_stdout(io.StringIO()):
            cls.teacher = DaggerDispatcher(cls.selection['action_bundles'],
                                           standing_bundle=cls.selection['bundle'], control_delay_ms=20.)

    def setUp(self):
        self.teacher.student = None
        self.teacher.beta = 1.
        self.teacher.recorder = None
        self.teacher.command('重置')

    def test_teacher_rollout_matches_original_dispatcher_through_entry_and_return(self):
        with contextlib.redirect_stdout(io.StringIO()):
            original = Dispatcher(self.selection['action_bundles'], standing_bundle=self.selection['bundle'],
                                  control_delay_ms=20.)
        original.command('深蹲然后跳舞')
        self.teacher.command('深蹲然后跳舞')
        stages = set()
        # Include full squat, return, and the delayed Dancing entry/playing steps.
        for _ in range(self.teacher.policies['squat'].frames+370):
            original.tick()
            self.teacher.tick()
            stages.add(self.teacher.state)
            np.testing.assert_allclose(self.teacher.base.data.qpos, original.base.data.qpos, atol=2e-5, rtol=1e-5)
            np.testing.assert_allclose(self.teacher.issued_action, original.issued_action, atol=2e-5, rtol=1e-5)
        self.assertIn('returning', stages)
        self.assertEqual(self.teacher.last_observation.shape, (OBS_DIM,))
        self.assertEqual(self.teacher.failed, [])

    def test_dagger_labels_pre_step_state_while_student_controls_the_environment(self):
        self.teacher.student = ConstantStudent()
        self.teacher.beta = 0.
        captured = []
        before = self.teacher.base.data.qpos.copy()
        before_time = self.teacher.base.data.time
        def record(obs, label, group, phase):
            captured.append((obs.copy(), label.copy(), self.teacher.base.data.qpos.copy()))
        self.teacher.recorder = record
        self.teacher.tick()
        self.assertEqual(len(captured), 1)
        np.testing.assert_array_equal(captured[0][2], before)
        self.assertGreater(self.teacher.base.data.time, before_time)
        np.testing.assert_allclose(self.teacher.issued_action, .123, atol=1e-7)
        self.assertFalse(np.allclose(captured[0][1], self.teacher.issued_action))
        np.testing.assert_allclose(self.teacher.standing.previous_action, .123, atol=1e-7)

    def test_reference_runtime_never_loads_or_constructs_expert_weights(self):
        references = self.teacher.export_references()
        with mock.patch('torch.load', side_effect=AssertionError('Unexpected checkpoint load')):
            with contextlib.redirect_stdout(io.StringIO()):
                deployment = DaggerDispatcher(references=references, student=ConstantStudent(), beta=0.)
            self.assertTrue(all(sim.actor is None for sim in deployment.policies.values()))
            deployment.tick()
            self.assertEqual(deployment.teacher_queries, 0)
            self.assertEqual(deployment.teacher_steps, 0)
            self.assertEqual(deployment.student_steps, 1)

    def test_student_initialization_preserves_standing_function_under_new_scaling(self):
        self.teacher.tick()
        rng = np.random.default_rng(10)
        x = np.repeat(self.teacher.last_observation[None], 32, axis=0)
        x += rng.normal(0., .002, x.shape).astype(np.float32)
        student = Student()
        teacher = self.teacher.policies['standing'].actor
        student.initialize(x, teacher)
        with torch.inference_mode():
            result = student(torch.from_numpy(x))
            expected = teacher(torch.from_numpy(x[:, :160]))
        torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-5)


if __name__ == '__main__':
    unittest.main()
