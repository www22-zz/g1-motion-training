"""Priority replay and explicitly teacher-prefixed curriculum contracts."""
import contextlib
import io
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from multiteacher_dagger.model import NAMES, OBS_DIM, Replay
from multiteacher_dagger.refine import FocusDispatcher, PriorityReplay
from multiteacher_dagger.environment import DaggerDispatcher, rollout
from multiteacher_dagger.inference import load_student
from multiteacher_dagger.storage import load_manifest

PARENT = Path(os.environ['DAGGER_TEST_PARENT']) if os.environ.get('DAGGER_TEST_PARENT') else None


class PriorityTests(unittest.TestCase):
    def test_sampling_allocates_40_percent_to_dance_and_retains_other_skills(self):
        r = Replay()
        keys = ['idle:standing']+[f'{stage}:{name}' for stage in ('playing', 'transition', 'returning')
                                  for name in NAMES[1:]]
        for i, key in enumerate(keys):
            r.add(np.full(OBS_DIM, i), np.zeros(29), key, 0.)
        x, _ = PriorityReplay(r).sample(10000)
        frequency = {key: float((x[:, 0] == i).mean()) for i, key in enumerate(keys)}
        self.assertTrue(.38 < frequency['playing:dancing'] < .42)
        for name in NAMES[1:4]:
            self.assertTrue(.08 < frequency[f'playing:{name}'] < .12)
        self.assertTrue(.08 < frequency['idle:standing'] < .12)
        for key in keys:
            self.assertGreater(frequency[key], .01)

    def test_priority_sampler_resumes_identical_replay_rng(self):
        r = Replay()
        for i in range(30):
            r.add(np.full(OBS_DIM, i), np.full(29, i), 'playing:dancing', i/30)
        restored = Replay.restore(r.state())
        x, a = PriorityReplay(r).sample(100)
        xx, aa = PriorityReplay(restored).sample(100)
        np.testing.assert_array_equal(x, xx)
        np.testing.assert_array_equal(a, aa)

    def test_teacher_prefix_is_one_way_and_regular_rollouts_are_student_only(self):
        d = FocusDispatcher.__new__(FocusDispatcher)
        d.set_focus(.5)
        d.state, d.active, d.frame = 'playing', 'dancing', 4
        d.policies = {'dancing': SimpleNamespace(frames=11)}
        with mock.patch.object(DaggerDispatcher, 'tick'):
            d.tick()
            self.assertEqual(d.beta, 1.)
            d.frame = 5
            d.tick()
            self.assertEqual(d.beta, 0.)
            self.assertTrue(d.focus_released)
            d.frame = 0
            d.tick()
            self.assertEqual(d.beta, 0.)
            d.set_focus(None)
            d.beta = 1.
            d.tick()
            self.assertEqual(d.beta, 0.)


@unittest.skipUnless(PARENT is not None and (PARENT/'student_0040.pt').is_file(), 'Set DAGGER_TEST_PARENT to a matching trained parent fixture')
class PrefixPhysicsTests(unittest.TestCase):
    def test_teacher_reaches_late_dance_and_hands_off_without_a_physics_reset(self):
        torch.set_num_threads(1)
        manifest = load_manifest(PARENT)
        with contextlib.redirect_stdout(io.StringIO()):
            parent, _ = load_student(PARENT/'student_0040.pt')
            d = FocusDispatcher({k: v for k, v in manifest['teachers'].items() if k != 'standing'},
                                standing_bundle=manifest['teachers']['standing'],
                                student=parent.student, control_delay_ms=20.)
        d.set_focus(.75)
        observations = []
        def record(obs, action, group, phase):
            if group == 'playing:dancing':
                observations.append((d.frame, d.beta, float(d.base.data.time)))
        d.recorder = record
        with mock.patch.object(d.base, 'set_state', side_effect=AssertionError('Unexpected physics reset')):
            with mock.patch.object(d.policies['dancing'], 'set_state', side_effect=AssertionError('Unexpected physics reset')):
                case = rollout(d, ['dancing'], idle_seconds=3., max_steps=2000)
        self.assertTrue(d.focus_released)
        self.assertGreater(case['teacher_steps'], 600)
        self.assertGreater(case['student_steps'], 0)
        self.assertEqual(case['resets_within_episode'], 0)
        student_frames = [frame for frame, beta, _ in observations if beta == 0.]
        self.assertEqual(student_frames[0], round(.75*(d.policies['dancing'].frames-1)))
        times = [value[2] for value in observations]
        np.testing.assert_allclose(np.diff(times), .02, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
