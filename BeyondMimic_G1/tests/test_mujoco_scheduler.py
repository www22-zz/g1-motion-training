import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mujoco_scheduler import (align_motion, parse_command, Dispatcher, CommandInbox,
                              verified_standing, SharedTargetHistory)
from collections import deque


class SchedulerTests(unittest.TestCase):
    def test_standing_requires_matching_long_duration_report(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle, report = Path(directory) / 'policy.pt', Path(directory) / 'report.json'
            bundle.write_bytes(b'policy version 1')
            record = {'passed': True, 'seconds': 120, 'cases': [{}] * 8,
                      'bundle_sha256': hashlib.sha256(bundle.read_bytes()).hexdigest()}
            report.write_text(json.dumps(record))
            self.assertEqual(verified_standing(bundle, report), bundle)
            bundle.write_bytes(b'policy version 2')
            with self.assertRaises(ValueError):
                verified_standing(bundle, report)
            record.update(bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(), seconds=4)
            report.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                verified_standing(bundle, report)

    def test_file_commands_ignore_history_and_incomplete_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'commands.txt'
            path.write_text('深蹲\n')
            inbox = CommandInbox(path)
            try:
                self.assertEqual(inbox.poll(), [])
                with path.open('a') as out:
                    out.write('高抬腿')
                self.assertEqual(inbox.poll(), [])
                with path.open('a') as out:
                    out.write('\n开合跳\n')
                self.assertEqual(inbox.poll(), ['高抬腿', '开合跳'])
                self.assertEqual(inbox.poll(), [])
                with self.assertRaises(ValueError):
                    CommandInbox(path)
            finally:
                inbox.close()

    def test_chinese_queue_and_repetitions(self):
        self.assertEqual(parse_command('先深蹲2次然后高抬腿再开合跳'),
                         ('enqueue', ['squat', 'squat', 'highkneelift', 'jump']))
        self.assertEqual(parse_command('蹲一下'), ('enqueue', ['squat']))
        self.assertEqual(parse_command('停止'), ('stop', []))
        self.assertEqual(parse_command('先跳舞2次然后深蹲再Dancing'),
                         ('enqueue', ['dancing', 'dancing', 'squat', 'dancing']))
        for text in ('深蹲0次', '深蹲21次', '飞翔', '深蹲,错误'):
            with self.assertRaises(ValueError):
                parse_command(text)

    def test_shared_delay_keeps_prior_policy_commands_across_lag_changes(self):
        fifo = SharedTargetHistory(np.array([-1., -2.]), 4)
        np.testing.assert_array_equal(fifo.push([10., 20.], 0), [10., 20.])
        # Enter a delayed action: consume the old policy's history, not a reset fill.
        np.testing.assert_array_equal(fifo.push([11., 21.], 2), [-1., -2.])
        np.testing.assert_array_equal(fifo.push([12., 22.], 2), [10., 20.])
        np.testing.assert_array_equal(fifo.push([13., 23.], 2), [11., 21.])
        np.testing.assert_array_equal(fifo.push([14., 24.], 0), [14., 24.])
        np.testing.assert_array_equal(fifo.push([15., 25.], 2), [13., 23.])
        with self.assertRaises(ValueError):
            fifo.push([0., 0.], 5)

    def test_pd_delay_advances_on_physics_clock_and_records_issued_action(self):
        d = Dispatcher.__new__(Dispatcher)
        d.target_history = SharedTargetHistory(np.zeros(2), 4)
        d.delay_steps = 3
        observed = []
        data = SimpleNamespace(ctrl=np.zeros(2))
        mj = SimpleNamespace(mj_step=lambda model, data: observed.append(data.ctrl.copy()),
                             mj_forward=lambda model, data: None)
        d.base = SimpleNamespace(data=data, default=np.array([1., 1.]), action_scale=np.array([2., 2.]),
                                 substeps=2, model=None, mj=mj)
        d.pd_step(np.array([5., 7.]))
        d.pd_step(np.array([9., 11.]))
        np.testing.assert_array_equal(observed, [[0., 0.], [0., 0.], [0., 0.], [5., 7.]])
        np.testing.assert_array_equal(d.issued_action, [4., 5.])
        np.testing.assert_array_equal(d.issued_target, [9., 11.])

    def test_alignment_preserves_floor_and_physical_state(self):
        original = {'body_pos_w': np.array([[[1., 2., .8], [2., 2., .1]]]),
                    'body_quat_w': np.array([[[0., 0., 0., 1.], [0., 0., 0., 1.]]]),
                    'body_lin_vel_w': np.array([[[1., 0., 0.], [1., 0., 0.]]]),
                    'body_ang_vel_w': np.zeros((1, 2, 3))}
        q = Rotation.from_euler('z', np.pi / 2).as_quat()[[3, 0, 1, 2]]
        data = SimpleNamespace(qpos=np.r_[10., 20., .9, q], qvel=np.arange(6.))
        qpos, qvel = data.qpos.copy(), data.qvel.copy()
        moved = align_motion(original, 0, data)
        np.testing.assert_allclose(moved['body_pos_w'][0], [[10, 20, .8], [10, 21, .1]])
        np.testing.assert_allclose(moved['body_lin_vel_w'][0, 0], [0, 1, 0], atol=1e-12)
        np.testing.assert_array_equal(data.qpos, qpos)
        np.testing.assert_array_equal(data.qvel, qvel)
        np.testing.assert_allclose(original['body_pos_w'][0, 0], [1, 2, .8])

    def test_stop_clears_queue_without_interrupting_active_motion(self):
        d = Dispatcher.__new__(Dispatcher)
        d.pending = deque(['jump', 'squat'])
        d.state, d.active, d.frame = 'playing', 'highkneelift', 47
        d.event = lambda *args, **kwargs: None
        self.assertTrue(d.command('停止'))
        self.assertEqual(list(d.pending), [])
        self.assertEqual((d.state, d.active, d.frame), ('playing', 'highkneelift', 47))

    def test_unknown_action_does_not_partially_enqueue(self):
        d = Dispatcher.__new__(Dispatcher)
        d.pending = deque()
        with self.assertRaises(ValueError):
            d.command('深蹲然后飞起来')
        self.assertEqual(list(d.pending), [])


if __name__ == '__main__':
    unittest.main()
