import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from collections import deque

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from transition_interpolation import minimum_jerk_smooth, quintic_blend, ControlBoundary, resample_c2
from mujoco_scheduler import Dispatcher


class TransitionTests(unittest.TestCase):
    def test_constant_linear_quadratic_motion_is_preserved(self):
        t = np.linspace(0, 1, 50)
        values = np.c_[np.ones(50), t, t*t]
        np.testing.assert_allclose(minimum_jerk_smooth(values), values, atol=1e-11)

    def test_jerk_reduction_preserves_boundary_velocity_and_acceleration(self):
        values = np.zeros((60, 2)); values[30:] = 1
        result = minimum_jerk_smooth(values)
        np.testing.assert_array_equal(result[:3], values[:3])
        np.testing.assert_array_equal(result[-3:], values[-3:])
        before = np.linalg.norm(np.diff(values, n=3, axis=0))
        after = np.linalg.norm(np.diff(result, n=3, axis=0))
        self.assertLess(after, before*.1)

    def test_quintic_envelope_has_flat_velocity_and_acceleration_at_ends(self):
        h = 1e-5
        for t in (0., 1.):
            slope = (quintic_blend(t+h)-quintic_blend(t-h))/(2*h)
            curvature = (quintic_blend(t+h)-2*quintic_blend(t)+quintic_blend(t-h))/h**2
            self.assertLess(abs(slope), 1e-7)
            self.assertLess(abs(curvature), .002)
        x = quintic_blend(np.linspace(0, 1, 100))
        self.assertTrue((np.diff(x) >= 0).all())

    def test_policy_crossfade_starts_at_applied_control_and_finishes_at_target(self):
        data = SimpleNamespace(qpos=np.array([0.,0.,.8,1.,0.,0.,0.]), ctrl=np.full(29,.4))
        motion = dict(body_pos_w=np.zeros((1,1,3)), body_quat_w=np.array([[[0.,0.,0.,1.]]]),
                      body_lin_vel_w=np.zeros((1,1,3)), body_ang_vel_w=np.zeros((1,1,3)))
        def controller(value):
            return SimpleNamespace(original_motion=motion, motion=motion, data=data, ref_root=0,
                previous_action=np.zeros(29), default=np.zeros(29), action_scale=np.ones(29),
                actor=lambda observation: torch.full((1,29), value),
                observation=lambda frame: np.zeros(3, dtype=np.float32), meta={'clip_actions': None})
        source, target = controller(.2), controller(-.3)
        d = Dispatcher.__new__(Dispatcher)
        d.standing, d.base, d.standing_frame = source, source, 0
        d.transition_curve, d._control_boundary = 'quintic', None
        d.dt, d.transition_steps, d.blend_tick = .02, 75, 0
        d.control_history = deque([data.ctrl.copy() for _ in range(3)], maxlen=3)
        d.issued_action = data.ctrl.copy()
        d.pd_step = lambda value: setattr(data, 'ctrl', value.copy())
        state = data.qpos.copy()
        d.blended_step(target, 0.)
        np.testing.assert_allclose(data.ctrl, .4, atol=.001)
        d.blend_tick = 74
        d.blended_step(target, 1.)
        np.testing.assert_allclose(data.ctrl, -.3, atol=1e-7)
        np.testing.assert_allclose(source.previous_action, target.previous_action)
        np.testing.assert_array_equal(data.qpos, state)

    def test_control_boundary_retains_nonzero_velocity_and_acceleration(self):
        dt = .02
        t = np.array([-2*dt, -dt, 0.])
        history = (.4+.2*t+.5*.3*t*t)[:, None]
        bridge = ControlBoundary(history, dt)
        h = 1e-6
        p0 = bridge.apply(np.array([-.2]), 0.)
        p1 = bridge.apply(np.array([-.2]), h)
        p2 = bridge.apply(np.array([-.2]), 2*h)
        np.testing.assert_allclose(p0, .4)
        np.testing.assert_allclose((p1-p0)/h, .2, atol=1e-5)
        np.testing.assert_allclose((p2-2*p1+p0)/h**2, .3, atol=.002)
        np.testing.assert_allclose(bridge.apply(np.array([-.2]), .3), -.2)

    def test_c2_resampling_preserves_knots_and_quaternion_sign(self):
        from scipy.spatial.transform import Rotation
        t = np.arange(12)/30
        p = np.c_[t, t*t, np.ones(12)]
        q = Rotation.from_euler('z', t).as_quat(); q[::2] *= -1
        joints = np.c_[t*t, t**3]
        pos, quat, joint = resample_c2(p, q, joints, 30, t)
        np.testing.assert_allclose(pos, p, atol=1e-12)
        np.testing.assert_allclose(joint, joints, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(quat, axis=-1), 1.)
        np.testing.assert_allclose((Rotation.from_quat(quat).inv()*Rotation.from_quat(q)).magnitude(), 0, atol=1e-12)

    def test_invalid_trajectory_rejected(self):
        for values in (np.zeros((5, 2)), np.full((30, 2), np.nan)):
            with self.assertRaises(ValueError):
                minimum_jerk_smooth(values)

    def test_windowed_resampling_does_not_modify_active_motion_outside_windows(self):
        from scipy.spatial.transform import Rotation
        rng = np.random.default_rng(12)
        t = np.arange(50)/30
        position = rng.normal(size=(50, 3))*.01
        joints = rng.normal(size=(50, 2))*.02
        quat = Rotation.from_euler('z', t).as_quat()
        times = np.arange(0, t[-1], .02)
        p, q, j = resample_c2(position, quat, joints, 30, times, transition_windows=[(10, 20)])
        outside = (times < 10/30) | (times > 20/30)
        for column in range(3):
            np.testing.assert_allclose(p[outside, column], np.interp(times[outside], t, position[:, column]), atol=1e-12)
        for column in range(2):
            np.testing.assert_allclose(j[outside, column], np.interp(times[outside], t, joints[:, column]), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
