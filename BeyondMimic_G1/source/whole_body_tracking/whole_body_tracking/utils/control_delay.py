"""Versioned target transport delay, independent of Isaac/PD dynamics."""
import math
import numpy as np
import torch

PROTOCOL = 'joint_target_transport_delay_v1'


def step_count(seconds, dt):
    if not all(math.isfinite(x) for x in (seconds, dt)) or seconds < 0 or dt <= 0:
        raise ValueError('Delay must be nonnegative and timestep positive')
    n = round(seconds / dt)
    if not math.isclose(n * dt, seconds, rel_tol=0, abs_tol=1e-8):
        raise ValueError('Delay must be an integer number of physics steps')
    return n


def recipe(min_ms=0., max_ms=20., physics_dt=.005):
    lo, hi = step_count(min_ms / 1000, physics_dt), step_count(max_ms / 1000, physics_dt)
    if hi < lo or hi > 1000:
        raise ValueError('Invalid delay range')
    return dict(protocol=PROTOCOL, min_ms=float(min_ms), max_ms=float(max_ms),
                training_physics_dt=float(physics_dt), min_steps=lo, max_steps=hi,
                sampling='uniform_integer_steps_per_episode', shared_across_joints=True,
                reset_fill='post_reset_joint_position', observation_last_action='issued_action')


def validate(spec):
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError('Invalid delay specification')
    expected = recipe(spec['min_ms'], spec['max_ms'], spec['training_physics_dt'])
    if any(spec.get(k) != v for k, v in expected.items()):
        raise ValueError('Unsupported/corrupt delay specification')
    return spec


class TargetDelayBuffer:
    """Batched physics-clock FIFO. Per-env reset never rewinds other envs."""
    def __init__(self, num_envs, num_joints, max_steps, device='cpu'):
        self.history = torch.zeros((max_steps + 1, num_envs, num_joints), device=device)
        self.lags = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.pending = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.ids = torch.arange(num_envs, device=device)
        self.cursor = 0

    def reset(self, ids, lags):
        self.lags[ids] = lags
        self.pending[ids] = True

    def push(self, targets, reset_pose):
        # The command manager writes the new initial pose AFTER action.reset().
        # Lazy fill here prevents both stale episode actions and zero targets.
        ids = self.ids[self.pending]
        self.history[:, ids] = reset_pose[ids].unsqueeze(0)
        self.pending[ids] = False
        self.history[self.cursor].copy_(targets)
        value = self.history[(self.cursor - self.lags) % len(self.history), self.ids]
        self.cursor = (self.cursor + 1) % len(self.history)
        return value


class NumpyTargetDelay:
    def __init__(self, initial, delay_steps):
        if type(delay_steps) is not int or delay_steps < 0:
            raise ValueError('Invalid delay steps')
        self.history = np.repeat(np.asarray(initial)[None], delay_steps + 1, axis=0)
        self.delay_steps = delay_steps
        self.cursor = 0

    def push(self, target):
        self.history[self.cursor] = target
        result = self.history[(self.cursor - self.delay_steps) % len(self.history)].copy()
        self.cursor = (self.cursor + 1) % len(self.history)
        return result
