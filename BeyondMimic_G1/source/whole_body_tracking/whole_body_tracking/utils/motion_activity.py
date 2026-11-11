"""Reference-only activity labels and phase-balanced tracking diagnostics.

No simulator dependencies. Static means sustained pose holding (not necessarily
upright). Labels describe commanded motion, never the policy's actual movement.
"""
from dataclasses import asdict, dataclass
import numpy as np

PROTOCOL = 'reference_activity_v1'


@dataclass(frozen=True)
class ActivityConfig:
    smooth_seconds: float = .12
    root_linear_on: float = .04
    root_linear_off: float = .02
    root_angular_on: float = .18
    root_angular_off: float = .09
    joint_group_on: float = .20
    joint_group_off: float = .10
    local_body_on: float = .06
    local_body_off: float = .03
    static_dwell_seconds: float = .30
    bridge_static_seconds: float = .40
    movement_guard_seconds: float = .12

    def validate(self):
        values = np.array(list(asdict(self).values()))
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Activity parameters must be finite and nonnegative')
        for name in ('root_linear', 'root_angular', 'joint_group', 'local_body'):
            if not 0 < getattr(self, name+'_off') < getattr(self, name+'_on'):
                raise ValueError('Activity thresholds require 0 < off < on')


def smooth(values, frames):
    frames = max(1, int(frames) | 1)
    radius = frames//2
    padded = np.pad(values, [(radius, radius)]+[(0, 0)]*(values.ndim-1), mode='edge')
    cumulative = np.concatenate([np.zeros_like(padded[:1]), np.cumsum(padded, axis=0)], axis=0)
    return (cumulative[frames:]-cumulative[:-frames])/frames


def runs(mask):
    edges = np.r_[0, np.flatnonzero(mask[1:] != mask[:-1])+1, len(mask)]
    return [(int(a), int(b), bool(mask[a])) for a, b in zip(edges[:-1], edges[1:])]


def infer_activity(motion, config=None):
    config = config or ActivityConfig()
    config.validate()
    fps = float(np.asarray(motion['fps']).reshape(-1)[0])
    q = np.asarray(motion['joint_pos'], dtype=np.float64)
    p = np.asarray(motion['body_pos_w'], dtype=np.float64)
    rotations = np.asarray(motion['body_quat_w'], dtype=np.float64)
    bodies = list(map(str, motion['body_names']))
    joints = list(map(str, motion['joint_names']))
    if str(np.asarray(motion['quaternion_order']).item()) != 'xyzw':
        raise ValueError('Activity labels require xyzw reference quaternions')
    if (not np.isfinite(fps) or fps <= 0 or q.ndim != 2 or len(q) < 2
            or p.shape != (len(q), len(bodies), 3)
            or rotations.shape != (len(q), len(bodies), 4) or q.shape[1] != len(joints)
            or not all(np.isfinite(x).all() for x in (q, p, rotations))):
        raise ValueError('Invalid reference shapes, fps or nonfinite data')
    if 'pelvis' not in bodies:
        raise ValueError('Activity labels require a pelvis root body')
    root = bodies.index('pelvis')
    quat = rotations[:, root].copy()
    norms = np.linalg.norm(quat, axis=-1)
    if not np.allclose(norms, 1, atol=1e-3):
        raise ValueError('Invalid reference root quaternions')
    quat /= norms[:, None]
    window = max(1, round(config.smooth_seconds*fps))
    root_pos = smooth(p[:, root], window)
    root_linear = np.linalg.norm(np.gradient(root_pos, 1/fps, axis=0), axis=-1)
    # abs(dot) makes q and -q equivalent; quaternion differences avoid Euler wrap.
    dot = np.clip(np.abs(np.sum(quat[1:]*quat[:-1], axis=-1)), 0, 1)
    omega = 2*np.arccos(dot)*fps
    root_angular = smooth(np.r_[omega[0], omega], window)

    # Express keypoints in pelvis coordinates, excluding root translation/turning.
    rel = p-p[:, root:root+1]
    inv = quat.copy(); inv[:, :3] *= -1
    v, w = inv[:, None, :3], inv[:, None, 3:4]
    local = rel + 2*np.cross(v, np.cross(v, rel)+w*rel)
    speed = np.linalg.norm(np.gradient(smooth(local, window), 1/fps, axis=0), axis=-1)
    keys = [i for i, name in enumerate(bodies)
            if any(part in name for part in ('ankle_roll', 'knee', 'wrist_yaw', 'elbow', 'torso'))]
    if not keys:
        raise ValueError('No reference limb keypoints found')
    local_body = speed[:, keys].max(axis=1)

    velocity = np.gradient(smooth(q, window), 1/fps, axis=0)
    groups = []
    for side in ('left', 'right'):
        for parts in (('hip', 'knee', 'ankle'), ('shoulder', 'elbow', 'wrist')):
            groups.append([i for i, name in enumerate(joints)
                           if name.startswith(side+'_') and any(part in name for part in parts)])
    groups.append([i for i, name in enumerate(joints) if 'waist' in name])
    assigned = {i for group in groups for i in group}
    groups.extend([[i] for i in range(len(joints)) if i not in assigned])
    joint_group = np.stack([np.sqrt(np.mean(velocity[:, group]**2, axis=1))
                            for group in groups if group], axis=1).max(axis=1)
    signals = np.stack([root_linear, root_angular, joint_group, local_body], axis=1)
    on = np.array([config.root_linear_on, config.root_angular_on,
                   config.joint_group_on, config.local_body_on])
    off = np.array([config.root_linear_off, config.root_angular_off,
                    config.joint_group_off, config.local_body_off])
    high, low = (signals >= on).any(axis=1), (signals <= off).all(axis=1)
    # Start ambiguous frames conservatively as moving, then require sustained quiet.
    moving = np.zeros(len(q), dtype=bool)
    state, quiet = not bool(low[0]), 0
    dwell = max(1, int(np.ceil(config.static_dwell_seconds*fps)))
    for i in range(len(q)):
        if high[i]:
            state, quiet = True, 0
        elif state:
            quiet = quiet+1 if low[i] else 0
            if quiet >= dwell:
                state = False
        moving[i] = state
    # A brief zero-velocity apex is part of the movement. Never bridge long holds.
    for a, b, active in runs(moving):
        if not active and a > 0 and b < len(q) and (b-a)/fps < config.bridge_static_seconds:
            moving[a:b] = True
    guard = int(np.ceil(config.movement_guard_seconds*fps))
    guarded = moving.copy()
    for a, b, active in runs(moving):
        if active:
            guarded[max(0, a-guard):min(len(q), b+guard)] = True
    segments = [{'start_frame': a, 'end_frame_exclusive': b,
                 'start_s': a/fps, 'end_s': b/fps,
                 'state': 'moving' if active else 'static'} for a, b, active in runs(guarded)]
    return {'moving': guarded, 'signals': signals, 'fps': fps, 'segments': segments,
            'signal_names': ['root_linear_m_s', 'root_angular_rad_s',
                             'joint_group_rms_rad_s', 'local_keypoint_m_s'],
            'config': asdict(config), 'protocol': PROTOCOL}


class ActivityStatistics:
    """Per-frame sums remove reset-sampling frequency bias within each state.

    Failures are counted separately, including terminal samples. Unvisited frames
    are reported as missing, never assumed to have zero tracking error.
    """
    def __init__(self, moving):
        self.moving = np.asarray(moving, dtype=bool)
        n = len(self.moving)
        self.count = np.zeros(n, dtype=np.int64)
        self.error_sum = np.zeros(n)
        self.mse_sum = np.zeros(n)
        self.failures = np.zeros(n, dtype=np.int64)

    def add(self, frames, errors, mse, failed):
        frames, errors, mse, failed = map(np.asarray, (frames, errors, mse, failed))
        if not (frames.shape == errors.shape == mse.shape == failed.shape):
            raise ValueError('Activity sample shapes differ')
        if ((frames < 0) | (frames >= len(self.moving))).any():
            raise ValueError('Activity sample frame out of range')
        failed = failed.astype(bool)
        np.add.at(self.failures, frames[failed], 1)
        valid = ~failed & np.isfinite(errors) & np.isfinite(mse)
        np.add.at(self.count, frames[valid], 1)
        np.add.at(self.error_sum, frames[valid], errors[valid])
        np.add.at(self.mse_sum, frames[valid], mse[valid])

    def summary(self):
        result = {}
        for label, mask in [('moving', self.moving), ('static', ~self.moving)]:
            seen = mask & (self.count > 0)
            total, visited = int(mask.sum()), int(seen.sum())
            result[label+'_reference_frames'] = total
            result[label+'_samples'] = int(self.count[mask].sum())
            result[label+'_failures'] = int(self.failures[mask].sum())
            result[label+'_frame_coverage'] = visited/total if total else 0.
            # Missing classes/errors are represented by absent error keys, not 0.
            if visited:
                result[label+'_position_error_m'] = float(np.mean(self.error_sum[seen]/self.count[seen]))
                result[label+'_position_mse_m2'] = float(np.mean(self.mse_sum[seen]/self.count[seen]))
        return result
