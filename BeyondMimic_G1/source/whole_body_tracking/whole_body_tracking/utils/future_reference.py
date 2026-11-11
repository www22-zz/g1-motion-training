"""Portable future-reference contract, shared by Isaac training and CPU MuJoCo.

Only reference data is sampled, never future simulated robot state. Existing
current-frame targets/rewards and the motion clock are not modified.
"""
import math
import numpy as np
import torch

PROTOCOL = 'reference_joint_delta_v1'
OFFSETS_SECONDS = (.02, .10, .20, .40)
OBSERVATION_NAME = 'future_joint_pos'
BASE_POLICY_NAMES = ['command', 'motion_anchor_pos_b', 'motion_anchor_ori_b',
                     'base_lin_vel', 'base_ang_vel', 'joint_pos', 'joint_vel', 'actions']


def frame_offsets(seconds, fps):
    seconds = tuple(float(x) for x in seconds)
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0 or not seconds:
        raise ValueError('Positive reference fps and a nonempty future window are required')
    if any(not math.isfinite(x) or x <= 0 for x in seconds):
        raise ValueError('Future offsets must be finite and positive')
    if any(a >= b for a, b in zip(seconds, seconds[1:])):
        raise ValueError('Future offsets must be strictly increasing')
    frames = tuple(round(x*fps) for x in seconds)
    if any(i < 1 or not math.isclose(x*fps, i, abs_tol=1e-6, rel_tol=0) for x, i in zip(seconds, frames)):
        raise ValueError('Future offsets must fall exactly on the reference/control clock')
    if len(set(frames)) != len(frames):
        raise ValueError('Future offsets collapse onto the same frame')
    return frames


def recipe(mode, fps, joint_names, offsets=OFFSETS_SECONDS):
    if mode not in ('on', 'off'):
        raise ValueError('Future mode must be on or off (zero-input control)')
    names = list(joint_names)
    if not names or len(set(names)) != len(names) or not all(isinstance(x, str) for x in names):
        raise ValueError('Ordered, unique joint names are required')
    names = [str(name) for name in names]  # Plain scalars keep weights_only exports portable.
    return dict(protocol=PROTOCOL, mode=mode, offsets_seconds=list(map(float, offsets)),
                offsets_frames=list(frame_offsets(offsets, fps)), motion_fps=float(fps),
                joint_names=names, representation='future_reference_q_minus_current_reference_q',
                end_behavior='hold_last_no_wrap', observation_name=OBSERVATION_NAME,
                dimension=len(names)*len(offsets))


def validate_recipe(value, fps=None, joint_names=None):
    if not isinstance(value, dict): raise ValueError('Missing future-reference metadata')
    try:
        expected = recipe(value['mode'], value['motion_fps'], value['joint_names'], value['offsets_seconds'])
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('Invalid future-reference metadata') from exc
    if any(value.get(k) != v for k, v in expected.items()):
        raise ValueError('Inconsistent future-reference protocol, layout or timing metadata')
    if fps is not None and not math.isclose(float(fps), value['motion_fps'], abs_tol=1e-6, rel_tol=0):
        raise ValueError('Future reference fps does not match the motion/control clock')
    if joint_names is not None and list(joint_names) != value['joint_names']:
        raise ValueError('Future reference joint order differs from the motion')
    return expected


def joint_delta_torch(joints, frames, offsets, enabled=True, validate=True):
    """[T,J] + per-environment [N] indices -> [N,K*J], time-major order."""
    if joints.ndim != 2 or joints.shape[0] < 1:
        raise ValueError('Expected at least one reference joint-position frame')
    frames = torch.as_tensor(frames, device=joints.device)
    if frames.ndim != 1 or frames.dtype not in (torch.int32, torch.int64):
        raise ValueError('Expected a one-dimensional integer reference clock')
    if validate and bool(((frames < 0) | (frames >= joints.shape[0])).any()):
        raise ValueError('Current reference frame is out of bounds')
    offset = torch.as_tensor(offsets, device=joints.device)
    if offset.dtype not in (torch.int32, torch.int64):
        raise ValueError('Future frame offsets must be integers')
    if offset.ndim != 1 or not offset.numel() or (validate and bool((offset <= 0).any())):
        raise ValueError('Positive integer future frame offsets are required')
    if not enabled:
        return joints.new_zeros((len(frames), len(offset)*joints.shape[1]))
    future = (frames[:, None]+offset[None]).clamp_max(joints.shape[0]-1)
    return (joints[future]-joints[frames, None]).reshape(len(frames), -1)


def joint_delta_numpy(joints, frame, offsets, enabled=True):
    """Independent CPU implementation, matching training's ordered delta layout."""
    joints = np.asarray(joints)
    if joints.ndim != 2 or len(joints) < 1: raise ValueError('Invalid reference shape')
    if not isinstance(frame, (int, np.integer)) or not 0 <= frame < len(joints):
        raise ValueError('Current reference frame is out of bounds')
    offsets = np.asarray(offsets)
    if offsets.ndim != 1 or not len(offsets) or offsets.dtype.kind not in 'iu' or (offsets <= 0).any():
        raise ValueError('Positive integer future frame offsets are required')
    if not enabled: return np.zeros(len(offsets)*joints.shape[1], dtype=np.float32)
    future = np.minimum(frame+offsets, len(joints)-1)
    return (joints[future]-joints[frame]).reshape(-1).astype(np.float32)


def expected_policy_names(future=None):
    if future is not None: validate_recipe(future)
    return BASE_POLICY_NAMES+([OBSERVATION_NAME] if future is not None else [])
