"""Opt-in window configuration without altering legacy trainer/code identities."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT/'source/whole_body_tracking/whole_body_tracking/utils'
sys.path.insert(0, str(UTILS))
from future_reference import (OFFSETS_SECONDS, OBSERVATION_NAME, expected_policy_names,
                              recipe, validate_recipe)


def add_options(parser):
    parser.add_argument('--future_reference', choices=('auto', 'on', 'off'), default='auto',
                        help='New window runs default on; off is the equal-size zero-window control; resume inherits.')
    parser.add_argument('--future_offsets', type=float, nargs='+',
                        help='Offsets in seconds; default .02 .10 .20 .40; must align with the reference clock.')


def implementation_sha256():
    paths = [UTILS/'future_reference.py', Path(__file__),
             ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/future_tracking/mdp.py']
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()


def resolve(motion, mode='auto', offsets=None, saved=None):
    inherited = saved.get('future_reference') if saved else None
    if saved and inherited is None:
        raise ValueError('Legacy checkpoints have a different input size; create a new window run')
    if inherited: validate_recipe(inherited)
    selected = (inherited['mode'] if inherited else 'on') if mode == 'auto' else mode
    seconds = (inherited['offsets_seconds'] if inherited else OFFSETS_SECONDS) if offsets is None else offsets
    with np.load(motion, allow_pickle=False) as data:
        joints = data['joint_pos']
        if joints.ndim != 2 or joints.shape[1] != 29 or len(joints) < 2 or not np.isfinite(joints).all():
            raise ValueError('Finite [T,29] G1 reference joint positions are required')
        if len(data['joint_names']) != joints.shape[1]: raise ValueError('Invalid joint-name metadata')
        result = recipe(selected, float(np.asarray(data['fps']).reshape(-1)[0]), list(data['joint_names']), seconds)
    result['implementation_sha256'] = implementation_sha256()
    if inherited and inherited != result:
        raise ValueError('Future mode, offsets, joint order, timing or implementation changed; use a new run')
    return result


def apply_cfg(cfg, future):
    if future is None: return cfg
    validate_recipe(future, fps=1/(cfg.sim.dt*cfg.decimation))
    if future.get('implementation_sha256') != implementation_sha256():
        raise ValueError('Future-reference implementation differs from the checkpoint')
    from isaaclab.managers import ObservationTermCfg
    from whole_body_tracking.tasks.future_tracking.mdp import future_joint_positions
    for name in ('policy', 'critic'):
        group = getattr(cfg.observations, name)
        if hasattr(group, OBSERVATION_NAME): raise ValueError('Future term already configured')
        setattr(group, OBSERVATION_NAME, ObservationTermCfg(func=future_joint_positions,
            params=dict(command_name='motion', offsets_seconds=tuple(future['offsets_seconds']),
                        enabled=future['mode']=='on')))
    return cfg


def restore_cfg(cfg, signature):
    return apply_cfg(cfg, signature.get('future_reference'))


def validate_export_metadata(meta):
    future = meta.get('future_reference')
    if future is not None:
        validate_recipe(future, fps=1/meta['control_dt'], joint_names=meta['joint_names'])
        if future.get('implementation_sha256') != implementation_sha256():
            raise ValueError('Playback future-reference implementation differs from the export')
    if list(meta['observation_names']) != expected_policy_names(future):
        raise ValueError('Unsupported or mismatched policy observation layout')
    return future
