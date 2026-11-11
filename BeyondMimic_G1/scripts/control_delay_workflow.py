"""Opt-in command delay with strict resume identity and legacy compatibility."""
import copy
import hashlib
from pathlib import Path
from contact_workflow import UTILS, ROOT
from control_delay import recipe, validate


def add_options(parser):
    parser.add_argument('--control_delay', choices=('auto', 'on', 'off'), default='auto',
                        help='New runs remain off unless enabled; resume inherits checkpoint delay.')
    parser.add_argument('--delay_min_ms', type=float, default=None)
    parser.add_argument('--delay_max_ms', type=float, default=None)


def implementation_sha256():
    paths = [UTILS/'control_delay.py', ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/delayed_control/actions.py', ROOT/'scripts/train_control_delay.py', Path(__file__)]
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()


def validate_identity(spec):
    validate(spec)
    if spec is not None and spec.get('implementation_sha256') != implementation_sha256():
        raise ValueError('Delay implementation differs from saved run')
    return spec


def resolve(mode='auto', min_ms=None, max_ms=None, physics_dt=.005, saved=None):
    old = saved.get('control_delay') if saved is not None else None
    validate_identity(old)
    enabled = bool(old) if mode == 'auto' else mode == 'on'
    # A new auto run stays equivalent to the existing regular trainer.
    if mode not in ('auto', 'on', 'off'):
        raise ValueError('Unknown delay mode')
    if not enabled:
        if min_ms is not None or max_ms is not None:
            raise ValueError('Delay bounds require --control_delay on')
        result = None
    else:
        low = old['min_ms'] if old and min_ms is None else (0. if min_ms is None else min_ms)
        high = old['max_ms'] if old and max_ms is None else (20. if max_ms is None else max_ms)
        result = recipe(low, high, physics_dt)
        result['implementation_sha256'] = implementation_sha256()
    if saved is not None and old != result:
        raise ValueError('Changing control delay requires a new run, not resume')
    return result


def apply_cfg(cfg, spec):
    if spec is None:
        return cfg
    validate_identity(spec)
    if cfg.sim.dt != spec['training_physics_dt']:
        raise ValueError('Training timestep differs from delay recipe')
    from whole_body_tracking.tasks.delayed_control.actions import DelayedJointPositionActionCfg, DelayedJointPositionAction
    old = cfg.actions.joint_pos
    if isinstance(old, DelayedJointPositionActionCfg):
        raise ValueError('Delay already applied')
    new = DelayedJointPositionActionCfg()
    new.__dict__.update(copy.deepcopy(old.__dict__))
    new.class_type = DelayedJointPositionAction
    new.min_delay_steps, new.max_delay_steps = spec['min_steps'], spec['max_steps']
    cfg.actions.joint_pos = new
    return cfg


def restore_cfg(cfg, signature):
    from contact_future_workflow import restore_cfg as restore_reference
    return apply_cfg(restore_reference(cfg, signature), signature.get('control_delay'))
