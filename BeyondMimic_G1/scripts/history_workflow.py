"""Versioned history recipe and isolated environment factory; no Isaac at import."""
import hashlib
import copy
from pathlib import Path
from contact_workflow import ROOT,UTILS
from actor_history import recipe,validate,OBSERVATION_NAME


def add_options(parser):
    parser.add_argument('--actor_history',choices=('auto','on','off'),default='auto',
                        help='New history runs default on; off repeats current readings in equal-size past slots.')


def implementation_sha256():
    paths=[UTILS/'actor_history.py',ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/history_tracking/env.py',Path(__file__)]
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()


def validate_identity(spec):
    validate(spec)
    if spec.get('implementation_sha256')!=implementation_sha256():raise ValueError('History implementation differs from saved run')
    return spec


def resolve(mode='auto',saved=None):
    old=saved.get('actor_history') if saved is not None else None
    if saved is not None and old is None:raise ValueError('Adding history requires a new run, not resume')
    if old:validate_identity(old)
    selected=(old['mode'] if old else 'on') if mode=='auto' else mode
    result=recipe(selected);result['implementation_sha256']=implementation_sha256()
    if old and result!=old:raise ValueError('Changing history requires a new run, not resume')
    return result


def apply_cfg(cfg,spec):
    if spec is None:return cfg
    validate_identity(spec)
    if hasattr(cfg.observations.policy,OBSERVATION_NAME):raise ValueError('History already configured')
    if abs(cfg.sim.dt*cfg.decimation-spec['control_dt'])>1e-9:raise ValueError('History control clock mismatch')
    # This first version retains the exact run_006 reference layout.
    expected=['command','motion_anchor_pos_b','motion_anchor_ori_b','base_lin_vel','base_ang_vel','joint_pos','joint_vel','actions',
              'future_joint_pos','future_root_vertical','future_foot_contact']
    from isaaclab.managers import ObservationTermCfg
    from whole_body_tracking.tasks.history_tracking.env import history_placeholder
    actual=[k for k,v in vars(cfg.observations.policy).items() if isinstance(v,ObservationTermCfg)]
    if actual!=expected:raise ValueError('History v1 requires the existing 300-dim joint/root/contact layout')
    if cfg.observations.policy.history_length is not None:raise ValueError('Native group histories cannot be stacked twice')
    if any(getattr(cfg.observations.policy,k).history_length for k in expected):raise ValueError('Native term histories must be disabled')
    setattr(cfg.observations.policy,OBSERVATION_NAME,ObservationTermCfg(func=history_placeholder))
    cfg.actor_history_spec=copy.deepcopy(spec)
    return cfg


def restore_cfg(cfg,signature):
    from control_delay_workflow import restore_cfg as restore_base
    return apply_cfg(restore_base(cfg,signature),signature.get('actor_history'))


def create_env(cfg):
    if getattr(cfg,'actor_history_spec',None) is not None:
        from whole_body_tracking.tasks.history_tracking.env import HistoryTrackingEnv
        return HistoryTrackingEnv(cfg=cfg)
    from isaaclab.envs import ManagerBasedRLEnv
    return ManagerBasedRLEnv(cfg=cfg)


def validate_export_metadata(meta):
    from contact_future_workflow import validate_export_metadata as validate_base
    spec=meta.get('actor_history')
    if spec is None:return validate_base(meta)
    validate_identity(spec)
    if abs(meta['control_dt']-spec['control_dt'])>1e-9:raise ValueError('Export history control clock differs')
    names=list(meta['observation_names'])
    if names[-1]!=OBSERVATION_NAME:raise ValueError('Missing/misplaced history observation')
    if not meta.get('future_contact_reference') or not meta.get('future_root_reference'):
        raise ValueError('History v1 requires complete reference layout')
    return validate_base({**meta,'observation_names':names[:-1]})
