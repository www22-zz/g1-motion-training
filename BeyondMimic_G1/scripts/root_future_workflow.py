"""Add root vertical features without changing the frozen joint-window protocol."""
import hashlib
from pathlib import Path
import numpy as np
import future_reference_workflow as joint
from future_root_reference import recipe,validate_recipe,OBSERVATION_NAME

ROOT=Path(__file__).resolve().parents[1]


def add_options(parser):
    joint.add_options(parser)
    parser.add_argument('--future_root_reference',choices=('auto','on','off'),default='auto',
                        help='Root height/vertical-velocity window; new root runs default on, off supplies equal-size zeros.')


def implementation_sha256():
    paths=[ROOT/'source/whole_body_tracking/whole_body_tracking/utils/future_root_reference.py',
           ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/future_tracking/root_mdp.py',Path(__file__)]
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()


def resolve(motion, future, mode='auto', saved=None):
    inherited=saved.get('future_root_reference') if saved else None
    if saved and inherited is None:raise ValueError('Adding root inputs requires a new run; do not resume a joint-only checkpoint')
    if inherited:validate_recipe(inherited,future)
    selected=(inherited['mode'] if inherited else 'on') if mode=='auto' else mode
    result=recipe(selected,future['motion_fps'],future['offsets_seconds'])
    with np.load(motion,allow_pickle=False) as data:
        names=list(data['body_names'])
        if names.count('pelvis')!=1:raise ValueError('Exactly one pelvis reference is required')
        j=names.index('pelvis');n=len(data['joint_pos'])
        for key in ('body_pos_w','body_lin_vel_w'):
            x=data[key]
            if x.shape!=(n,len(names),3) or not np.isfinite(x[:,j]).all():raise ValueError(f'Invalid {key} root reference')
    result['implementation_sha256']=implementation_sha256()
    if inherited and inherited!=result:raise ValueError('Root mode, timing or implementation changed; start a new run')
    return result


def apply_root_cfg(cfg,root,future):
    if root is None:return cfg
    if future is None:raise ValueError('Root features require a joint future window')
    validate_recipe(root,future)
    if root.get('implementation_sha256')!=implementation_sha256():raise ValueError('Root implementation differs from checkpoint')
    if root['body_name'] not in cfg.commands.motion.body_names:raise ValueError('Root body is not tracked')
    from isaaclab.managers import ObservationTermCfg
    from whole_body_tracking.tasks.future_tracking.root_mdp import future_root_vertical
    for name in ('policy','critic'):
        group=getattr(cfg.observations,name)
        if hasattr(group,OBSERVATION_NAME):raise ValueError('Root future term already configured')
        setattr(group,OBSERVATION_NAME,ObservationTermCfg(func=future_root_vertical,params=dict(command_name='motion',
                offsets_seconds=tuple(root['offsets_seconds']),enabled=root['mode']=='on',body_name=root['body_name'])))
    return cfg


def apply_cfg(cfg,future,root):
    return apply_root_cfg(joint.apply_cfg(cfg,future),root,future)


def restore_cfg(cfg,signature):
    return apply_root_cfg(joint.restore_cfg(cfg,signature),signature.get('future_root_reference'),signature.get('future_reference'))


def validate_export_metadata(meta):
    root=meta.get('future_root_reference')
    if root is None:return joint.validate_export_metadata(meta)
    future=meta.get('future_reference')
    if future is None:raise ValueError('Missing joint future metadata')
    validate_recipe(root,future)
    if root.get('implementation_sha256')!=implementation_sha256():raise ValueError('Root playback implementation differs from export')
    expected=joint.expected_policy_names(future)+[OBSERVATION_NAME]
    if list(meta['observation_names'])!=expected:raise ValueError('Unsupported root/joint observation layout')
    base={**meta,'observation_names':expected[:-1]}
    return joint.validate_export_metadata(base)
