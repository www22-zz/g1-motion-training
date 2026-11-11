"""Optional reference-contact observations layered on frozen joint/root recipes."""
import hashlib
from pathlib import Path
import numpy as np
import root_future_workflow as base
from future_contact_reference import recipe,validate_recipe,validate_arrays,data_sha256,OBSERVATION_NAME
from contact_labels import load_labels,sha256
from contact_workflow import URDF

ROOT=Path(__file__).resolve().parents[1]


def add_options(parser):
    base.add_options(parser)
    parser.add_argument('--future_contact_reference',choices=('auto','on','off'),default='auto',
                        help='Future reference foot states and validity weights; off is an equal-size zero-input control.')


def implementation_sha256():
    paths=[ROOT/'source/whole_body_tracking/whole_body_tracking/utils/future_contact_reference.py',
           ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/future_tracking/contact_mdp.py',Path(__file__)]
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()


def validate_identity(spec,future):
    validate_recipe(spec,future)
    for key in ('labels_sha256','data_sha256','source_motion_sha256'):
        value=spec.get(key)
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):raise ValueError('Missing/invalid contact data identity')
    if type(spec.get('frame_count')) is not int or spec['frame_count']<2:raise ValueError('Invalid contact frame count')
    if spec.get('implementation_sha256')!=implementation_sha256():raise ValueError('Future contact implementation changed')


def resolve(motion,labels,future,mode='auto',saved=None):
    old=saved.get('future_contact_reference') if saved else None
    if saved and old is None:raise ValueError('Adding contact inputs requires a new run, not resume')
    if old:validate_identity(old,future)
    selected=(old['mode'] if old else 'on') if mode=='auto' else mode
    d=load_labels(labels,motion,URDF);result=recipe(selected,float(d['fps']),future['offsets_seconds'])
    result.update(labels_sha256=sha256(labels),data_sha256=data_sha256(d['contact_mask'],d['contact_weight']),
                  source_motion_sha256=sha256(motion),frame_count=len(d['contact_mask']),implementation_sha256=implementation_sha256())
    validate_identity(result,future)
    if old and old!=result:raise ValueError('Future contact mode, timing, labels or implementation changed; use a new run')
    return result


def apply_contact_cfg(cfg,contact,future):
    if contact is None:return cfg
    validate_identity(contact,future)
    path=getattr(cfg.commands.motion,'contact_labels',None)
    if not path:raise ValueError('Future contact observations require the reference-contact tracking command')
    d=load_labels(path,cfg.commands.motion.motion_file,cfg.commands.motion.contact_urdf)
    if (sha256(path)!=contact['labels_sha256'] or data_sha256(d['contact_mask'],d['contact_weight'])!=contact['data_sha256']
            or len(d['contact_mask'])!=contact['frame_count'] or sha256(cfg.commands.motion.motion_file)!=contact['source_motion_sha256']):
        raise ValueError('Observation labels differ from saved contact reference')
    from isaaclab.managers import ObservationTermCfg
    from whole_body_tracking.tasks.future_tracking.contact_mdp import future_foot_contact
    for name in ('policy','critic'):
        group=getattr(cfg.observations,name)
        if hasattr(group,OBSERVATION_NAME):raise ValueError('Contact future term already configured')
        setattr(group,OBSERVATION_NAME,ObservationTermCfg(func=future_foot_contact,params=dict(command_name='motion',
                offsets_seconds=tuple(contact['offsets_seconds']),enabled=contact['mode']=='on')))
    return cfg


def apply_cfg(cfg,future,root,contact):
    return apply_contact_cfg(base.apply_cfg(cfg,future,root),contact,future)


def restore_cfg(cfg,signature):
    return apply_contact_cfg(base.restore_cfg(cfg,signature),signature.get('future_contact_reference'),signature.get('future_reference'))


def validate_export_metadata(meta):
    contact=meta.get('future_contact_reference')
    if contact is None:return base.validate_export_metadata(meta)
    validate_identity(contact,meta.get('future_reference'))
    if not meta.get('future_root_reference'):raise ValueError('This contact extension requires the root window layout')
    names=list(meta['observation_names'])
    if not names or names[-1]!=OBSERVATION_NAME:raise ValueError('Missing or misplaced future contact observation')
    future=base.validate_export_metadata({**meta,'observation_names':names[:-1]})
    if meta.get('contact_labels_sha256')!=contact['labels_sha256'] or meta.get('motion_sha256')!=contact['source_motion_sha256']:
        raise ValueError('Export contact observation source differs from the training objective/reference')
    return future


def validate_payload(spec,payload):
    if not isinstance(payload,dict) or set(payload)!= {'mask','weight'}:raise ValueError('Missing portable contact labels')
    def array(value):
        if hasattr(value,'detach'):value=value.detach().cpu().numpy()
        return np.asarray(value)
    mask,weight=validate_arrays(array(payload['mask']),array(payload['weight']))
    if len(mask)!=spec['frame_count'] or data_sha256(mask,weight)!=spec['data_sha256']:
        raise ValueError('Portable contact data is corrupt or mismatched')
    return {'mask':mask.astype(np.float32),'weight':weight.astype(np.float32)}
