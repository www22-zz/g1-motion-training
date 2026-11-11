"""Shared local-pipeline contact preparation and checkpoint compatibility.

No Isaac imports at module load: conversion, unit tests and preparation can use
the same helpers without starting a simulator or training process.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT/'source/whole_body_tracking/whole_body_tracking/utils'
sys.path.insert(0, str(UTILS))
from contact_labels import PROTOCOL, load_labels, sha256
from motion_storage import data_root, motion_name

URDF = ROOT/'source/whole_body_tracking/whole_body_tracking/assets/unitree_description/urdf/g1/main.urdf'
CONTACT_TASKS = ('G1ContactTrackingV1', 'G1ContactTrackingV2')


def labels_pointer(motion):
    motion=Path(motion).resolve()
    action=data_root()/motion_name(motion)
    suffix='' if motion==action/'beyondmimic'/'motion.npz' else '_'+hashlib.sha256(str(motion).encode()).hexdigest()[:10]
    return action/'annotations'/f'{motion.stem}{suffix}_contacts.json'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, default=str)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def publish_labels(motion, labels, urdf=URDF):
    """A per-motion pointer never rewrites the versioned annotation sidecar."""
    motion, labels = Path(motion).resolve(), Path(labels).resolve()
    data=load_labels(labels, motion, urdf)
    if not (data['contact_weight'] > 0).any():
        raise ValueError('All contact labels are uncertain; inspect/repair the reference before contact training')
    pointer = labels_pointer(motion)
    write_json(pointer, {'motion_file':str(motion),'motion_sha256':sha256(motion),
                         'urdf_sha256':sha256(urdf),'labels_file':str(labels),
                         'labels_sha256':sha256(labels),'protocol':PROTOCOL,
                         'algorithm_sha256':sha256(UTILS/'contact_labels.py')})
    return labels


def ensure_labels(motion, explicit=None, urdf=URDF):
    """Reuse matching published/manual labels, otherwise build an immutable cache.

    A changed reference/URDF/label algorithm gets a different cache key. A corrupt
    existing version fails loudly; it is never silently overwritten.
    """
    from contact_tracking.prepare import prepare
    motion, urdf = Path(motion).resolve(), Path(urdf).resolve()
    if explicit is not None:
        return publish_labels(motion, explicit, urdf)
    action = data_root()/motion_name(motion)
    pointer = labels_pointer(motion)
    if pointer.exists():
        published = json.loads(pointer.read_text())
        if (published.get('motion_sha256') == sha256(motion) and published.get('urdf_sha256') == sha256(urdf)
                and published.get('algorithm_sha256') == sha256(UTILS/'contact_labels.py')):
            labels = Path(published['labels_file'])
            if sha256(labels) != published['labels_sha256']:
                raise ValueError('Published contact labels changed; select a new annotation version explicitly')
            data=load_labels(labels, motion, urdf)
            if not (data['contact_weight'] > 0).any():
                raise ValueError('All contact labels are uncertain; inspect/repair the reference before contact training')
            return labels
    recipe = {'protocol':PROTOCOL,'motion_sha256':sha256(motion),'urdf_sha256':sha256(urdf),
              'on_m':.012,'off_m':.030,'guard_seconds':.020,'ground_z_m':0.,
              'algorithm_sha256':sha256(UTILS/'contact_labels.py')}
    key = hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()[:20]
    output = action/'annotations'/'contacts_auto'/f'{motion.stem}_{key}'
    labels = output/'contacts.npz'
    if not output.exists():
        output.parent.mkdir(parents=True,exist_ok=True)
        # Prepare under a private directory, then atomically publish a complete
        # version. Interrupted conversion cannot leave a valid-looking half cache.
        temporary_root = Path(tempfile.mkdtemp(prefix='.preparing-',dir=output.parent))
        temporary = temporary_root/'version'
        try:
            prepare(SimpleNamespace(motion=motion,output=temporary,urdf=urdf,
                    contact_on=.012,contact_off=.030,transition_seconds=.020,
                    ground_z=0.,overrides=None,render=False,preview=None))
            write_json(temporary/'recipe.json',recipe)
            try:
                temporary.rename(output)
            except OSError:
                if not output.exists():raise
        finally:
            shutil.rmtree(temporary_root)
    d = load_labels(labels,motion,urdf)
    if not (d['contact_weight'] > 0).any():
        raise ValueError('All contact labels are uncertain; inspect/repair the reference before contact training')
    publish_labels(motion,labels,urdf)
    print(f'CONTACT_LABELS_READY {labels}',flush=True)
    return labels


def checkpoint_labels(checkpoint, explicit=None):
    if explicit is not None:return Path(explicit).resolve()
    info_path = Path(checkpoint).resolve().parent/'run_info.json'
    info = json.loads(info_path.read_text())
    args = info.get('arguments') or {}
    path = args.get('contact_labels') or args.get('labels')
    if not path:raise ValueError('Checkpoint contact label path missing; provide --contact_labels explicitly')
    return Path(path).resolve()


def resolve_settings(motion, mode='auto', labels=None, weight=None, force=None, saved=None, checkpoint=None):
    if mode not in ('auto','on','off'):raise ValueError('Invalid contact supervision mode')
    inherited = bool(saved and saved.get('task') in CONTACT_TASKS)
    if saved and saved.get('task') not in (*CONTACT_TASKS,'G1FlatEnvCfg'):
        raise ValueError('Unsupported checkpoint task for the local tracking entry')
    enabled = inherited if mode == 'auto' and saved else mode != 'off'
    if saved and enabled != inherited:
        raise ValueError('Changing contact supervision is a new objective; use a new run, not --resume')
    weight = (saved['contact_weight'] if inherited else .5) if weight is None else weight
    force = (saved['force_threshold'] if inherited else 10.) if force is None else force
    if not math.isfinite(weight) or weight < 0 or not math.isfinite(force) or force <= 0:
        raise ValueError('Contact weight must be finite/nonnegative; force threshold finite/positive')
    if not enabled:
        if labels is not None:raise ValueError('Contact labels were supplied with supervision disabled')
        return {'enabled':False,'labels':None,'weight':weight,'force':force}
    if saved:
        labels = checkpoint_labels(checkpoint,labels)
        load_labels(labels,motion,URDF)
        if sha256(labels) != saved['contact_labels_sha256'] or weight != saved['contact_weight'] or force != saved['force_threshold']:
            raise ValueError('Resume contact labels/reward settings differ from the checkpoint')
    else:
        labels = ensure_labels(motion,labels)
    return {'enabled':True,'labels':str(Path(labels).resolve()),'weight':weight,'force':force}


def signature_fields(settings, saved=None):
    if not settings['enabled']:return {'task':'G1FlatEnvCfg'}
    task = saved['task'] if saved else 'G1ContactTrackingV2'
    paths = ([ROOT/'scripts/contact_tracking/train.py'] if task == 'G1ContactTrackingV1' else
             [ROOT/'scripts/train_local.py',Path(__file__)])
    paths += [ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/contact_tracking'/name for name in ('config.py','mdp.py')]
    paths += [UTILS/name for name in ('contact_labels.py','contact_terms.py')]
    digest = hashlib.sha256(b''.join(path.read_bytes() for path in paths)).hexdigest()
    if saved and digest != saved['contact_code_sha256']:
        raise ValueError('Contact implementation differs from the checkpoint; exact resume is not supported')
    return {'task':task,'contact_labels_sha256':sha256(settings['labels']),
            'contact_weight':settings['weight'],'force_threshold':settings['force'],'contact_code_sha256':digest}


def make_cfg(motion, settings):
    if settings['enabled']:
        from whole_body_tracking.tasks.contact_tracking.config import contact_cfg
        return contact_cfg(motion,settings['labels'],settings['weight'],settings['force'])
    from whole_body_tracking.tasks.tracking.config.g1.flat_env_cfg import G1FlatEnvCfg
    cfg=G1FlatEnvCfg()
    cfg.commands.motion.motion_file=str(Path(motion).resolve())
    return cfg


def checkpoint_cfg(motion, checkpoint, signature, labels=None):
    # Evaluation/playback must restore the objective but need not enforce source
    # byte identity: weights and contact artifact identity are checked separately.
    settings=resolve_settings(motion,labels=labels,saved=signature,checkpoint=checkpoint)
    return make_cfg(motion,settings)
