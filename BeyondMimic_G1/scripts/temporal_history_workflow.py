"""Actor-only history architecture recipe; legacy history identity stays frozen."""
import copy
import hashlib
from contact_workflow import ROOT, UTILS
from temporal_history import MODEL_CLASS, recipe, validate
from history_workflow import create_env, restore_cfg as restore_history


def implementation_sha256():
    paths = [UTILS/'temporal_history.py', UTILS/'rsl_temporal_history.py',
             ROOT/'scripts/train_temporal_history.py', ROOT/'scripts/temporal_history_smoke.py',
             __file__]
    from pathlib import Path
    return hashlib.sha256(b''.join(Path(p).read_bytes() for p in paths)).hexdigest()


def resolve(saved=None):
    spec = {**recipe(), 'implementation_sha256': implementation_sha256()}
    if saved is not None and saved.get('temporal_history_encoder') != spec:
        raise ValueError('Changing to/from a temporal encoder or its implementation requires a new run')
    return spec


def validate_identity(spec):
    validate(spec)
    if spec.get('implementation_sha256') != implementation_sha256():
        raise ValueError('Temporal history implementation differs from saved run')
    return spec


def actor_config(config, spec):
    validate_identity(spec)
    return {**copy.deepcopy(config), 'class_name': MODEL_CLASS, 'encoder_spec': copy.deepcopy(spec)}


def validate_signature(signature):
    spec = signature.get('temporal_history_encoder')
    actor = signature['actor']
    if spec is None:
        if actor['class_name'] == MODEL_CLASS:
            raise ValueError('Missing temporal encoder signature')
        return
    validate_identity(spec)
    if actor.get('class_name') != MODEL_CLASS or actor.get('encoder_spec') != spec:
        raise ValueError('Temporal encoder actor configuration mismatch')
    if (signature.get('actor_history') or {}).get('mode') != 'on':
        raise ValueError('Temporal encoder v1 requires real received history')


def restore_cfg(cfg, signature):
    validate_signature(signature)
    return restore_history(cfg, signature)


def validate_export_metadata(meta):
    from history_workflow import validate_export_metadata as validate_history
    spec = meta.get('temporal_history_encoder')
    actor = meta.get('actor_config', {})
    if spec is not None or actor.get('class_name') == MODEL_CLASS:
        validate_signature({'temporal_history_encoder': spec, 'actor': actor,
                            'actor_history': meta.get('actor_history')})
    return validate_history(meta)
