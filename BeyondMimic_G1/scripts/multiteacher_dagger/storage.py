"""External artifacts, pinned teachers, and restartable training state."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import torch

from multiteacher_dagger import ROOT
from multiteacher_dagger.model import PROTOCOL, NAMES
from multiteacher_dagger.environment import DaggerDispatcher
from mujoco_scheduler import verified_standing


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def save_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def external(path):
    path = Path(path).expanduser().resolve()
    if path.is_relative_to(ROOT):
        raise ValueError('Generated artifacts must stay outside the source repository')
    return path


def prepare(run_dir, selection_path, data_dir=None):
    run_dir = external(run_dir)
    data_dir = external(data_dir or Path('/home/wzq/motion_data/multiskill/four_actions_dagger')/run_dir.name)
    if run_dir.exists() or data_dir.exists() or run_dir == data_dir:
        raise ValueError('Use new, distinct model and data directories')
    selection = json.loads(selection_path.read_text())
    paths = {name: str(Path(path).resolve()) for name, path in selection['action_bundles'].items()}
    if set(paths) != set(NAMES)-{'standing'}:
        raise ValueError('The selection must pin all four action experts')
    for name, path in paths.items():
        if sha(path) != selection['action_bundle_sha256'][name]:
            raise ValueError(f'Selected teacher changed: {name}')
    standing = str(Path(selection['bundle']).resolve())
    if sha(standing) != selection['bundle_sha256']:
        raise ValueError('Selected standing teacher changed')
    verified_standing(Path(standing), Path(selection['validation_report']))
    dispatcher = DaggerDispatcher(paths, standing_bundle=standing)
    references = dispatcher.export_references()
    # Capture loaded portable helper modules and every file in this independent entry.
    files = set(Path(__file__).parent.glob('*.py'))
    for module in list(sys.modules.values()):
        path = getattr(module, '__file__', None)
        if path and Path(path).suffix == '.py' and Path(path).is_file() and Path(path).resolve().is_relative_to(ROOT):
            files.add(Path(path).resolve())
    sources = {str(path.relative_to(ROOT)): sha(path) for path in sorted(files)}
    run_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    save_torch(run_dir/'references.pt', references)
    all_paths = {**paths, 'standing': standing}
    manifest = {'protocol': PROTOCOL, 'run_dir': str(run_dir), 'data_dir': str(data_dir),
                'selection_file': str(selection_path.resolve()), 'selection_sha256': sha(selection_path),
                'teachers': all_paths, 'teacher_sha256': {k: sha(v) for k, v in all_paths.items()},
                'references_sha256': sha(run_dir/'references.pt'), 'source_sha256': sources,
                'shared_physics_from': 'squat', 'shared_collision_shape': dispatcher.base.meta.get('collision_shape'),
                'physics_dt': float(dispatcher.base.model.opt.timestep), 'control_dt': dispatcher.dt,
                'teacher_input_dimensions': {n: p.actor.input_dimension for n, p in dispatcher.policies.items()},
                'training_objective': 'supervised_action_MSE_only_no_PPO', 'transition_seconds': 1.5}
    for relative in sources:
        destination = data_dir/'source_snapshot'/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, destination)
    save_json(run_dir/'manifest.json', manifest)
    save_json(data_dir/'reports/preflight.json', {'passed': True, **manifest})
    return manifest


def load_manifest(run_dir, check_teachers=True):
    run_dir = external(run_dir)
    value = json.loads((run_dir/'manifest.json').read_text())
    if value['protocol'] != PROTOCOL or value['run_dir'] != str(run_dir):
        raise ValueError('Manifest protocol/path differs')
    if sha(run_dir/'references.pt') != value['references_sha256']:
        raise ValueError('Pinned reference package changed')
    for relative, expected in value['source_sha256'].items():
        if sha(ROOT/relative) != expected:
            raise ValueError(f'DAgger source changed; use a new run: {relative}')
    if check_teachers:
        for name, path in value['teachers'].items():
            if sha(path) != value['teacher_sha256'][name]:
                raise ValueError(f'Teacher changed: {name}')
    references = torch.load(run_dir/'references.pt', map_location='cpu', weights_only=True)
    for reference in references.values():
        meta = reference['metadata']
        if sha(meta['motion_file']) != meta['motion_sha256']:
            raise ValueError('Pinned motion reference changed')
    return value


def export_student(student, manifest, completed_round, validation_only=False):
    return {'protocol': PROTOCOL, 'completed_round': completed_round, 'validation_only': validation_only,
            'actor_state_dict': {k: v.detach().cpu().clone() for k, v in student.state_dict().items()},
            'references': torch.load(Path(manifest['run_dir'])/'references.pt', map_location='cpu', weights_only=True),
            'transition_seconds': manifest['transition_seconds'],
            'provenance': {'teacher_sha256': manifest['teacher_sha256'],
                           'references_sha256': manifest['references_sha256'],
                           'source_sha256': manifest['source_sha256']}}
