"""Load only a shared student and its reference metadata, never expert weights."""
from pathlib import Path

import torch
from multiteacher_dagger import ROOT
from multiteacher_dagger.model import Student, PROTOCOL
from multiteacher_dagger.environment import DaggerDispatcher
from multiteacher_dagger.storage import sha


def load_student(path, allow_validation_only=False, control_delay_ms=None, seed=1001):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if bundle.get('protocol') != PROTOCOL:
        raise ValueError('Expected a standalone multi-teacher DAgger student bundle')
    if bundle['validation_only'] and not allow_validation_only:
        raise ValueError('This smoke checkpoint is validation-only, not a trained policy')
    for relative, expected in bundle['provenance']['source_sha256'].items():
        if sha(ROOT/relative) != expected:
            raise ValueError(f'Runtime source differs from this student: {relative}')
    student = Student().eval()
    student.load_state_dict(bundle['actor_state_dict'])
    dispatcher = DaggerDispatcher(references=bundle['references'], student=student, beta=0., seed=seed,
                                  transition_seconds=bundle['transition_seconds'], control_delay_ms=control_delay_ms)
    return dispatcher, bundle
