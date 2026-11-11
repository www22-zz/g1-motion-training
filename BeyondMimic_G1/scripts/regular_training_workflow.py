"""Shared preparation and objective options for local single-motion queues.

Keep training/controller implementations unchanged so existing checkpoint code
identities remain valid. The trainer resolves ``auto`` against the checkpoint.
"""
from pathlib import Path


def add_training_options(parser):
    parser.add_argument('--control_delay', choices=('auto', 'on', 'off'), default='auto',
                        help='auto: enable 0..20ms for new regular runs; inherit saved setting on resume')
    parser.add_argument(
        '--adaptive_tolerance', choices=('auto', 'on', 'off'), default='auto',
        help='auto: enable for new runs, inherit checkpoint setting on resume; off: fixed tolerance',
    )


def annotation_commands(project, python, motion):
    """Idempotent preparation also works when the NPZ conversion was cached."""
    project = Path(project)
    return [
        ('contact_labels', [python, project/'scripts/prepare_contacts.py', '--motion_file', motion]),
        ('activity_labels', [python, project/'scripts/motion_activity_workflow.py', '--motion_file', motion]),
    ]


def training_options(mode):
    if mode not in ('auto', 'on', 'off'):
        raise ValueError(f'Unknown adaptive tolerance mode: {mode}')
    return ['--adaptive_tolerance', mode]


def training_recipe(project, control_delay='auto', run_dir=None):
    """New regular runs use delay; saved runs retain their original entry/objective.

    Only read the already-written run_info; importing this helper never loads a
    simulator/checkpoint or allocates a run directory.
    """
    import json
    if control_delay not in ('auto', 'on', 'off'):
        raise ValueError(f'Unknown control delay mode: {control_delay}')
    scripts = Path(project)/'scripts'
    run = Path(run_dir) if run_dir is not None else None
    if run is None or not (run/'last.pt').exists():
        selected = 'on' if control_delay == 'auto' else control_delay
        return scripts/'train_control_delay.py', ['--control_delay', selected]
    info = json.loads((run/'run_info.json').read_text())
    signature = info['signature']
    inherited = bool(signature.get('control_delay'))
    if control_delay != 'auto' and (control_delay == 'on') != inherited:
        raise ValueError('Changing control delay requires a new run, not resuming an existing run')
    if signature.get('temporal_history_encoder') is not None:
        name = 'train_temporal_history.py'
    elif signature.get('actor_history') is not None:
        name = 'train_history_reference.py'
    elif signature.get('future_contact_reference') is not None:
        name = 'train_delayed_contact_future.py' if inherited else 'train_contact_future.py'
    elif signature.get('future_root_reference') is not None:
        if inherited:
            raise ValueError('Unsupported saved root-only delay entry')
        name = 'train_root_future.py'
    elif signature.get('future_reference') is not None:
        if inherited:
            raise ValueError('Unsupported saved joint-only delay entry')
        name = 'train_future_reference.py'
    elif inherited or 'delay_training_code_sha256' in signature:
        name = 'train_control_delay.py'
    else:
        name = 'train_local.py'
    flags = ['--control_delay', 'auto'] if name in ('train_control_delay.py', 'train_delayed_contact_future.py', 'train_history_reference.py', 'train_temporal_history.py') else []
    return scripts/name, flags
