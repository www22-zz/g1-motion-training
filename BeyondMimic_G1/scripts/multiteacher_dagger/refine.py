"""Fork a completed DAgger run: prioritize tracking and practice late dance states.

The v1 trainer, actor, runtime and all original checkpoints stay unchanged.
Curriculum episodes have an explicitly reported teacher-controlled prefix;
periodic evaluations run the student alone from start to finish.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from multiteacher_dagger import ROOT
from multiteacher_dagger.model import NAMES, PROTOCOL, Replay, Student
from multiteacher_dagger.environment import DaggerDispatcher, rollout
from multiteacher_dagger.run import collect, optimize
from multiteacher_dagger.storage import external, export_student, load_manifest, save_json, save_torch, sha

RECIPE = 'priority_tracking_teacher_prefix_v1'


def group_weight(name):
    if name == 'playing:dancing':
        return 8.
    if name.startswith('playing:') or name == 'idle:standing':
        return 2.
    if name.startswith(('transition:', 'returning:')):
        return .5
    raise ValueError(f'Unknown replay group: {name}')


class PriorityReplay:
    """Keep the original reservoir; change only training sample probabilities."""
    def __init__(self, replay):
        self.replay = replay
        self.groups = replay.groups

    def sample(self, count):
        r = self.replay
        keys = sorted(r.groups)
        if not keys or count < 1:
            raise ValueError('Cannot sample empty priority replay')
        weights = np.array([group_weight(k) for k in keys])
        for key in keys:
            if key not in r._bins:
                bins = {}
                for i, (_, _, phase) in enumerate(r.groups[key]):
                    bins.setdefault(phase, []).append(i)
                r._bins[key] = list(bins.values())
        observations, targets = [], []
        for index in r.rng.choice(len(keys), size=count, p=weights/weights.sum()):
            key = keys[index]
            bins = r._bins[key]
            candidates = bins[int(r.rng.integers(len(bins)))]
            item = r.groups[key][candidates[int(r.rng.integers(len(candidates)))]]
            observations.append(item[0])
            targets.append(item[1])
        return np.stack(observations), np.stack(targets)


class FocusDispatcher(DaggerDispatcher):
    def __init__(self, *args, **kwargs):
        self.focus_phase = None
        self.focus_released = False
        super().__init__(*args, **kwargs)

    def set_focus(self, phase):
        if phase is not None and (not np.isfinite(phase) or not 0 <= phase < 1):
            raise ValueError('Prefix phase must be in [0,1)')
        self.focus_phase = phase
        self.focus_released = False

    def tick(self):
        if self.focus_phase is not None and not self.focus_released:
            if (self.state == 'playing' and self.active == 'dancing'
                    and self.frame >= round(self.focus_phase*(self.policies['dancing'].frames-1))):
                self.focus_released = True
            self.beta = 0. if self.focus_released else 1.
        else:
            self.beta = 0.
        super().tick()


def collect_refinement(dispatcher, rng, index, smoke=False):
    dispatcher.set_focus(None)
    dispatcher.control_delay_ms = None
    cases = collect(dispatcher, rng, smoke=smoke)
    for case in cases:
        case['kind'] = 'pure_student_single'
    # Simulate the prefix normally with its teacher, retaining the exact FIFO and
    # physical state. This is NOT a state reset to a reference frame mid-episode.
    phase = (.25, .5, .75)[index % 3]
    delay = (0., 5., 10., 15., 20.)[index % 5]
    dispatcher.set_focus(phase)
    dispatcher.control_delay_ms = delay
    dispatcher.command('重置')
    focused = rollout(dispatcher, ['dancing'], idle_seconds=3., max_steps=2000)
    focused.update(kind='teacher_prefix_curriculum', prefix_phase=phase, control_delay_ms=delay,
                   student_handoff_reached=dispatcher.focus_released)
    cases.append(focused)
    dispatcher.set_focus(None)
    dispatcher.control_delay_ms = None
    if not smoke:
        other = str(rng.choice(NAMES[1:4]))
        sequence = [other, 'dancing'] if index % 2 == 0 else ['dancing', other]
        dispatcher.command('重置')
        paired = rollout(dispatcher, sequence, idle_seconds=3., max_steps=4000)
        paired['kind'] = 'pure_student_pair'
        cases.append(paired)
    return cases


def fork_run(parent_file, run_dir, data_dir, identity):
    parent_file = parent_file.resolve()
    parent_manifest = load_manifest(parent_file.parent)
    parent = torch.load(parent_file, map_location='cpu', weights_only=True)
    if (parent['protocol'] != PROTOCOL or parent['validation_only']
            or parent['manifest_sha256'] != sha(parent_file.parent/'manifest.json')):
        raise ValueError('Expected a verified, non-smoke parent checkpoint')
    if run_dir.exists() or data_dir.exists() or run_dir == data_dir:
        raise ValueError('A refinement fork needs new model and data directories')
    manifest = copy.deepcopy(parent_manifest)
    manifest.update(run_dir=str(run_dir), data_dir=str(data_dir), recipe=RECIPE,
                    parent_checkpoint=str(parent_file), parent_checkpoint_sha256=sha(parent_file),
                    parent_round=parent['round'], refinement_identity=identity)
    relative = str(Path(__file__).resolve().relative_to(ROOT))
    manifest['source_sha256'][relative] = sha(__file__)
    run_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    shutil.copy2(parent_file.parent/'references.pt', run_dir/'references.pt')
    for relative, expected in manifest['source_sha256'].items():
        if sha(ROOT/relative) != expected:
            raise ValueError(f'Parent source changed: {relative}')
        destination = data_dir/'source_snapshot'/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/relative, destination)
    save_json(run_dir/'manifest.json', manifest)
    save_json(data_dir/'refinement_config.json', manifest)
    return manifest, parent


def evaluate(run_dir, data_dir, iteration):
    report_file = data_dir/f'reports/eval_{iteration:04d}_basic.json'
    command = [sys.executable, str(ROOT/'scripts/multiteacher_dagger/evaluate.py'),
               '--bundle', str(run_dir/f'student_{iteration:04d}.pt'),
               '--suite', 'basic', '--report', str(report_file)]
    subprocess.run(command, check=True)
    report = json.loads(report_file.read_text())
    print('PURE_STUDENT_EVALUATION', iteration, 'PASSED', report['passed'], flush=True)
    # Record passing rounds without changing any selected expert or controller.
    if report['passed']:
        record_file = data_dir/'reports/passed_basic_rounds.json'
        records = json.loads(record_file.read_text()) if record_file.exists() else []
        records.append({'round': iteration, 'report': str(report_file),
                        'bundle': str(run_dir/f'student_{iteration:04d}.pt')})
        save_json(record_file, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-checkpoint', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--rounds', type=int, default=160, help='Global final round, including parent rounds')
    parser.add_argument('--updates-per-round', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--eval-every', type=int, default=10)
    parser.add_argument('--checkpoint-every', type=int, default=10,
                        help='Archive full replay checkpoints at this interval; last.pt updates every round')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if (min(args.rounds, args.updates_per_round, args.eval_every, args.checkpoint_every) < 1 or args.batch_size < 2
            or not np.isfinite(args.lr) or args.lr <= 0 or (args.resume and args.smoke)):
        parser.error('Positive counts/lr required; smoke runs cannot resume')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    run_dir = external(args.run_dir)
    data_dir = external(args.data_dir or Path('/home/wzq/motion_data/multiskill/four_actions_dagger')/run_dir.name)
    identity = {key: getattr(args, key) for key in ('updates_per_round', 'batch_size', 'lr', 'seed',
                                                 'eval_every', 'checkpoint_every', 'smoke')}
    identity['recipe'] = RECIPE
    if not run_dir.exists():
        if args.resume:
            parser.error('Cannot resume a nonexistent refinement run')
        manifest, state = fork_run(args.parent_checkpoint, run_dir, data_dir, identity)
    else:
        manifest = load_manifest(run_dir)
        if (manifest.get('recipe') != RECIPE or manifest['refinement_identity'] != identity
                or manifest['parent_checkpoint'] != str(args.parent_checkpoint.resolve())
                or manifest['data_dir'] != str(data_dir)):
            raise ValueError('Refinement identity/path differs; use a new run')
        if (run_dir/'last.pt').exists() != args.resume:
            parser.error('Use --resume for existing training checkpoints')
        source = run_dir/'last.pt' if args.resume else args.parent_checkpoint
        state = torch.load(source, map_location='cpu', weights_only=True)
        if args.resume and (state['identity'] != identity or state['validation_only']
                            or state['manifest_sha256'] != sha(run_dir/'manifest.json')):
            raise ValueError('Refinement checkpoint identity differs')
        if not args.resume and sha(args.parent_checkpoint) != manifest['parent_checkpoint_sha256']:
            raise ValueError('Parent checkpoint changed after preparation')
    if args.prepare_only:
        print('REFINEMENT_PREPARED', run_dir, flush=True)
        return
    if not args.smoke and args.rounds <= state['round']:
        parser.error('--rounds must exceed the saved global round')
    seed_replay, online = Replay.restore(state['seed_replay']), Replay.restore(state['online_replay'])
    seed_sampler, online_sampler = PriorityReplay(seed_replay), PriorityReplay(online)
    student = Student()
    student.load_state_dict(state['student'])
    student.to(args.device)
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)
    optimizer.load_state_dict(state['optimizer'])
    for group in optimizer.param_groups:
        group['lr'] = args.lr
    dispatcher = FocusDispatcher({k: v for k, v in manifest['teachers'].items() if k != 'standing'},
                                 standing_bundle=manifest['teachers']['standing'], seed=args.seed,
                                 transition_seconds=manifest['transition_seconds'], beta=0.)
    rollout_student = copy.deepcopy(student).cpu().eval()
    dispatcher.student = rollout_student
    dispatcher.recorder = online.add
    rng = np.random.default_rng(args.seed)
    if args.resume:
        rng.bit_generator.state = state['rng']
        dispatcher.rng.bit_generator.state = state['collector_rng']
        for name, sim in dispatcher.policies.items():
            sim.delay_rng.bit_generator.state = state['delay_rng'][name]
        torch.set_rng_state(state['torch_rng'])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    start = state['round']
    stop = start+1 if args.smoke else args.rounds

    def checkpoint(iteration):
        saved = {'protocol': PROTOCOL, 'identity': identity, 'validation_only': args.smoke,
                 'round': iteration, 'manifest_sha256': sha(run_dir/'manifest.json'),
                 'student': {k: v.detach().cpu().clone() for k, v in student.state_dict().items()},
                 'optimizer': optimizer.state_dict(), 'seed_replay': seed_replay.state(),
                 'online_replay': online.state(), 'rng': rng.bit_generator.state,
                 'collector_rng': dispatcher.rng.bit_generator.state,
                 'delay_rng': {n: p.delay_rng.bit_generator.state for n, p in dispatcher.policies.items()},
                 'torch_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        if (iteration == start or iteration == stop
                or (iteration-manifest['parent_round']) % args.checkpoint_every == 0):
            save_torch(run_dir/f'checkpoint_{iteration:04d}.pt', saved)
        save_torch(run_dir/'last.pt', saved)
        bundle = export_student(student, manifest, iteration, args.smoke)
        save_torch(run_dir/f'student_{iteration:04d}.pt', bundle)
        save_torch(run_dir/'student_latest.pt', bundle)

    if not args.resume:
        checkpoint(start)
    try:
        for iteration in range(start+1, stop+1):
            tic = time.monotonic()
            rollout_student.load_state_dict({k: v.detach().cpu() for k, v in student.state_dict().items()})
            cases = collect_refinement(dispatcher, rng, iteration-manifest['parent_round']-1, args.smoke)
            loss = optimize(student, optimizer, seed_sampler, online_sampler,
                            2 if args.smoke else args.updates_per_round, args.batch_size, args.device)
            record = {'round': iteration, 'recipe': RECIPE, 'supervised_mse': loss, 'cases': cases,
                      'groups': online.counts(), 'seconds': time.monotonic()-tic, 'validation_only': args.smoke}
            save_json(data_dir/f'reports/round_{iteration:04d}.json', record)
            checkpoint(iteration)
            with (data_dir/'training.jsonl').open('a') as output:
                output.write(json.dumps(record, ensure_ascii=False)+'\n')
            print(json.dumps({k: record[k] for k in ('round', 'recipe', 'supervised_mse', 'seconds')}), flush=True)
            if not args.smoke and ((iteration-manifest['parent_round']) % args.eval_every == 0 or iteration == stop):
                # Preserve training RNG across creation of the independent evaluator.
                evaluate(run_dir, data_dir, iteration)
    except KeyboardInterrupt:
        print('Interrupted; resume from the last completed refinement round:', run_dir/'last.pt', flush=True)
    print('STUDENT_BUNDLE', run_dir/'student_latest.pt', flush=True)


if __name__ == '__main__':
    main()
