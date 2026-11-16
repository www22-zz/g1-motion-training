"""Frozen experts -> BC initialization -> online DAgger; no reward or PPO update."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from multiteacher_dagger.model import NAMES, PROTOCOL, Student, Replay
from multiteacher_dagger.environment import DaggerDispatcher, rollout
from multiteacher_dagger.storage import load_manifest, save_json, save_torch, export_student, sha


def collect(dispatcher, rng, max_steps=20000, smoke=False):
    cases = []
    actions = list(NAMES[1:])
    rng.shuffle(actions)
    for name in [None, *actions]:
        dispatcher.command('重置')  # Explicit episode boundary, never a skill handoff.
        case = rollout(dispatcher, [] if name is None else [name],
                       idle_seconds=float(rng.uniform(2., 5.)),
                       max_steps=min(max_steps, 100) if smoke else max_steps)
        cases.append(case)
    return cases


def optimize(student, optimizer, seed_replay, online_replay, updates, batch_size, device):
    student.train()
    total = 0.
    for _ in range(updates):
        if online_replay.groups:
            x0, a0 = seed_replay.sample(batch_size//2)
            x1, a1 = online_replay.sample(batch_size-batch_size//2)
            x, a = np.concatenate((x0, x1)), np.concatenate((a0, a1))
        else:
            x, a = seed_replay.sample(batch_size)
        observations = torch.as_tensor(x, device=device)
        targets = torch.as_tensor(a, device=device)
        loss = (student(observations)-targets).square().mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite DAgger loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
        optimizer.step()
        total += float(loss.detach())
    student.eval()
    return total/updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=40, help='Total completed DAgger rounds, also on resume')
    parser.add_argument('--warmup-updates', type=int, default=1000)
    parser.add_argument('--updates-per-round', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--capacity-per-group', type=int, default=4000)
    parser.add_argument('--beta-decay-rounds', type=int, default=10,
                        help='Teacher probability decays to zero at this global round')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Validation only: tiny optimization and bounded student rollouts')
    args = parser.parse_args()
    if (min(args.rounds, args.warmup_updates, args.updates_per_round, args.capacity_per_group, args.beta_decay_rounds) < 1
            or args.batch_size < 2 or not np.isfinite(args.lr) or args.lr <= 0):
        parser.error('Counts and learning rate must be positive; batch size must be at least two')
    if args.smoke and args.resume:
        parser.error('Smoke runs cannot resume')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    manifest = load_manifest(args.run_dir)
    data_dir = Path(manifest['data_dir'])
    last_path = args.run_dir/'last.pt'
    if last_path.exists() != args.resume:
        parser.error('Use --resume for an existing checkpoint; omit it for a fresh prepared run')
    identity = {k: getattr(args, k) for k in ('warmup_updates', 'updates_per_round', 'batch_size',
                'capacity_per_group', 'beta_decay_rounds', 'seed', 'lr', 'smoke')}
    dispatcher = DaggerDispatcher({k: v for k, v in manifest['teachers'].items() if k != 'standing'},
                                  standing_bundle=manifest['teachers']['standing'], seed=args.seed,
                                  transition_seconds=manifest['transition_seconds'])
    student = Student()
    online = Replay(args.capacity_per_group, args.seed+2)
    start = 0
    if args.resume:
        state = torch.load(last_path, map_location='cpu', weights_only=True)
        if state['protocol'] != PROTOCOL or state['identity'] != identity or state['validation_only']:
            raise ValueError('Training identity differs or this is a validation-only checkpoint')
        if state['manifest_sha256'] != sha(args.run_dir/'manifest.json'):
            raise ValueError('Checkpoint manifest changed')
        student.load_state_dict(state['student'])
        seed_replay = Replay.restore(state['seed_replay'])
        online = Replay.restore(state['online_replay'])
        rng.bit_generator.state = state['rng']
        dispatcher.rng.bit_generator.state = state['collector_rng']
        for name, sim in dispatcher.policies.items():
            sim.delay_rng.bit_generator.state = state['delay_rng'][name]
        torch.set_rng_state(state['torch_rng'])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        start = state['round']
    else:
        seed_replay = Replay(args.capacity_per_group, args.seed+1)
        dispatcher.recorder = seed_replay.add
        teacher_cases = collect(dispatcher, rng)
        save_json(data_dir/'reports/teacher_baseline.json', {'cases': teacher_cases,
                   'passed': all(c['passed'] for c in teacher_cases), 'groups': seed_replay.counts()})
        if not all(c['passed'] for c in teacher_cases):
            raise ValueError('A teacher baseline episode failed; inspect teacher_baseline.json before training')
        expected = {'idle:standing'} | {f'{stage}:{name}' for name in NAMES[1:]
                                        for stage in ('playing', 'transition', 'returning')}
        if set(seed_replay.groups) != expected:
            raise ValueError(f'Teacher seed coverage differs: {set(seed_replay.groups)^expected}')
        observations, _ = seed_replay.sample(8192)
        student.initialize(observations, dispatcher.policies['standing'].actor)
        save_torch(data_dir/'seed_replay.pt', seed_replay.state())
    student.to(args.device)
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)
    if args.resume:
        optimizer.load_state_dict(state['optimizer'])
    else:
        loss = optimize(student, optimizer, seed_replay, online,
                        5 if args.smoke else args.warmup_updates, args.batch_size, args.device)
        print(json.dumps({'stage': 'warmup', 'mse': loss, 'validation_only': args.smoke}), flush=True)
    rollout_student = copy.deepcopy(student).cpu().eval()
    dispatcher.student = rollout_student
    dispatcher.recorder = online.add
    stop = start+1 if args.smoke else args.rounds

    def checkpoint(round_number):
        value = {'protocol': PROTOCOL, 'identity': identity, 'validation_only': args.smoke,
                 'round': round_number, 'manifest_sha256': sha(args.run_dir/'manifest.json'),
                 'student': {k: v.detach().cpu().clone() for k, v in student.state_dict().items()},
                 'optimizer': optimizer.state_dict(), 'seed_replay': seed_replay.state(),
                 'online_replay': online.state(), 'rng': rng.bit_generator.state,
                 'collector_rng': dispatcher.rng.bit_generator.state,
                 'delay_rng': {n: p.delay_rng.bit_generator.state for n, p in dispatcher.policies.items()},
                 'torch_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        save_torch(args.run_dir/f'checkpoint_{round_number:04d}.pt', value)
        save_torch(last_path, value)
        bundle = export_student(student, manifest, round_number, args.smoke)
        save_torch(args.run_dir/f'student_{round_number:04d}.pt', bundle)
        save_torch(args.run_dir/'student_latest.pt', bundle)

    if not args.resume:
        checkpoint(0)
    try:
        for iteration in range(start+1, stop+1):
            tic = time.monotonic()
            dispatcher.beta = max(0., 1-iteration/args.beta_decay_rounds)
            rollout_student.load_state_dict({k: v.detach().cpu() for k, v in student.state_dict().items()})
            cases = collect(dispatcher, rng, smoke=args.smoke)
            loss = optimize(student, optimizer, seed_replay, online,
                            2 if args.smoke else args.updates_per_round, args.batch_size, args.device)
            record = {'round': iteration, 'beta': dispatcher.beta, 'supervised_mse': loss,
                      'cases': cases, 'groups': online.counts(), 'seconds': time.monotonic()-tic,
                      'student_steps': sum(c['student_steps'] for c in cases),
                      'teacher_steps': sum(c['teacher_steps'] for c in cases), 'validation_only': args.smoke}
            save_json(data_dir/f'reports/round_{iteration:04d}.json', record)
            checkpoint(iteration)
            with (data_dir/'training.jsonl').open('a') as output:
                output.write(json.dumps(record, ensure_ascii=False)+'\n')
            print(json.dumps({k: record[k] for k in ('round', 'beta', 'supervised_mse', 'seconds',
                                                      'student_steps', 'teacher_steps')}) , flush=True)
    except KeyboardInterrupt:
        print('Interrupted; resume from the last completed round:', last_path, flush=True)
    print('STUDENT_BUNDLE', args.run_dir/'student_latest.pt', flush=True)


if __name__ == '__main__':
    main()
