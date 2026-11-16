"""Evaluate a student alone: complete skills, 120s standing, and no-reset handoffs."""
import argparse
import itertools
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from multiteacher_dagger.model import NAMES
from multiteacher_dagger.environment import rollout
from multiteacher_dagger.inference import load_student
from multiteacher_dagger.storage import external, save_json, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--suite', choices=('basic', 'pairs'), default='basic')
    parser.add_argument('--idle-seconds', type=float, default=120.)
    parser.add_argument('--control-delay-ms', type=float)
    parser.add_argument('--seed', type=int, default=1001)
    parser.add_argument('--allow-validation-only', action='store_true')
    args = parser.parse_args()
    if args.idle_seconds <= 0:
        parser.error('--idle-seconds must be positive')
    report_path = external(args.report)
    if report_path.exists():
        parser.error('Use a new report filename')
    torch.set_num_threads(1)
    dispatcher, bundle = load_student(args.bundle, args.allow_validation_only, args.control_delay_ms, args.seed)
    sequences = [[]]+[[name] for name in NAMES[1:]]+[list(NAMES[1:])]
    if args.suite == 'pairs':
        sequences += list(map(list, itertools.permutations(NAMES[1:], 2)))
    cases = []
    for i, sequence in enumerate(sequences):
        if i:
            dispatcher.command('重置')  # Separate test case, never within a sequence.
        idle = args.idle_seconds if not sequence else 3.
        budget = int(idle/dispatcher.dt)+1000+sum(dispatcher.policies[n].frames+2*dispatcher.transition_steps
                                               for n in sequence)
        case = rollout(dispatcher, sequence, idle_seconds=idle, max_steps=budget)
        cases.append(case)
        print('CASE', i, sequence, 'passed', case['passed'], 'failed', case['failed'], flush=True)
    full_protocol = args.idle_seconds >= 120 and not bundle['validation_only']
    report = {'bundle': str(args.bundle.resolve()), 'bundle_sha256': sha(args.bundle),
              'completed_round': bundle['completed_round'], 'suite': args.suite,
              'validation_only': bundle['validation_only'], 'full_standing_protocol': full_protocol,
              'control_delay_ms': args.control_delay_ms, 'seed': args.seed, 'cases': cases,
              'all_cases_passed': all(c['passed'] and c['resets_within_episode'] == 0 for c in cases),
              'teacher_queries': dispatcher.teacher_queries,
              'teacher_control_steps': dispatcher.teacher_steps,
              'passed': full_protocol and all(c['passed'] and c['resets_within_episode'] == 0 for c in cases)
                        and dispatcher.teacher_queries == 0 and dispatcher.teacher_steps == 0}
    save_json(report_path, report)
    print('REPORT', report_path, 'PASSED', report['passed'], flush=True)


if __name__ == '__main__':
    main()
