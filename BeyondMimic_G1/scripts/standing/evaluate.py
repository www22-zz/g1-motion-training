"""Continuous physical standing on held-out resets; no in-episode state writes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from play_mujoco import Simulation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--bank', type=Path, default=Path('/home/wzq/motion_data/standing/beyondmimic/v001/reset_bank.npz'))
    p.add_argument('--seconds', type=float, default=120.)
    p.add_argument('--cases_per_source', type=int, default=2)
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    if args.seconds <= 3 or args.cases_per_source < 1:
        p.error('Use more than three seconds and at least one case per source.')
    torch.set_num_threads(1)
    bundle = torch.load(args.bundle, map_location='cpu', weights_only=True)
    sim = Simulation(bundle, Path(bundle['metadata']['motion_file']))
    sim.check_probes(bundle['probes'])
    bank = dict(np.load(args.bank, allow_pickle=False))
    if list(bank['joint_names']) != sim.meta['joint_names']:
        raise ValueError('Reset bank joint order differs.')
    names = bank['source_names'].tolist()
    expected_cases = 0
    feet = {sim.model.body(n).id for n in ('left_ankle_roll_link', 'right_ankle_roll_link')}
    results = []
    for source in range(4):
        candidates = np.flatnonzero((bank['source_id'] == source) & ~bank['train'])
        # Spread selections over the held-out trajectories, not adjacent frames.
        trial_ids = np.unique(bank['trial_id'][candidates])[:args.cases_per_source]
        if not len(trial_ids):
            raise ValueError(f'No held-out cases for source {source}.')
        expected_cases += len(trial_ids)
        for trial in trial_ids:
            index = candidates[bank['trial_id'][candidates] == trial][-1]
            sim.set_state(bank['root_pose'][index], bank['root_velocity'][index],
                          bank['joint_pos'][index], bank['joint_vel'][index])
            sim.previous_action[:] = bank['previous_action'][index]
            start_xy = sim.data.qpos[:2].copy()
            velocities, drift, up, support, nonfoot = [], [], [], [], []
            failure = None
            for step in range(round(args.seconds / sim.meta['control_dt'])):
                sim.step(0)
                if sim.data.xpos[sim.root_id, 2] < .35 or sim.data.xmat[sim.root_id].reshape(3, 3)[2, 2] < .5:
                    failure = 'fallen'
                    break
                if step * sim.meta['control_dt'] < 3:
                    continue
                velocities.append(float(np.linalg.norm(sim.data.qvel[:2])))
                drift.append(float(np.linalg.norm(sim.data.qpos[:2] - start_xy)))
                up.append(float(sim.data.xmat[sim.root_id].reshape(3, 3)[2, 2]))
                supported, other = set(), False
                for contact in sim.data.contact[:sim.data.ncon]:
                    if contact.dist > .002:
                        continue
                    body1, body2 = sim.model.geom_bodyid[[contact.geom1, contact.geom2]]
                    if 0 not in (body1, body2):
                        continue
                    body = int(body2 if body1 == 0 else body1)
                    if body in feet:
                        supported.add(body)
                    else:
                        other = True
                support.append(len(supported) == 2)
                nonfoot.append(other)
            metrics = {'source': names[source], 'trial_id': int(trial), 'bank_index': int(index),
                       'survived_seconds': (step + 1) * sim.meta['control_dt'], 'failure': failure,
                       'speed_rms': float(np.sqrt(np.mean(np.square(velocities)))) if velocities else None,
                       'max_drift_m': max(drift) if drift else None,
                       'minimum_up': min(up) if up else None,
                       'both_feet_fraction': float(np.mean(support)) if support else None,
                       'nonfoot_contact_fraction': float(np.mean(nonfoot)) if nonfoot else None,
                       'in_episode_state_writes': 0}
            metrics['passed'] = bool(not failure and velocities and metrics['speed_rms'] <= .05
                                     and metrics['max_drift_m'] <= .15 and metrics['minimum_up'] >= .95
                                     and metrics['both_feet_fraction'] >= .9
                                     and metrics['nonfoot_contact_fraction'] == 0.)
            results.append(metrics)
            print('STANDING_CASE', json.dumps(metrics), flush=True)
    report = {'bundle': str(args.bundle.resolve()), 'seconds': args.seconds, 'grace_seconds': 3,
              'bundle_sha256': hashlib.sha256(args.bundle.read_bytes()).hexdigest(),
              'bank_sha256': hashlib.sha256(args.bank.read_bytes()).hexdigest(),
              'passed': bool(len(results) == expected_cases and all(r['passed'] for r in results)),
              'cases': results, 'physics': 'continuously stepping; no pause or in-episode reset'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print('STANDING_VALIDATION', report['passed'], flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
