"""Measure motion fidelity separately from completion/fall thresholds.

Primary comparisons use the SAME dispatcher physics, delay, starting state,
reference clock and command. Native standalone expert runs are separate context,
because their geometry and initial placement differ from the dispatcher.
No training, rendering or checkpoint modification occurs here.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from multiteacher_dagger.environment import DaggerDispatcher
from multiteacher_dagger.inference import load_student
from multiteacher_dagger.storage import external, load_manifest, save_json, sha
from play_mujoco import Simulation


def relative_positions(positions, rotations, root_index):
    """Remove root translation and yaw only; retain errors in body tilt/pose."""
    result = positions-positions[:, root_index:root_index+1]
    yaw = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    return np.stack((c*result[..., 0]+s*result[..., 1],
                     -s*result[..., 0]+c*result[..., 1], result[..., 2]), axis=-1)


def best_lag_ms(actual, reference, dt, max_frames=10):
    """Positive lag means actual motion occurs later than the reference."""
    active = (np.ptp(reference, axis=0) > np.deg2rad(5)) & (actual.std(0) > 1e-4)
    if len(actual) < 2*max_frames+20 or not active.any():
        return None
    scores = []
    for lag in range(-max_frames, max_frames+1):
        if lag > 0:
            a, b = actual[lag:, active], reference[:-lag, active]
        elif lag < 0:
            a, b = actual[:lag, active], reference[-lag:, active]
        else:
            a, b = actual[:, active], reference[:, active]
        a, b = a-a.mean(0), b-b.mean(0)
        corr = (a*b).sum(0)/(np.sqrt((a*a).sum(0)*(b*b).sum(0))+1e-12)
        scores.append(float(corr.mean()))
    return int(np.argmax(scores)-max_frames)*dt*1000


def summarize(trace, joint_names, body_names, dt):
    q, ref = trace['q'], trace['q_ref']
    root = body_names.index('pelvis')
    p = relative_positions(trace['p'], trace['root_R'], root)
    p_ref = relative_positions(trace['p_ref'], trace['root_R_ref'], root)
    errors = np.linalg.norm(p-p_ref, axis=-1)
    joint_mse = np.mean((q-ref)**2, axis=0)
    actual_range = np.percentile(q, 95, axis=0)-np.percentile(q, 5, axis=0)
    ref_range = np.percentile(ref, 95, axis=0)-np.percentile(ref, 5, axis=0)
    active = ref_range > np.deg2rad(5)
    root_angles = np.arccos(np.clip((np.einsum('tij,tij->t', trace['root_R'], trace['root_R_ref'])-1)/2, -1, 1))
    result = {'frames': len(q), 'joint_rmse_deg': float(np.rad2deg(np.sqrt(joint_mse.mean()))),
              'body_heading_aligned_mean_cm': float(errors[:, [i for i, n in enumerate(body_names) if n != 'pelvis']].mean()*100),
              'root_height_mae_cm': float(np.abs(trace['p'][:, root, 2]-trace['p_ref'][:, root, 2]).mean()*100),
              'root_planar_error_mean_cm': float(np.linalg.norm(trace['p'][:, root, :2]-trace['p_ref'][:, root, :2], axis=-1).mean()*100),
              'root_orientation_mean_deg': float(np.rad2deg(root_angles).mean()),
              'best_motion_lag_ms': best_lag_ms(q, ref, dt),
              'reference_amplitude_gain_median': float(np.median(actual_range[active]/ref_range[active])) if active.any() else None,
              'joint_velocity_rmse_rad_s': float(np.sqrt(np.mean((trace['qd']-trace['qd_ref'])**2))),
              'joints': {n: {'rmse_deg': float(np.rad2deg(np.sqrt(joint_mse[i]))),
                              'actual_range_deg': float(np.rad2deg(actual_range[i])),
                              'reference_range_deg': float(np.rad2deg(ref_range[i]))}
                         for i, n in enumerate(joint_names)},
              'bodies_mean_error_cm': {n: float(errors[:, i].mean()*100) for i, n in enumerate(body_names)}}
    for group, names in {'legs': [n for n in joint_names if any(s in n for s in ('hip_', 'knee_', 'ankle_'))],
                         'arms': [n for n in joint_names if any(s in n for s in ('shoulder_', 'elbow_', 'wrist_'))],
                         'waist': [n for n in joint_names if n.startswith('waist_')]}.items():
        ids = [joint_names.index(n) for n in names]
        result[f'{group}_joint_rmse_deg'] = float(np.rad2deg(np.sqrt(joint_mse[ids].mean())))
    for group, names in {'wrist': ['left_wrist_yaw_link', 'right_wrist_yaw_link'],
                         'ankle': ['left_ankle_roll_link', 'right_ankle_roll_link']}.items():
        ids = [body_names.index(n) for n in names]
        result[f'{group}_mean_error_cm'] = float(errors[:, ids].mean()*100)
    # Ankle-origin speed is a proxy for support motion, not exact contact-patch slip.
    feet = [body_names.index(n) for n in ('left_ankle_roll_link', 'right_ankle_roll_link')]
    stance = trace['contact'][1:] & trace['contact'][:-1]
    speeds = np.linalg.norm(np.diff(trace['p'][:, feet, :2], axis=0)/dt, axis=-1)
    result['support_ankle_planar_speed_m_s'] = float(speeds[stance].mean()) if stance.any() else None
    if 'contact_ref' in trace:
        valid = trace['contact_weight'] > 0
        mismatch = (trace['contact'] != trace['contact_ref'])*trace['contact_weight']
        result['reference_contact_mismatch_fraction'] = float(mismatch[valid].sum()/trace['contact_weight'][valid].sum()) if valid.any() else None
    return result


def snapshot(sim, frame):
    data = sim.data
    feet = [sim.model.body(n).id for n in ('left_ankle_roll_link', 'right_ankle_roll_link')]
    touching = np.zeros(2, dtype=bool)
    for i, contact in enumerate(data.contact[:data.ncon]):
        first, second = sim.model.geom_bodyid[[contact.geom1, contact.geom2]]
        if 0 not in (first, second):
            continue
        body = int(second if first == 0 else first)
        if body in feet:
            force = np.zeros(6)
            sim.mj.mj_contactForce(sim.model, data, i, force)
            touching[feet.index(body)] |= force[0] > 10.
    result = {'frame': frame, 'q': data.qpos[sim.qpos_ids].copy(),
              'q_ref': sim.motion['joint_pos'][frame].copy(),
              'qd': data.qvel[sim.qvel_ids].copy(), 'qd_ref': sim.motion['joint_vel'][frame].copy(),
              'p': data.xpos[sim.body_ids].copy(),
              'p_ref': sim.motion['body_pos_w'][frame, sim.ref_body_ids].copy(),
              'root_R': data.xmat[sim.root_id].reshape(3, 3).copy(),
              'root_R_ref': Rotation.from_quat(sim.motion['body_quat_w'][frame, sim.ref_root]).as_matrix(),
              'contact': touching}
    if sim.future_contact_data is not None:
        result.update(contact_ref=sim.future_contact_data['mask'][frame].copy(),
                      contact_weight=sim.future_contact_data['weight'][frame].copy())
    return result


def stack(records):
    if not records:
        raise ValueError('No motion frames recorded')
    return {key: np.stack([r[key] for r in records]) for key in records[0]}


def dispatcher_trace(d):
    records = []
    d.command('重置')
    d.command('dancing')
    idle = 0
    start_completed = len(d.completed)
    start_failed = len(d.failed)
    for _ in range(2500):
        if d.state == 'playing' and d.active == 'dancing':
            records.append(snapshot(d.policies['dancing'], d.frame))
        d.tick()
        if d.state == 'fault':
            break
        done = d.state == 'idle' and len(d.completed) > start_completed
        idle = idle+1 if done else 0
        if idle*d.dt >= 3:
            break
    result = {'completed': d.completed[start_completed:], 'failed': d.failed[start_failed:],
              'returned_and_held': idle*d.dt >= 3, 'mode': 'dispatcher_same_physics',
              'physics_dt': float(d.base.model.opt.timestep),
              'collision_shape': d.base.meta.get('collision_shape', 'capsule')}
    return stack(records), result


def native_trace(sim, delay):
    sim.delay_override_ms = delay
    sim.reset(0)
    records, failed = [], []
    for frame in range(sim.frames-1):
        records.append(snapshot(sim, frame))
        sim.step(frame)
        reasons, _ = sim.tracking_failure(frame+1)
        if reasons:
            failed.append({'frame': frame+1, 'reasons': reasons})
            break
    return stack(records), {'completed': [] if failed else ['dancing'], 'failed': failed,
                             'mode': 'native_expert_reference_start',
                             'collision_shape': sim.meta.get('collision_shape', 'capsule'),
                             'physics_dt': float(sim.model.opt.timestep)}


def paired_metrics(student, expert, joint_names):
    n = min(len(student['q']), len(expert['q']))
    if not np.array_equal(student['frame'][:n], expert['frame'][:n]):
        raise ValueError('Student/expert clocks are not aligned')
    s, e = student['q'][:n], expert['q'][:n]
    sr = np.percentile(s, 95, axis=0)-np.percentile(s, 5, axis=0)
    er = np.percentile(e, 95, axis=0)-np.percentile(e, 5, axis=0)
    active = er > np.deg2rad(5)
    return {'common_frames': n,
            'same_frame_joint_deviation_from_expert_deg': float(np.rad2deg(np.sqrt(np.mean((s-e)**2)))),
            'student_expert_amplitude_ratio_median': float(np.median(sr[active]/er[active])) if active.any() else None,
            'amplitude_by_joint': {name: {'student_deg': float(np.rad2deg(sr[i])),
                                           'expert_deg': float(np.rad2deg(er[i])),
                                           'ratio': float(sr[i]/er[i]) if er[i] > np.deg2rad(5) else None}
                                   for i, name in enumerate(joint_names)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--rounds', nargs='+', type=int, default=[60, 80, 90, 100, 110, 130, 140, 150, 160])
    parser.add_argument('--delays', nargs='+', type=float, default=[0., 10., 20.])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = external(args.output)
    if out.exists() or 10. not in args.delays:
        parser.error('Use a new output directory and include nominal 10 ms delay')
    torch.set_num_threads(1)
    manifest = load_manifest(args.run_dir)
    teacher_path = Path(manifest['teachers']['dancing'])
    teacher_bundle = torch.load(teacher_path, map_location='cpu', weights_only=True)
    native = Simulation(teacher_bundle, Path(teacher_bundle['metadata']['motion_file']))
    teacher = DaggerDispatcher({k: v for k, v in manifest['teachers'].items() if k != 'standing'},
                               standing_bundle=manifest['teachers']['standing'], control_delay_ms=10., seed=1001)
    names = native.meta['joint_names']
    body_names = native.meta['body_names']
    dt = native.meta['control_dt']
    out.mkdir(parents=True)
    shutil.copy2(__file__, out/'compare_quality_source.py')
    results = {}
    latest = max(args.rounds)
    for delay in args.delays:
        teacher.control_delay_ms = delay
        expert_trace, status = dispatcher_trace(teacher)
        native_data, native_status = native_trace(native, delay)
        for label, trace, state in [('expert_shared', expert_trace, status), ('expert_native', native_data, native_status)]:
            key = f'{label}_delay{delay:g}'
            np.savez_compressed(out/f'{key}.npz', **trace)
            results[key] = {'status': state, 'metrics': summarize(trace, names, body_names, dt)}
            print(key, json.dumps({k: results[key]['metrics'][k] for k in ('joint_rmse_deg', 'body_heading_aligned_mean_cm', 'best_motion_lag_ms')}), flush=True)
        rounds = args.rounds if delay == 10. else [latest]
        for iteration in rounds:
            path = args.run_dir/f'student_{iteration:04d}.pt'
            student, _ = load_student(path, control_delay_ms=delay, seed=1001)
            trace, status = dispatcher_trace(student)
            key = f'student_{iteration:04d}_delay{delay:g}'
            np.savez_compressed(out/f'{key}.npz', **trace)
            results[key] = {'bundle': str(path), 'bundle_sha256': sha(path), 'status': status,
                            'metrics': summarize(trace, names, body_names, dt),
                            'vs_same_physics_expert': paired_metrics(trace, expert_trace, names)}
            print(key, json.dumps({k: results[key]['metrics'][k] for k in ('joint_rmse_deg', 'body_heading_aligned_mean_cm', 'best_motion_lag_ms')}), flush=True)
            # Persist completed comparisons even if a later candidate fails to load.
            save_json(out/'partial_results.json', results)
    report = {'action': 'dancing', 'control_dt': dt, 'joint_names': names, 'body_names': body_names,
              'teacher_bundle': str(teacher_path), 'teacher_sha256': sha(teacher_path),
              'manifest_sha256': sha(args.run_dir/'manifest.json'), 'results': results,
              'measurement': 'Pre-control state at each reference frame; same frame clock; no time warping.',
              'scope': 'Primary expert_shared/student comparisons share physics and initialization. Native expert uses cylinder geometry and reference initialization; it is contextual, not an isolated distillation comparison.',
              'metrics_notes': ['Body errors remove root translation and yaw, but retain tilt/pose errors.',
                                'Amplitude is percentile95-percentile5; ratios use joints with expert range >5 degrees.',
                                'Positive lag denotes delayed motion; correlation scans +/-200 ms.',
                                'Support ankle speed is a proxy, not true contact-patch slip.',
                                'No quality acceptance threshold or statistical success rate is inferred.']}
    save_json(out/'report.json', report)
    print('QUALITY_REPORT', out/'report.json', flush=True)


if __name__ == '__main__':
    main()
