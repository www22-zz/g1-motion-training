"""Create a new GMR reference with temporally coupled, contact-aware seams.

Only selected boundary windows are changed. Active motion outside the windows,
original training references and checkpoints are never overwritten.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import pickle

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from transition_interpolation import minimum_jerk_smooth


def audit_signals(poses, fps):
    return {name: float(np.max(np.abs(np.diff(poses, n=order, axis=0)*fps**order)))
            for name, order in [('peak_speed', 1), ('peak_acceleration', 2), ('peak_jerk', 3)]}


def geometry_report(model, before, after, windows):
    data = mj.MjData(model)
    foot_ids = [model.body(side+'_ankle_roll_link').id for side in ('left', 'right')]
    geoms = [i for i in range(model.ngeom)
             if model.geom_bodyid[i] in foot_ids and model.geom_contype[i]]
    if not geoms:
        raise ValueError('No foot collision geometry')

    def clearance(pose):
        data.qpos[:3] = pose[:3]; data.qpos[3:7] = pose[3:7][[3, 0, 1, 2]]; data.qpos[7:] = pose[7:]
        mj.mj_forward(model, data)
        heights = []
        for i in geoms:
            size = model.geom_size[i]; rotation = data.geom_xmat[i].reshape(3, 3)
            kind = model.geom_type[i]
            if kind == mj.mjtGeom.mjGEOM_SPHERE:
                support = size[0]
            elif kind in (mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_CYLINDER):
                z = abs(rotation[2, 2])
                support = size[1]*z+size[0]*(1 if kind == mj.mjtGeom.mjGEOM_CAPSULE else np.sqrt(max(0., 1-z*z)))
            elif kind == mj.mjtGeom.mjGEOM_BOX:
                support = np.abs(rotation[2])@size
            else:
                raise ValueError('Unsupported foot collision shape')
            heights.append(data.geom_xpos[i, 2]-support)
        return np.asarray(heights)

    selected = np.zeros(len(before), dtype=bool)
    for a, b in windows:
        selected[a:b+1] = True
    old = np.array([clearance(pose) for pose in before[selected]])
    new = np.array([clearance(pose) for pose in after[selected]])
    return {'minimum_sole_height_before_m': float(old.min()), 'minimum_sole_height_after_m': float(new.min()),
        'max_added_penetration_m': float(np.maximum(0., np.maximum(-new, 0)-np.maximum(-old, 0)).max()),
        'outside_windows_unchanged': bool(np.array_equal(before[~selected], after[~selected]))}


def optimize_window(model, original, fps, strength=64., max_nfev=35):
    """Joint trajectory solve: fidelity, temporal jerk and original foot paths."""
    data = mj.MjData(model)
    feet = [model.body(side+'_ankle_roll_link').id for side in ('left', 'right')]
    n, dimensions = original.shape
    fixed = 3
    free = n-2*fixed
    anchor = Rotation.from_quat(original[0, 3:7])
    rotations = (anchor.inv()*Rotation.from_quat(original[:, 3:7])).as_rotvec()
    if np.max(np.linalg.norm(rotations, axis=1)) > 2.8:
        raise ValueError('Rotation chart too large; use shorter boundary windows')
    reference = np.c_[original[:, :3], rotations, original[:, 7:]]
    scales = np.r_[[.008]*3, [.04]*3, [.06]*(dimensions-7)]
    strength = strength*(fps/30.)**6

    def feet_at(pose):
        data.qpos[:3] = pose[:3]
        data.qpos[3:7] = (anchor*Rotation.from_rotvec(pose[3:6])).as_quat()[[3, 0, 1, 2]]
        data.qpos[7:] = pose[6:]
        mj.mj_forward(model, data)
        return data.xpos[feet].copy(), data.xmat[feet].reshape(2, 3, 3).copy()

    initial_feet = [feet_at(pose) for pose in reference]
    target_pos = np.array([x[0] for x in initial_feet])
    target_rot = Rotation.from_matrix(np.array([x[1] for x in initial_feet]).reshape(-1, 3, 3))
    variables = reference.shape[1]
    trial = minimum_jerk_smooth(reference, strength)
    lo = np.broadcast_to(np.r_[[-np.inf]*6, model.jnt_range[1:, 0]], (free, variables)).copy()
    hi = np.broadcast_to(np.r_[[np.inf]*6, model.jnt_range[1:, 1]], (free, variables)).copy()
    # Keep changes local; do not manufacture a substantially different action.
    bounds = np.r_[[.02]*3, [.12]*3, [.18]*(variables-6)]
    lo = np.maximum(lo, reference[fixed:-fixed]-bounds)
    hi = np.minimum(hi, reference[fixed:-fixed]+bounds)
    if np.any(lo >= hi):
        raise ValueError('Reference has invalid joint bounds')

    def unpack(flat):
        poses = reference.copy(); poses[fixed:-fixed] = flat.reshape(free, variables)
        return poses

    # Third differences scale as dt^3; the squared penalty scales as fps^6
    # relative to its 30 Hz default. Feet couple pose channels within each frame.
    def residual(flat):
        poses = unpack(flat)
        current = [feet_at(pose) for pose in poses]
        fp = np.array([x[0] for x in current])
        fr = Rotation.from_matrix(np.array([x[1] for x in current]).reshape(-1, 3, 3))
        return np.r_[((poses-reference)/scales).ravel(),
                     (np.sqrt(strength)*np.diff(poses/scales, n=3, axis=0)).ravel(),
                     ((fp-target_pos)/.001).ravel(),
                     ((target_rot.inv()*fr).as_rotvec()/.015).ravel()]

    fidelity_rows = n*variables
    jerk_rows = (n-3)*variables
    rows = fidelity_rows+jerk_rows+n*12
    sparsity = lil_matrix((rows, free*variables), dtype=int)
    for i in range(fixed, n-fixed):
        columns = np.arange((i-fixed)*variables, (i-fixed+1)*variables)
        sparsity[i*variables+np.arange(variables), columns] = 1
        for a in range(max(0, i-3), min(i, n-4)+1):
            sparsity[fidelity_rows+a*variables+np.arange(variables), columns] = 1
        for offset in (fidelity_rows+jerk_rows, fidelity_rows+jerk_rows+n*6):
            sparsity[offset+i*6:offset+(i+1)*6, columns] = 1
    x0 = np.clip(trial[fixed:-fixed], lo+1e-10, hi-1e-10).ravel()
    result = least_squares(residual, x0, bounds=(lo.ravel(), hi.ravel()),
        jac_sparsity=sparsity.tocsr(), x_scale='jac', max_nfev=max_nfev,
        ftol=1e-5, xtol=1e-6, gtol=1e-5)
    poses = unpack(result.x)
    fp = np.array([feet_at(pose)[0] for pose in poses])
    output = np.c_[poses[:, :3], (anchor*Rotation.from_rotvec(poses[:, 3:6])).as_quat(), poses[:, 6:]]
    output[:fixed] = original[:fixed]; output[-fixed:] = original[-fixed:]
    diagnostics = {'solver_success': bool(result.success), 'solver_status': int(result.status),
        'solver_message': str(result.message), 'evaluations': result.nfev,
        'max_foot_path_change_m': float(np.linalg.norm(fp-target_pos, axis=-1).max()),
        'before_joint': audit_signals(original[:, 7:], fps), 'after_joint': audit_signals(output[:, 7:], fps),
        'max_joint_change_rad': float(np.abs(output[:, 7:]-original[:, 7:]).max())}
    return output, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion_file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New external output directory')
    parser.add_argument('--model', type=Path, default=Path(__file__).resolve().parents[2] / 'GMR/assets/unitree_g1/g1_mocap_29dof.xml')
    parser.add_argument('--window', type=int, nargs=2, action='append', metavar=('START', 'END'),
                        help='Inclusive GMR-frame boundary window; default: standing_transitions metadata')
    parser.add_argument('--strength', type=float, default=64.)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new output directory; never overwrite trained reference data')
    if not np.isfinite(args.strength) or args.strength <= 0:
        raise ValueError('Smoothing strength must be finite and positive')
    source_bytes = args.motion_file.read_bytes()
    source = pickle.loads(source_bytes)
    fps = float(source['fps'])
    poses = np.c_[source['root_pos'], source['root_rot'], source['dof_pos']]
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(poses).all():
        raise ValueError('Invalid motion fps or pose values')
    model = mj.MjModel.from_xml_path(str(args.model))
    if model.nq != poses.shape[1]:
        raise ValueError('Reference and model pose ordering/size differ')
    windows = args.window
    if windows is None:
        metadata = source.get('standing_transitions', {})
        if 'original_frame_range_zero_based' not in metadata:
            raise ValueError('No transition metadata; supply --window START END explicitly')
        first, last = metadata['original_frame_range_zero_based']
        hold = round(metadata.get('standing_hold_seconds_each', .5)*fps)
        tail = round(metadata.get('planted_recovery', {}).get('hold_seconds', .5)*fps)
        overlap = max(4, round(.2*fps))
        windows = [(max(0, hold-3), min(len(poses)-1, first+overlap)),
                   (max(0, last-overlap), max(last+overlap, len(poses)-tail+2))]
    windows = sorted(windows)
    if any(not 0 <= a < b < len(poses) or b-a < 7 for a, b in windows):
        raise ValueError('Invalid boundary windows')
    if any(right[0] <= left[1] for left, right in zip(windows, windows[1:])):
        raise ValueError('Boundary windows must not overlap')
    output = poses.copy(); reports = []
    for a, b in windows:
        smoothed, diagnostics = optimize_window(model, poses[a:b+1], fps, args.strength)
        output[a:b+1] = smoothed
        reports.append({'frames_inclusive': [a, b], **diagnostics})
    # Validate actual collision support heights, including non-spherical foot shapes.
    geometry = geometry_report(model, poses, output, windows)
    accepted = (all(r['solver_success'] for r in reports)
                and all(r['after_joint']['peak_jerk'] < r['before_joint']['peak_jerk'] for r in reports)
                and all(r['max_foot_path_change_m'] <= .003 for r in reports)
                and geometry['max_added_penetration_m'] <= .001)
    report = {'method': 'boundary-preserving temporally coupled jerk/contact optimization',
        'source': str(args.motion_file.resolve()), 'source_sha256': hashlib.sha256(source_bytes).hexdigest(),
        'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest(), 'fps': fps,
        'algorithm_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'windows': reports, 'geometry': geometry, 'accepted': accepted,
        'note': 'Kinematic validation only; dynamics and policy retraining not performed.'}
    args.output.mkdir(parents=True)
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    if not accepted:
        raise RuntimeError('Candidate failed geometry/smoothness guards; report saved, no motion published')
    candidate = copy.deepcopy(source)
    candidate['root_pos'], candidate['root_rot'], candidate['dof_pos'] = output[:, :3], output[:, 3:7], output[:, 7:]
    # Cached local-body coordinates no longer describe the edited pose trajectory.
    candidate['local_body_pos'] = None
    candidate['transition_smoothing'] = report
    with (args.output/'motion.pkl').open('xb') as stream:
        pickle.dump(candidate, stream)
    report['candidate_sha256'] = hashlib.sha256((args.output/'motion.pkl').read_bytes()).hexdigest()
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
