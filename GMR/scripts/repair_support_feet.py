"""Independent G1 support-foot IK pass; retain the input's flight trajectory."""
import argparse
import copy
import hashlib
import json
import pickle
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import block_diag, diags, kron, vstack


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', required=True)
    p.add_argument('--curves', required=True)
    p.add_argument('--xml', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    source = pickle.loads(Path(args.motion).read_bytes())
    result = copy.deepcopy(source)
    desired = np.load(args.curves)['repaired_clearance']
    model = mj.MjModel.from_xml_path(args.xml)
    data = mj.MjData(model)
    groups = [[g for g in range(model.ngeom)
               if model.body(int(model.geom_bodyid[g])).name == side + '_ankle_roll_link'
               and model.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE]
              for side in ['left', 'right']]
    if [len(g) for g in groups] != [4, 4]:
        raise ValueError('Expected four sole spheres on each foot')
    soles = np.array(groups).ravel()
    radii = model.geom_size[soles, 0]
    n = len(desired)
    before, after = [], []
    corrections = np.zeros((n, 13))
    limits = model.jnt_range[1:13]

    def pose(i, x):
        data.qpos[:3] = source['root_pos'][i]
        data.qpos[2] += x[0]
        data.qpos[3:7] = source['root_rot'][i, [3, 0, 1, 2]]
        data.qpos[7:] = source['dof_pos'][i]
        data.qpos[7:19] += x[1:]
        mj.mj_forward(model, data)
        xyz = data.geom_xpos[soles].copy()
        xyz[:, 2] -= radii
        return xyz

    # Release gradually through takeoff/landing. A 3 cm release threshold caused
    # an abrupt knee correction when a single frame crossed that threshold.
    # Foot-height targets preserve the jump clearance throughout this blend.
    t = np.clip((desired - .003) / .077, 0, 1)
    support_weight = 1 - t * t * (3 - 2 * t)
    for i in range(n):
        ref = pose(i, np.zeros(13))
        before.append(ref[:, 2])
        if support_weight[i] == 0:
            continue
        target = ref.copy()
        target[:, 2] += support_weight[i] * (desired[i] - ref[:, 2])
        q = source['dof_pos'][i, :12]
        lo = np.r_[-.06, np.maximum(limits[:, 0] - q, -.4)]
        hi = np.r_[.06, np.minimum(limits[:, 1] - q, .4)]

        def residual(x):
            xyz = pose(i, x)
            return np.r_[(xyz[:, 2] - target[:, 2]) / .0005,
                         ((xyz[:, :2] - ref[:, :2]) / .02).ravel(),
                         x[0] / .025, x[1:] / .25]

        start = np.clip(np.zeros(13), lo + 1e-9, hi - 1e-9)
        fit = least_squares(residual, start, bounds=(lo, hi), max_nfev=60,
                            ftol=1e-7, xtol=1e-7, gtol=1e-7)
        corrections[i] = fit.x

    # Smooth the correction itself; blend back to zero at every flight apex.
    # Refit support frames with this as a weak prior to retain contact accuracy.
    smooth = gaussian_filter1d(corrections, sigma=.8, axis=0)
    for i in range(n):
        x = smooth[i] * support_weight[i]
        if support_weight[i] > 0:
            ref = pose(i, np.zeros(13))
            target_z = ref[:, 2] + support_weight[i] * (desired[i] - ref[:, 2])
            q = source['dof_pos'][i, :12]
            lo = np.r_[-.06, np.maximum(limits[:, 0] - q, -.4)]
            hi = np.r_[.06, np.minimum(limits[:, 1] - q, .4)]
            prior = x.copy()

            def refine(v):
                xyz = pose(i, v)
                return np.r_[(xyz[:, 2] - target_z) / .0005,
                             ((xyz[:, :2] - ref[:, :2]) / .02).ravel(),
                             v[0] / .025, v[1:] / .25, (v - prior) / .06]

            x = least_squares(refine, np.clip(x, lo + 1e-9, hi - 1e-9),
                              bounds=(lo, hi), max_nfev=50).x
        corrections[i] = x
        after.append(pose(i, x)[:, 2])
        result['root_pos'][i, 2] += x[0]
        result['dof_pos'][i, :12] += x[1:]
    before, after = np.asarray(before).reshape(n, 2, 4), np.asarray(after).reshape(n, 2, 4)
    # Optimize the whole sequence together: independent per-frame IK can choose
    # different knee branches and create jumps even when every foot is flat.
    references = np.array([pose(i, np.zeros(13)) for i in range(n)])
    targets = references[:, :, 2] + support_weight[:, None] * (desired[:, None] - references[:, :, 2])
    pose_scale = np.r_[.04, np.repeat(.4, 12)]
    accel_scale = np.r_[.008, np.repeat(.03, 12)]
    second = diags([np.ones(n-2), -2*np.ones(n-2), np.ones(n-2)], [0, 1, 2], shape=(n-2, n))
    acceleration_jacobian = kron(second, diags(1 / accel_scale), format='csr')
    base = np.c_[source['root_pos'][:, 2], source['dof_pos'][:, :12]]
    cache = {}

    def combined(x):
        if 'x' in cache and np.array_equal(cache['x'], x):
            return cache['residual'], cache['jacobian']
        values = x.reshape(n, 13)
        residuals, blocks = [], []
        for i in range(n):
            xyz = pose(i, values[i])
            residuals.extend([(xyz[:, 2] - targets[i]) / .00015,
                              ((xyz[:, :2] - references[i, :, :2]) / .02).ravel(),
                              values[i] / pose_scale])
            jac_xyz = []
            for g in soles:
                jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                mj.mj_jacGeom(model, data, jp, jr, int(g))
                jac_xyz.append(np.c_[np.array([0., 0., 1.]), jp[:, 6:18]])
            jac_xyz = np.asarray(jac_xyz)
            blocks.append(np.vstack([jac_xyz[:, 2] / .00015,
                                     jac_xyz[:, :2].reshape(16, 13) / .02,
                                     np.diag(1 / pose_scale)]))
        acceleration = np.diff(base + values, n=2, axis=0) / accel_scale
        residual = np.r_[np.concatenate(residuals), acceleration.ravel()]
        jacobian = vstack([block_diag(blocks, format='csr'), acceleration_jacobian], format='csr')
        cache.update(x=x.copy(), residual=residual, jacobian=jacobian)
        return residual, jacobian

    lower = np.c_[np.repeat(-.06, n), np.maximum(limits[:, 0] - source['dof_pos'][:, :12], -.4)]
    upper = np.c_[np.repeat(.06, n), np.minimum(limits[:, 1] - source['dof_pos'][:, :12], .4)]
    lower[support_weight == 0] = -1e-10
    upper[support_weight == 0] = 1e-10
    fit = least_squares(lambda x: combined(x)[0],
                        np.clip(corrections, lower + 1e-12, upper - 1e-12).ravel(),
                        jac=lambda x: combined(x)[1],
                        bounds=(lower.ravel(), upper.ravel()), max_nfev=80,
                        ftol=1e-5, gtol=1e-5, xtol=1e-5, tr_solver='lsmr',
                        x_scale='jac', tr_options={'maxiter': 200})
    corrections = fit.x.reshape(n, 13)
    corrections[support_weight == 0] = 0
    result = copy.deepcopy(source)
    after = []
    for i in range(n):
        xyz = pose(i, corrections[i])
        # Numerical IK tolerance is not permission to put the sole below ground.
        if xyz[:, 2].min() < .0005:
            corrections[i, 0] += .0005 - xyz[:, 2].min()
        after.append(pose(i, corrections[i])[:, 2])
        result['root_pos'][i, 2] += corrections[i, 0]
        result['dof_pos'][i, :12] += corrections[i, 1:]
    after = np.array(after).reshape(n, 2, 4)
    support = desired < .003
    flight = support_weight == 0
    metrics = {}
    for name, heights in [('before', before), ('after', after)]:
        metrics[name] = {side: {
            'fully_floating_over_1cm_frames': int(np.sum(heights[support, j].min(axis=1) > .01)),
            'max_sole_corner_height_m': float(heights[support, j].max()),
            'minimum_sole_height_m': float(heights[:, j].min()),
        } for j, side in enumerate(['left', 'right'])}
    report = {'support_frames': int(support.sum()), 'metrics': metrics,
              'flight_frames_unchanged': bool(np.array_equal(result['root_pos'][flight], source['root_pos'][flight])
                                             and np.array_equal(result['dof_pos'][flight], source['dof_pos'][flight])),
              'max_leg_correction_rad': float(np.abs(corrections[:, 1:]).max()),
              'max_root_z_correction_m': float(np.abs(corrections[:, 0]).max()),
              'max_leg_frame_step_before_rad': float(np.abs(np.diff(source['dof_pos'][:, :12], axis=0)).max()),
              'max_leg_frame_step_after_rad': float(np.abs(np.diff(result['dof_pos'][:, :12], axis=0)).max()),
              'physics_validated': False, 'foot_xy_locked_across_stance': False,
              'sequence_solver_success': bool(fit.success),
              'sequence_solver_evaluations': int(fit.nfev),
              'input_sha256': {s: hashlib.sha256(Path(s).read_bytes()).hexdigest()
                               for s in [args.motion, args.curves, args.xml]}}
    if not np.isfinite(result['dof_pos']).all() or after.min() < -.003:
        raise ValueError('Invalid correction or sole penetration over 3 mm')
    if max(metrics['after'][s]['max_sole_corner_height_m'] for s in ['left', 'right']) > .006:
        raise ValueError('Support foot not sufficiently flat: ' + json.dumps(report))
    result['support_foot_repair'] = report
    out.mkdir(parents=True)
    (out / 'motion.pkl').write_bytes(pickle.dumps(result))
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    np.savez(out / 'support_audit.npz', before=before, after=after,
             support=support, support_weight=support_weight, corrections=corrections)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
