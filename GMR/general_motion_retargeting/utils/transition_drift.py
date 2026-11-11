"""Reduce artificial bookend slip using planted-foot, temporally coupled IK.

Only padded standing transitions are edited. The original action is retained
exactly. A non-supporting foot makes an explicit short swing to the final stance,
rather than being dragged along the floor or locked while it is still moving.
"""
import copy
from dataclasses import asdict, dataclass

import mujoco as mj
import numpy as np
from scipy.interpolate import BPoly
from scipy.spatial.transform import Rotation, Slerp
from scipy.optimize import least_squares
from scipy.sparse import block_diag, diags, kron, vstack

from .foot_grounding import SoleKinematics
from .standing_transitions import FOOT_BODIES, check_joint_limits


@dataclass(frozen=True)
class DriftConfig:
    support_height_m: float = .012
    flat_spread_m: float = .02
    support_speed_m_s: float = .15
    support_turn_rate_rad_s: float = 1.
    swing_height_m: float = .035
    settle_seconds: float = .8
    max_root_xy_m: float = .2
    max_root_z_m: float = .06
    max_leg_change_rad: float = .6
    max_anchor_drift_m: float = .008
    max_target_error_m: float = .015
    max_evaluations: int = 80

    def validate(self):
        for key, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'Invalid {key}')
        if self.max_evaluations != int(self.max_evaluations):
            raise ValueError('max_evaluations must be an integer')


class TransitionKinematics(SoleKinematics):
    def __init__(self, model):
        super().__init__(model)
        self.dofs = np.r_[0, 1, 2, model.jnt_dofadr[self.joint_ids]]
        self.feet = [model.body(name).id for name in FOOT_BODIES]

    def feet_pose(self):
        return (self.data.xpos[self.feet].copy(),
                self.data.xmat[self.feet].reshape(2, 3, 3).copy())


def core_interval(motion, entry_end=None, exit_start=None):
    n = len(motion['root_pos'])
    if (entry_end is None) != (exit_start is None):
        raise ValueError('Supply both --entry_end and --exit_start, or neither')
    if entry_end is None:
        metadata = motion.get('standing_transitions', {})
        if 'original_frame_range_zero_based' not in metadata:
            raise ValueError('Missing bookend metadata; supply --entry_end and --exit_start explicitly')
        entry_end, exit_start = metadata['original_frame_range_zero_based']
    if not (isinstance(entry_end, (int, np.integer)) and isinstance(exit_start, (int, np.integer))
            and 4 <= entry_end < exit_start <= n - 5):
        raise ValueError('Need nonoverlapping bookends with at least four padded frames each')
    return int(entry_end), int(exit_start)


def choose_support(points, core_points, core_rotations, fps, mode, cfg):
    height = points[:, :, 2]
    speed = np.linalg.norm(np.diff(core_points.mean(2)[:, :, :2], axis=0), axis=2).max(0) * fps
    turn_rate = np.array([(Rotation.from_matrix(core_rotations[:-1, side]).inv()
                          * Rotation.from_matrix(core_rotations[1:, side])).magnitude().max()*fps
                         for side in range(2)])
    if mode == 'auto':
        selected = ((height.min(1) >= -.001) & (height.min(1) <= cfg.support_height_m)
                    & (np.ptp(height, axis=1) <= cfg.flat_spread_m) & (speed <= cfg.support_speed_m_s)
                    & (turn_rate <= cfg.support_turn_rate_rad_s))
    elif mode in ('left', 'right', 'both'):
        selected = np.array([mode in ('left', 'both'), mode in ('right', 'both')])
    else:
        raise ValueError('Unknown support mode')
    if not selected.any():
        raise ValueError('No reliable flat, slow support foot at the join; choose a different endpoint '
                         'or specify a reviewed support side')
    if np.any(height[selected].min(1) < -.001) or np.any(height[selected].min(1) > cfg.support_height_m):
        raise ValueError('Selected support foot is not grounded; repair reference heights first')
    if np.any(np.ptp(height[selected], axis=1) > cfg.flat_spread_m):
        raise ValueError('Selected foot is rolling; do not lock a heel/toe pivot as full-sole support')
    return selected, speed, turn_rate


def smoothstep(u):
    u = np.clip(u, 0, 1)
    return np.clip(u**3 * (10 + u * (-15 + 6*u)), 0, 1)


def repair_transition_drift(motion, model, config=None, *, entry_end=None, exit_start=None,
                            entry_support='auto', exit_support='auto', progress=None):
    cfg = config or DriftConfig()
    cfg.validate()
    if motion.get('transition_drift_repair') is not None:
        raise ValueError('Already repaired; choose the previous input to create another variant')
    p, q, j = [np.asarray(motion[k]) for k in ('root_pos', 'root_rot', 'dof_pos')]
    n, fps = len(p), float(motion['fps'])
    if (p.shape != (n, 3) or q.shape != (n, 4) or j.shape != (n, 29)
            or any(a.dtype.kind != 'f' or not np.isfinite(a).all() for a in (p, q, j))
            or not np.isfinite(fps) or fps <= 0
            or not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-3, rtol=0)
            or motion.get('quaternion_order', 'xyzw') != 'xyzw'):
        raise ValueError('Expected finite G1 motion, Z-up, xyzw root quaternions')
    a, b = core_interval(motion, entry_end, exit_start)
    kin = TransitionKinematics(model)
    if 'joint_names' in motion and list(motion['joint_names']) != [model.joint(i).name for i in range(1, model.njnt)]:
        raise ValueError('Motion joint order differs from model qpos')
    for key, value in motion.items():
        if key not in ('root_pos', 'root_rot', 'dof_pos', 'local_body_pos', 'joint_names', 'link_body_list'):
            if isinstance(value, np.ndarray) and value.ndim and len(value) == n:
                raise ValueError(f'Frame-aligned field {key} needs explicit recomputation')
    check_joint_limits(model, j)
    before, body_position, body_rotation = [], [], []
    for pose in zip(p, q, j):
        before.append(kin.evaluate(*pose).reshape(2, 4, 3))
        position, rotation = kin.feet_pose()
        body_position.append(position)
        body_rotation.append(rotation)
    before, body_position, body_rotation = map(np.asarray, (before, body_position, body_rotation))
    out = copy.deepcopy(motion)
    out['root_pos'], out['dof_pos'] = p.copy(), j.copy()
    reports, traces, reasons = [], {}, []
    for name, ids, core_ids, mode in (
        ('entry', np.arange(a, -1, -1), np.arange(a, min(a+3, b+1)), entry_support),
        ('exit', np.arange(b, n), np.arange(max(a, b-2), b+1), exit_support),
    ):
        length = len(ids)
        planted, speed, turn_rate = choose_support(before[ids[0]], before[core_ids], body_rotation[core_ids], fps, mode, cfg)
        src_p, src_q, src_j, src_points = p[ids], q[ids], j[ids], before[ids]
        times = np.arange(length) / fps
        active_time = max(3/fps, times[-1] - float(motion.get('standing_transitions', {}).get('standing_hold_seconds_each', .5)))
        settle = min(cfg.settle_seconds, active_time)
        phase = np.clip(times / settle, 0, 1)
        goal_shift = (src_points[0, planted, :, :2].mean(1)
                      - src_points[-1, planted, :, :2].mean(1)).mean(0)
        root_preference = src_p.astype(float).copy()
        root_preference[:, :2] += smoothstep(times / active_time)[:, None] * goal_shift
        target = np.repeat(src_points[[0]], length, axis=0)
        weights = np.ones((length, 2)) / .001
        for side in np.flatnonzero(~planted):
            start_body = body_position[ids[0], side]
            goal_body = body_position[ids[-1], side].copy()
            goal_body[:2] += goal_shift
            start_rot, goal_rot = body_rotation[ids[0], side], body_rotation[ids[-1], side]
            # Respect the original one-sided boundary velocity before settling.
            velocity = (body_position[ids[1], side] - start_body) * fps
            body_path = BPoly.from_derivatives([0., settle],
                [[start_body, velocity, np.zeros(3)], [goal_body, np.zeros(3), np.zeros(3)]])(np.minimum(times, settle))
            rotations = Slerp([0., 1.], Rotation.from_matrix([start_rot, goal_rot]))(smoothstep(phase)).as_matrix()
            start_centres = src_points[0, side].copy()
            start_centres[:, 2] += kin.radii.reshape(2, 4)[side]
            local_centres = (start_centres - start_body) @ start_rot
            offsets = np.einsum('tij,kj->tki', rotations, local_centres)
            radii = kin.radii.reshape(2, 4)[side]
            start_height = src_points[0, side, :, 2].min()
            goal_height = max(.001, src_points[-1, side, :, 2].min())
            height = ((1-smoothstep(phase))*start_height + smoothstep(phase)*goal_height
                      + cfg.swing_height_m * np.sin(np.pi*phase)**2)
            body_path[:, 2] = height - (offsets[:, :, 2] - radii).min(1)
            target[:, side] = body_path[:, None] + offsets
            target[:, side, :, 2] -= radii
            # Match the existing boundary motion before introducing a new swing.
            # An immediate lift can reverse a rapidly extending knee in one frame.
            blend = smoothstep((times - 2/fps) / .2)
            target[:, side] = ((1-blend[:, None, None])*src_points[:, side]
                              + blend[:, None, None]*target[:, side])
            weights[:, side] = np.where(phase < 1, 1/.003, 1/.001)
        limits = model.jnt_range[kin.joint_ids]
        low = np.c_[np.tile([-cfg.max_root_xy_m, -cfg.max_root_xy_m, -cfg.max_root_z_m], (length, 1)),
                    np.maximum(limits[:, 0] - src_j[:, kin.columns], -cfg.max_leg_change_rad)]
        high = np.c_[np.tile([cfg.max_root_xy_m, cfg.max_root_xy_m, cfg.max_root_z_m], (length, 1)),
                     np.minimum(limits[:, 1] - src_j[:, kin.columns], cfg.max_leg_change_rad)]
        # Keep the join and two neighboring padded samples exact, preserving the
        # original one-sided finite-difference velocity and acceleration.
        low[:3], high[:3] = -1e-11, 1e-11
        d1 = diags([-np.ones(length-1), np.ones(length-1)], [0, 1], shape=(length-1, length))
        d2 = diags([np.ones(length-2), -2*np.ones(length-2), np.ones(length-2)], [0, 1, 2], shape=(length-2, length))
        rates = np.r_[np.repeat(.4, 3), np.repeat(3., 12)]
        acceleration = np.r_[np.repeat(4., 3), np.repeat(30., 12)]
        temporal = vstack([kron(d1, diags(fps/rates)), kron(d2, diags(fps**2/acceleration))], format='csr')
        prior_scale = np.r_[.06, .06, .03, np.repeat(.35, 12)]
        preferred = np.c_[root_preference - src_p, np.zeros((length, 12))]
        cache, evaluations = {}, [0]

        def combined(values):
            if 'x' in cache and np.array_equal(values, cache['x']):
                return cache['residual'], cache['jacobian']
            correction = values.reshape(length, 15)
            residuals, blocks = [], []
            for row in range(length):
                angles = src_j[row].copy()
                angles[kin.columns] += correction[row, 3:]
                xyz, jac = kin.evaluate(src_p[row] + correction[row, :3], src_q[row], angles, True)
                factor = np.repeat(weights[row], 4)
                residuals.append(np.r_[((xyz-target[row].reshape(8, 3))*factor[:, None]).ravel(),
                    np.minimum(xyz[:, 2]-.0005, 0)/.00075, (correction[row]-preferred[row])/prior_scale])
                blocks.append(np.vstack([(jac*factor[:, None, None]).reshape(24, 15),
                    jac[:, 2]*(xyz[:, 2]<.0005)[:, None]/.00075, np.diag(1/prior_scale)]))
            residual = np.r_[np.concatenate(residuals), temporal @ values]
            jacobian = vstack([block_diag(blocks, format='csr'), temporal], format='csr')
            cache.update(x=values.copy(), residual=residual, jacobian=jacobian)
            evaluations[0] += 1
            if progress and evaluations[0] % 10 == 0:
                progress({'segment': name, 'evaluations': evaluations[0]})
            return residual, jacobian

        # Eliminate fixed samples instead of imposing nearly zero-width bounds;
        # the latter slows trust-region convergence along unconstrained IK modes.
        free = np.arange(3*15, length*15)

        def expand(values):
            full = np.zeros(length*15)
            full[free] = values
            return full

        fit = least_squares(lambda x: combined(expand(x))[0], np.zeros(len(free)),
            jac=lambda x: combined(expand(x))[1][:, free], bounds=(low.ravel()[free], high.ravel()[free]),
            max_nfev=cfg.max_evaluations, ftol=1e-6, xtol=1e-6, gtol=1e-5,
            x_scale='jac', tr_solver='lsmr', tr_options={'maxiter': 150})
        correction = expand(fit.x).reshape(length, 15)
        correction[:3] = 0
        new_p = (src_p + correction[:, :3]).astype(p.dtype)
        new_j = src_j.copy()
        new_j[:, kin.columns] += correction[:, 3:]
        for row in range(3, length):
            points = kin.evaluate(new_p[row], src_q[row], new_j[row])
            new_p[row, 2] += max(0., .0005 - points[:, 2].min())
        out['root_pos'][ids], out['dof_pos'][ids] = new_p, new_j
        after = np.array([kin.evaluate(*pose).reshape(2, 4, 3) for pose in zip(new_p, src_q, new_j)])
        check_joint_limits(model, new_j)
        anchor = src_points[0].mean(1)[:, :2]

        def drift(points):
            return np.linalg.norm(points.mean(2)[:, :, :2] - anchor[None], axis=2).max(0)

        before_drift, after_drift = drift(src_points), drift(after)
        target_error = np.linalg.norm(after[3:] - target[3:], axis=3).max()
        tail = times >= settle
        tail_points = after[tail].mean(2)[:, :, :2]
        tail_drift = np.linalg.norm(tail_points-tail_points[[-1]], axis=2).max(0)
        failure = []
        if not fit.success: failure.append('optimizer_did_not_converge')
        if after_drift[planted].max() > cfg.max_anchor_drift_m: failure.append('planted_foot_still_drifting')
        if target_error > cfg.max_target_error_m: failure.append('swing_or_contact_target_not_reached')
        if tail_drift.max() > cfg.max_anchor_drift_m: failure.append('standing_tail_still_drifting')
        if after[:, :, :, 2].min() < -.001: failure.append('remaining_penetration')
        if np.linalg.norm((new_p-src_p)[:, :2], axis=1).max() > cfg.max_root_xy_m: failure.append('root_xy_correction_too_large')
        old_step = np.abs(np.diff(src_j[:, kin.columns], axis=0)).max()
        new_step = np.abs(np.diff(new_j[:, kin.columns], axis=0)).max()
        if new_step > max(.08*30/fps, old_step*1.5): failure.append('new_leg_motion_spike')
        reasons.extend(f'{name}:{reason}' for reason in failure)
        reports.append({'segment': name, 'join_frame': int(ids[0]), 'standing_frame': int(ids[-1]),
            'support_feet': [FOOT_BODIES[i] for i in np.flatnonzero(planted)], 'join_foot_speed_m_s': speed.tolist(),
            'join_foot_turn_rate_rad_s': turn_rate.tolist(),
            'before_anchor_displacement_m': before_drift.tolist(), 'after_anchor_displacement_m': after_drift.tolist(),
            'standing_tail_displacement_m': tail_drift.tolist(), 'max_target_error_m': float(target_error),
            'minimum_sole_height_m': float(after[:, :, :, 2].min()),
            'max_root_xy_correction_m': float(np.linalg.norm((new_p-src_p)[:, :2], axis=1).max()),
            'max_root_z_correction_m': float(np.abs(new_p[:, 2]-src_p[:, 2]).max()),
            'max_leg_correction_rad': float(np.abs(new_j[:, kin.columns]-src_j[:, kin.columns]).max()),
            'max_leg_frame_step_before_rad': float(old_step), 'max_leg_frame_step_after_rad': float(new_step),
            'solver_success': bool(fit.success), 'solver_message': str(fit.message), 'evaluations': int(fit.nfev),
            'reasons': failure})
        traces.update({name+'_frames': ids, name+'_before_points': src_points, name+'_after_points': after,
                       name+'_targets': target, name+'_planted': planted, name+'_correction': correction})
    for key in ('root_pos', 'root_rot', 'dof_pos'):
        if not np.array_equal(out[key][a:b+1], motion[key][a:b+1]):
            raise AssertionError('Original action was changed')
    unchanged = np.setdiff1d(np.arange(29), kin.columns)
    assert np.array_equal(out['dof_pos'][:, unchanged], j[:, unchanged])
    assert np.array_equal(out['root_rot'], q)
    out['local_body_pos'] = None
    out.pop('transition_smoothing', None)
    if out.get('standing_transitions'):
        out['standing_transitions']['core_unchanged_by_drift_repair'] = True
    report = {'protocol': 'gmr_transition_drift_v1', 'accepted': not reasons, 'reasons': reasons,
              'config': asdict(cfg), 'frames': n, 'fps': fps, 'core_frame_range_zero_based': [a, b],
              'original_action_unchanged': True, 'root_orientation_upper_body_unchanged': True, 'segments': reports,
              'limitations': 'Kinematic bookend repair for flat, stationary support feet. Only padded bookends are edited. '
                            'Non-supporting feet may perform a short swing. No dynamics, balance, self-collision, '
                            'global motion-drift or real-robot validation.'}
    out['transition_drift_repair'] = report
    return out, report, traces
