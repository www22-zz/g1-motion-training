"""Evidence-guided, temporally coupled G1 sole-height repair.

Image foot evidence is independent of drifting robot world heights. Unknown and
airborne frames get no contact target; airborne joint poses remain unchanged.
The estimated slow ground-height bias is interpolated through flight rather than
setting the foot height of every frame to zero.
"""
import copy
from dataclasses import asdict, dataclass

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.sparse import block_diag, diags, eye, kron, vstack
from scipy.sparse.linalg import spsolve

from .standing_transitions import FOOT_BODIES, check_joint_limits, joint_names


@dataclass(frozen=True)
class GroundingConfig:
    clearance_m: float = .001
    floor_band_fraction: float = .035
    confidence_threshold: float = .5
    stationary_threshold: float = .65
    max_root_correction_m: float = .6
    max_leg_correction_rad: float = .4
    max_foot_xy_change_m: float = .03
    max_airborne_lift_m: float = .03
    smoothing_seconds: float = .08
    max_evaluations: int = 80

    def validate(self):
        for key, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {key}")
        if not 0 < self.confidence_threshold < 1 or not 0 < self.stationary_threshold < 1:
            raise ValueError("Evidence thresholds must be between zero and one")
        if int(self.max_evaluations) != self.max_evaluations:
            raise ValueError("max_evaluations must be an integer")


def image_contacts(keypoints, stationary, fps, config=None):
    """Flat-floor/fixed-camera COCO17 evidence; moving support need not be stationary."""
    cfg = config or GroundingConfig()
    cfg.validate()
    keypoints, stationary = np.asarray(keypoints), np.asarray(stationary)
    n = len(keypoints)
    if keypoints.shape != (n, 17, 3) or stationary.shape != (n, 6) or n < 3:
        raise ValueError("Expected aligned COCO17 [T,17,3] and stationary [T,6] observations")
    if (not np.isfinite(keypoints).all() or not np.isfinite(stationary).all()
            or np.any((stationary < 0) | (stationary > 1)) or not np.isfinite(fps) or fps <= 0):
        raise ValueError("Invalid image contact observations")
    y, confidence = keypoints[:, [15, 16], 1], keypoints[:, [15, 16], 2]
    network = np.maximum(stationary[:, [0, 2]], stationary[:, [1, 3]])
    valid = confidence >= cfg.confidence_threshold
    anchors = valid & (network >= cfg.stationary_threshold)
    if anchors.sum() < max(4, round(fps * .1)):
        raise ValueError("Insufficient independent floor evidence; supply reviewed contact weights")
    floor = float(np.quantile(y[anchors], .85))
    scale = float(np.median(keypoints[:, [15, 16], 1].max(1) - keypoints[:, 0, 1]))
    if scale <= 20:
        raise ValueError("Cannot estimate body image scale")
    band = cfg.floor_band_fraction * scale
    distance = np.abs(y - floor)
    near = valid & (distance <= band)
    # Static probabilities modulate confidence, not a requirement for sliding support.
    weights = np.where(near, confidence * (.35 + .65 * network)
                       * np.exp(-.5 * (distance / band)**2), 0.)
    airborne = valid.all(1) & ((floor - y) > band).all(1) & (network < .25).all(1)
    weights[airborne] = 0
    flat = np.minimum(stationary[:, [0, 2]], stationary[:, [1, 3]])
    flat = np.where((flat >= cfg.stationary_threshold) & near, flat * weights, 0.)
    return {"support_weights": weights, "flat_weights": flat, "airborne": airborne,
            "floor_image_y": floor, "floor_band_px": band, "body_scale_px": scale}


def align_evidence(motion, evidence, evidence_fps):
    """Map source-video evidence to a GMR clock, including standing bookends."""
    n, fps = len(motion["root_pos"]), float(motion["fps"])
    metadata = motion.get("standing_transitions")
    a, b = metadata["original_frame_range_zero_based"] if metadata else (0, n - 1)
    if not (0 <= a <= b < n):
        raise ValueError("Invalid original-frame interval")
    count = len(evidence["support_weights"])
    if abs((b - a + 1) / fps - count / evidence_fps) > max(1 / fps, 1 / evidence_fps) + 1e-6:
        raise ValueError("Video evidence duration does not match the motion's original interval")
    original_times = np.arange(count) / evidence_fps
    times = np.minimum(np.arange(b-a+1) / fps, original_times[-1])
    result = {}
    for key in ("support_weights", "flat_weights"):
        data = np.asarray(evidence[key])
        core = np.column_stack([np.interp(times, original_times, data[:, j]) for j in range(2)])
        result[key] = np.zeros((n, 2))
        result[key][a:b+1] = core
        # Bookend support is ramped from the source endpoint into double standing.
        if a:
            u = np.linspace(0, 1, a + 1)[:-1, None]
            result[key][:a] = 1 - u**2 * (3 - 2*u) * (1 - core[0])
        if b < n - 1:
            u = np.linspace(0, 1, n - b)[1:, None]
            result[key][b+1:] = core[-1] + u**2 * (3 - 2*u) * (1 - core[-1])
    # Nearest original frame, not interpolation of a binary flight label.
    indices = np.minimum(np.rint(times * evidence_fps).astype(int), count - 1)
    result["airborne"] = np.zeros(n, dtype=bool)
    result["airborne"][a:b+1] = np.asarray(evidence["airborne"])[indices]
    for key in ("floor_image_y", "floor_band_px", "body_scale_px"):
        if key in evidence:
            result[key] = evidence[key]
    return result


class SoleKinematics:
    def __init__(self, model):
        names = joint_names(model)
        self.model, self.data = model, mj.MjData(model)
        leg_names = [f"{side}_{part}_joint" for side in ("left", "right")
                     for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        if any(name not in names for name in leg_names) or len(names) != 29:
            raise ValueError("This repair requires the 29-joint G1 layout")
        self.columns = np.array([names.index(name) for name in leg_names])
        ids = [model.joint(name).id for name in leg_names]
        self.dofs = np.r_[2, model.jnt_dofadr[ids]]
        self.joint_ids = np.asarray(ids)
        self.groups = []
        for name in FOOT_BODIES:
            body = model.body(name).id
            group = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body
                     and (model.geom_contype[g] or model.geom_conaffinity[g])]
            if len(group) != 4 or any(int(model.geom_type[g]) != int(mj.mjtGeom.mjGEOM_SPHERE) for g in group):
                raise ValueError("Expected GMR G1's four collision spheres per sole")
            self.groups.append(group)
        self.geoms = np.asarray(self.groups).ravel()
        self.radii = model.geom_size[self.geoms, 0]

    def evaluate(self, position, quaternion, angles, jacobian=False):
        self.data.qpos[:] = np.r_[position, quaternion[[3, 0, 1, 2]], angles]
        mj.mj_forward(self.model, self.data)
        xyz = self.data.geom_xpos[self.geoms].copy()
        xyz[:, 2] -= self.radii
        if not jacobian:
            return xyz
        jac = []
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for g in self.geoms:
            mj.mj_jacGeom(self.model, self.data, jp, jr, int(g))
            jac.append(jp[:, self.dofs].copy())
        return xyz, np.asarray(jac)


def ground_motion(motion, model, evidence, config=None, progress=None):
    cfg = config or GroundingConfig()
    cfg.validate()
    if motion.get("foot_grounding") is not None:
        raise ValueError("Already grounded; choose the original candidate to create another variant")
    fps = float(motion["fps"])
    p, q, j = [np.asarray(motion[k]) for k in ("root_pos", "root_rot", "dof_pos")]
    n = len(p)
    if (n < 3 or not np.isfinite(fps) or fps <= 0 or p.shape != (n, 3)
            or q.shape != (n, 4) or j.shape != (n, 29)
            or any(a.dtype.kind != 'f' or not np.isfinite(a).all() for a in (p, q, j))
            or not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-3, rtol=0)
            or motion.get("quaternion_order", "xyzw") != "xyzw"):
        raise ValueError("Expected finite G1 motion, Z-up, unit xyzw root quaternions")
    if "joint_names" in motion and list(motion["joint_names"]) != joint_names(model):
        raise ValueError("Motion joint order differs from the model")
    check_joint_limits(model, j)
    for key, value in motion.items():
        if key not in ("root_pos", "root_rot", "dof_pos", "local_body_pos", "joint_names", "link_body_list"):
            if isinstance(value, np.ndarray) and value.ndim and len(value) == n:
                raise ValueError(f"Frame-aligned field {key} must be recomputed")
    weights, flat = [np.asarray(evidence[k], dtype=float) for k in ("support_weights", "flat_weights")]
    flight = np.asarray(evidence["airborne"], dtype=bool)
    if (weights.shape != (n, 2) or flat.shape != (n, 2) or flight.shape != (n,)
            or not np.isfinite(weights).all() or not np.isfinite(flat).all()
            or np.any((weights < 0) | (weights > 1)) or np.any((flat < 0) | (flat > weights + 1e-8))):
        raise ValueError("Invalid aligned support/flat/airborne evidence")
    weights, flat = weights.copy(), flat.copy()
    weights[flight], flat[flight] = 0, 0
    support = weights > .05
    if support.any(1).sum() < max(3, round(fps * .1)):
        raise ValueError("Too few reliable support frames")
    kin = SoleKinematics(model)
    before = np.array([kin.evaluate(*pose) for pose in zip(p, q, j)])
    minimum = before[:, :, 2].reshape(n, 2, 4).min(2)
    # Estimate a ground-height bias ONLY from independently inferred support.
    desired = cfg.clearance_m - np.where(support, minimum, np.inf).min(1)
    observed = support.any(1)
    desired[~observed] = 0
    d1 = diags([-np.ones(n-1), np.ones(n-1)], [0, 1], shape=(n-1, n), format='csr')
    d2 = diags([np.ones(n-2), -2*np.ones(n-2), np.ones(n-2)], [0, 1, 2], shape=(n-2, n), format='csr')
    trust = weights.max(1)
    regularizer = (cfg.smoothing_seconds * fps)**4
    bias = spsolve(diags(trust + 1e-6) + regularizer * (d2.T @ d2), trust * desired)
    base_p = p.astype(float).copy()
    base_p[:, 2] += bias
    # Smooth evidence edges but never add a contact target to known flight.
    smooth_w = gaussian_filter1d(weights, max(.5, fps * .035), axis=0)
    smooth_f = gaussian_filter1d(flat, max(.5, fps * .035), axis=0)
    # Smoothing may attenuate a contact edge, but must never invent support for
    # an unobserved foot (including a lifted foot beside a stance foot).
    smooth_w[weights == 0], smooth_f[flat == 0] = 0, 0
    smooth_w[flight], smooth_f[flight] = 0, 0
    row_min = np.sqrt(smooth_w) / .001
    row_flat = np.repeat(np.sqrt(smooth_f), 4, axis=1) / .004
    # Regularize correction derivatives in seconds; preserve the source's own motion.
    rate = np.r_[.4, np.repeat(3., 12)]
    acceleration = np.r_[4., np.repeat(30., 12)]
    temporal = vstack([kron(d1, diags(fps / rate)), kron(d2, diags(fps**2 / acceleration))], format='csr')
    prior = np.r_[.03, np.repeat(.3, 12)]
    limits = model.jnt_range[kin.joint_ids]
    lower = np.c_[np.full(n, -.06), np.maximum(limits[:, 0] - j[:, kin.columns], -cfg.max_leg_correction_rad)]
    upper = np.c_[np.full(n, .06), np.minimum(limits[:, 1] - j[:, kin.columns], cfg.max_leg_correction_rad)]
    lower[flight], upper[flight] = -1e-11, 1e-11
    cache = {}
    calls = 0

    def combined(values):
        nonlocal calls
        if 'x' in cache and np.array_equal(values, cache['x']):
            return cache['r'], cache['jac']
        correction = values.reshape(n, 13)
        residuals, blocks = [], []
        for i in range(n):
            pos, angles = base_p[i].copy(), j[i].copy()
            pos[2] += correction[i, 0]
            angles[kin.columns] += correction[i, 1:]
            xyz, jac = kin.evaluate(pos, q[i], angles, True)
            height = xyz[:, 2]
            lowest = np.array([np.argmin(height[:4]), 4 + np.argmin(height[4:])])
            penetration = np.minimum(height - .0005, 0.)
            residuals.append(np.r_[(height[lowest] - cfg.clearance_m) * row_min[i],
                                  (height - cfg.clearance_m) * row_flat[i], penetration / .001,
                                  ((xyz[:, :2] - before[i, :, :2]) / .01).ravel(), correction[i] / prior])
            blocks.append(np.vstack([jac[lowest, 2] * row_min[i, :, None],
                                     jac[:, 2] * row_flat[i, :, None],
                                     jac[:, 2] * (height < .0005)[:, None] / .001,
                                     jac[:, :2].reshape(16, 13) / .01, np.diag(1 / prior)]))
        residual = np.r_[np.concatenate(residuals), temporal @ values]
        jacobian = vstack([block_diag(blocks, format='csr'), temporal], format='csr')
        cache.update(x=values.copy(), r=residual, jac=jacobian)
        calls += 1
        if progress and calls % 10 == 0:
            progress({"stage": "ik", "evaluations": calls})
        return residual, jacobian

    # IK may finish a few ulps outside a limit (within check_joint_limits'
    # tolerance). Start inside the correction bounds rather than rejecting a
    # valid input before the constrained solver gets a chance to correct it.
    initial = np.clip(np.zeros((n, 13)), lower, upper)
    fit = least_squares(lambda x: combined(x)[0], initial.ravel(),
                        jac=lambda x: combined(x)[1], bounds=(lower.ravel(), upper.ravel()),
                        max_nfev=cfg.max_evaluations, ftol=1e-5, xtol=1e-5, gtol=1e-5,
                        x_scale='jac', tr_solver='lsmr', tr_options={'maxiter': 100})
    correction = fit.x.reshape(n, 13)
    correction[flight] = 0
    out = copy.deepcopy(motion)
    out['root_pos'] = base_p.copy()
    out['root_pos'][:, 2] += correction[:, 0]
    out['dof_pos'] = j.copy()
    out['dof_pos'][:, kin.columns] += correction[:, 1:]
    airborne_lifts = np.zeros(n)
    for i in range(n):
        xyz = kin.evaluate(out['root_pos'][i], q[i], out['dof_pos'][i])
        # Only raise a clipped flight, never pull it onto the floor. A bounded
        # 5 mm minimum is a nonpenetration guard, not an inferred jump height.
        lift = max(0., (.005 if flight[i] else .0005) - xyz[:, 2].min())
        out['root_pos'][i, 2] += lift
        if flight[i]:
            airborne_lifts[i] = lift
    out['root_pos'] = out['root_pos'].astype(p.dtype)
    after = np.array([kin.evaluate(*pose) for pose in zip(out['root_pos'], q, out['dof_pos'])])
    out['local_body_pos'] = None
    out.pop('transition_smoothing', None)
    if out.get('standing_transitions'):
        out['standing_transitions']['original_motion_unchanged'] = False
        out['standing_transitions']['foot_grounding_applied'] = True
    unchanged = np.setdiff1d(np.arange(29), kin.columns)
    check_joint_limits(model, out['dof_pos'])
    assert np.array_equal(out['dof_pos'][:, unchanged], j[:, unchanged])
    assert np.array_equal(out['root_pos'][:, :2], p[:, :2])
    assert np.array_equal(out['root_rot'], q)
    assert np.array_equal(out['dof_pos'][flight], j[flight])

    def metrics(xyz):
        h = xyz[:, :, 2].reshape(n, 2, 4)
        error = np.abs(h.min(2)[support] - cfg.clearance_m)
        return {"support_height_mae_m": float(error.mean()), "support_height_p95_m": float(np.quantile(error, .95)),
                "support_height_max_m": float(error.max()), "support_feet_floating_over_1cm": int((h.min(2)[support] > .01).sum()),
                "minimum_sole_height_m": float(h.min()), "both_feet_above_3cm_frames": int((h.min(2).min(1) > .03).sum())}

    old_metrics, new_metrics = metrics(before), metrics(after)
    delta_z = out['root_pos'][:, 2] - p[:, 2]
    xy_change = np.linalg.norm(after[:, :, :2] - before[:, :, :2], axis=2).max()
    reasons = []
    if not fit.success: reasons.append('optimizer_did_not_converge')
    if airborne_lifts.max() > cfg.max_airborne_lift_m: reasons.append('airborne_height_ambiguous')
    if np.max(np.abs(delta_z)) > cfg.max_root_correction_m: reasons.append('root_correction_too_large')
    if xy_change > cfg.max_foot_xy_change_m: reasons.append('foot_horizontal_path_changed_too_much')
    if new_metrics['support_height_p95_m'] > .006 or new_metrics['support_height_max_m'] > .015:
        reasons.append('support_still_floating')
    if new_metrics['minimum_sole_height_m'] < -.001: reasons.append('remaining_penetration')
    if new_metrics['support_height_mae_m'] > max(.003, old_metrics['support_height_mae_m']): reasons.append('support_not_improved')
    if np.max(np.abs(np.diff(delta_z))) > .06 * 30 / fps: reasons.append('abrupt_height_correction')
    report = {"protocol": "gmr_evidence_grounding_v1", "accepted": not reasons, "reasons": reasons,
              "config": asdict(cfg), "frames": n, "fps": fps, "before": old_metrics, "after": new_metrics,
              "support_frames": int(support.any(1).sum()), "airborne_frames": int(flight.sum()),
              "unknown_frames": int((~support.any(1) & ~flight).sum()),
              "solver_success": bool(fit.success), "solver_message": str(fit.message), "evaluations": int(fit.nfev),
              "max_root_z_correction_m": float(np.max(np.abs(delta_z))),
              "max_correction_step_m": float(np.max(np.abs(np.diff(delta_z)))),
              "max_leg_correction_rad": float(np.max(np.abs(correction[:, 1:]))),
              "max_foot_xy_change_m": float(xy_change),
              "max_airborne_guard_lift_m": float(airborne_lifts.max()),
              "max_leg_frame_step_before_rad": float(np.max(np.abs(np.diff(j[:, kin.columns], axis=0)))),
              "max_leg_frame_step_after_rad": float(np.max(np.abs(np.diff(out['dof_pos'][:, kin.columns], axis=0)))),
              "airborne_joint_pose_unchanged": True, "root_xy_orientation_upper_body_unchanged": True,
              "limitations": "Flat ground, fixed camera, limited perspective depth variation. Estimated contact is not force truth. "
                              "Flight keeps its joint pose, receives interpolated height-bias correction, "
                              "and may be raised by a bounded nonpenetration guard. "
                              "No horizontal stance lock, dynamics, self-collision or policy validation."}
    out['foot_grounding'] = report
    trace = {"before_sole_points": before, "after_sole_points": after, "support_weights": weights,
             "flat_weights": flat, "airborne": flight, "root_bias_m": bias, "correction": correction,
             "airborne_guard_lift_m": airborne_lifts}
    return out, report, trace
