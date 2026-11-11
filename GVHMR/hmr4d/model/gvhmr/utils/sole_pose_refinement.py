"""C: bounded local pose/height refinement of B using actual SMPL-X feet.

Inference only. No camera, shape, root rotation or upper-body pose optimization.
Contacts are image/network evidence, not labels inferred from optimized height.
Reliable airborne frames are frozen exactly. This is not a dynamics solver.
"""
from dataclasses import asdict, dataclass

import numpy as np
import torch
from pytorch3d.transforms import (axis_angle_to_matrix, matrix_to_axis_angle,
                                 matrix_to_rotation_6d)
from scipy.ndimage import distance_transform_edt

from hmr4d import PROJ_ROOT
from hmr4d.utils.body_model.smplx_lite import SmplxLite

PROTOCOL = 'static_flat_sole_pose_v1'
# SMPL-X vertices used by its official extra-joint selector, COCO23 foot order.
FOOT_LANDMARKS = (5770, 5780, 8846, 8463, 8474, 8635)


@dataclass(frozen=True)
class SolePoseConfig:
    ankle_limit_deg: float = 8.
    knee_limit_deg: float = 3.
    height_limit_m: float = .04
    clearance_m: float = .002
    sole_band_m: float = .015
    contact_sigma_m: float = .006
    penetration_sigma_m: float = .0015
    projection_sigma_px: float = 12.
    pose_prior_deg: float = 3.
    height_prior_m: float = .025
    smoothing_seconds: float = .08
    transition_seconds: float = .15
    max_projection_increase_px: float = 1.
    max_iterations: int = 160

    def validate(self):
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'Invalid {name}: {value}')
        if self.ankle_limit_deg > 15 or self.knee_limit_deg > 5 or self.height_limit_m > .06:
            raise ValueError('Refinement bounds exceed conservative local-pose scope')


class SoleGeometry(SmplxLite):
    """Exact partial LBS, retaining full rest skeleton and pose correctives.

    Select both complete foot skins for penetration checks, the anatomical sole
    bands split into heel/forefoot for diagnostics, and COCO regression vertices.
    No constant skeleton-to-ground offset is used by this stage.
    """
    def __init__(self, sole_band_m=.015):
        super().__init__()
        regressor = (torch.load(PROJ_ROOT/'hmr4d/utils/body_model/smpl_coco17_J_regressor.pt', weights_only=False)
                     @ torch.load(PROJ_ROOT/'hmr4d/utils/body_model/smplx2smpl_sparse.pt', weights_only=False).to_dense())
        feet = [self.lbs_weights[:, ids].sum(-1) > .7 for ids in ([7, 10], [8, 11])]
        selection = feet[0] | feet[1] | (regressor != 0).any(0)
        selection[list(FOOT_LANDMARKS)] = True
        indices = selection.nonzero().flatten()
        inverse = torch.full((len(selection),), -1, dtype=torch.long)
        inverse[indices] = torch.arange(len(indices))
        self.register_buffer('vertex_indices', indices, False)
        self.register_buffer('coco_regressor', regressor[:, indices], False)
        self.register_buffer('landmark_indices', inverse[list(FOOT_LANDMARKS)], False)
        for side, mask in enumerate(feet):
            sole = mask & (self.v_template[:, 1] <= self.v_template[mask, 1].min()+sole_band_m)
            split = self.v_template[sole, 2].median()
            self.register_buffer(f'foot_{side}', inverse[mask.nonzero().flatten()], False)
            for name, patch in [('heel', sole & (self.v_template[:, 2] <= split)),
                                ('forefoot', sole & (self.v_template[:, 2] > split))]:
                self.register_buffer(f'{name}_{side}', inverse[patch.nonzero().flatten()], False)
        # J_template / J_shapedirs / parents remain the original full skeleton.
        self.v_template = self.v_template[indices].clone()
        self.shapedirs = self.shapedirs[indices].clone()
        self.posedirs = self.posedirs[:, indices].clone()
        self.lbs_weights = self.lbs_weights[indices].clone()

    def sole_heights(self, vertices):
        return torch.stack([vertices[:, getattr(self, f'foot_{s}'), 1].amin(1) for s in range(2)], -1)

    def patch_heights(self, vertices):
        return torch.stack([vertices[:, getattr(self, f'{p}_{s}'), 1].amin(1)
                            for s in range(2) for p in ('heel', 'forefoot')], -1)

    def observations(self, vertices):
        return torch.cat([torch.einsum('jv,nvc->njc', self.coco_regressor, vertices),
                          vertices[:, self.landmark_indices]], 1)


def activation_masks(weights, airborne, fps, seconds):
    """Expand reliable support locally, taper both at support and flight edges.

    Unknown intervals receive no contact target; nearby pose corrections may
    taper into them. An airborne frame receives no root or pose correction.
    Durations are in seconds and converted using the actual inference clock.
    """
    weights, airborne = np.asarray(weights), np.asarray(airborne, bool)
    n = len(weights)
    radius = max(1, round(fps*seconds))
    envelope = []
    for side in range(2):
        support = weights[:, side] > 0
        if support.any():
            distance = distance_transform_edt(~support)
            u = np.clip(1-distance/(radius+1), 0, 1)
            envelope.append(u*u*(3-2*u))
        else:
            envelope.append(np.zeros(n))
    envelope = np.stack(envelope, -1)
    if airborne.any():
        u = np.clip(distance_transform_edt(~airborne)/(radius+1), 0, 1)
        envelope *= (u*u*(3-2*u))[:, None]
    envelope[airborne] = 0
    # Nonpenetration is valid even when support is unknown. Allow a bounded root
    # correction there without assigning a contact/zero-height target. The D2
    # prior shapes takeoff/landing transitions; flight itself stays exactly zero.
    return envelope, (~airborne).astype(float)


def bounded_rotvec(raw, limit):
    # Smooth radial map; true SO(3) angle is bounded, not each Cartesian axis.
    norm = torch.sqrt((raw*raw).sum(-1, keepdim=True)+1e-12)
    return raw * (torch.tanh(norm)/norm) * limit


def _project(points, rotation, translation, intrinsics):
    camera = points @ rotation.T+translation
    homogeneous = camera @ intrinsics.T
    return homogeneous[..., :2]/homogeneous[..., 2:].clamp_min(.1)


def refine_pose(world, keypoints, intrinsics, rotation, translation, weights,
                airborne, fps, config=None):
    """Detached proposal + explicit accept/reject; caller owns commit/rollback."""
    cfg = config or SolePoseConfig()
    cfg.validate()
    base = {k: v.detach().clone() for k, v in world.items()}
    n = len(base['transl'])
    kp = torch.as_tensor(keypoints, device=base['transl'].device, dtype=base['transl'].dtype)
    if kp.shape != (n, 23, 3) or n < 3 or not torch.isfinite(kp).all():
        raise ValueError('C requires finite COCO23 observations for all frames')
    if np.asarray(weights).shape != (n, 2) or np.asarray(airborne).shape != (n,) or not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid contact evidence or timebase')
    if not np.isfinite(weights).all() or (np.asarray(weights) < 0).any() or (np.asarray(weights) > 1).any():
        raise ValueError('Invalid contact weights')
    if np.asarray(weights)[np.asarray(airborne, bool)].any():
        raise ValueError('Conflicting support and airborne evidence')
    report = dict(protocol=PROTOCOL, config=asdict(cfg), frames=n, fps=float(fps),
                  accepted=False, camera_changed=False, shape_changed=False,
                  optimized_joints=['left_ankle', 'right_ankle', 'left_knee', 'right_knee'],
                  limitations='Fixed camera, single flat floor, near-constant depth; inferred contacts; kinematics only.')
    if (np.asarray(weights) > 0).any(1).sum() < max(4, round(.15*fps)):
        report['reason'] = 'too_few_reliable_support_frames'
        return base, report, {}
    device, dtype = base['transl'].device, base['transl'].dtype
    tensor = lambda x: torch.as_tensor(x, device=device, dtype=dtype)
    r, t, k = map(tensor, (rotation, translation, intrinsics))
    if r.shape != (3, 3) or t.shape != (3,) or k.shape != (3, 3):
        raise ValueError('Expected a single calibrated fixed camera')
    if not all(torch.isfinite(v).all() for v in [*base.values(), r, t, k]):
        raise ValueError('Nonfinite pose or camera parameters')
    if not torch.allclose(r.T @ r, torch.eye(3, device=device, dtype=dtype), atol=1e-5) or torch.det(r) < .99:
        raise ValueError('Invalid camera rotation')
    model = SoleGeometry(cfg.sole_band_m).to(device=device, dtype=dtype).eval()
    w = tensor(weights)
    envelopes, root_envelope = activation_masks(weights, airborne, fps, cfg.transition_seconds)
    envelope = tensor(envelopes)[:, [0, 1, 0, 1]]
    root_envelope = tensor(root_envelope)
    joint_ids = [7, 8, 4, 5]  # SMPL22 ids; body_pose omits the root.
    body_ids = [j-1 for j in joint_ids]
    limits = tensor(np.deg2rad([cfg.ankle_limit_deg]*2+[cfg.knee_limit_deg]*2))
    base_rot = axis_angle_to_matrix(base['body_pose'].reshape(n, 21, 3))
    global6d = matrix_to_rotation_6d(axis_angle_to_matrix(base['global_orient']))
    observed = kp[..., :2]
    conf = kp[..., 2].clamp(0, 1)
    conf = torch.where(conf >= .5, conf, 0)
    # Face joints do not constrain ankles; keep torso/limbs and true foot mesh landmarks.
    conf[:, :5] = 0
    if (conf[:, 5:17] > 0).float().mean() < .4:
        report['reason'] = 'insufficient_body_projection_evidence'
        return base, report, {}
    with torch.no_grad():
        before_v = model(**base)
        before_sole = model.sole_heights(before_v)
        before_obs = model.observations(before_v)
        if ((before_obs @ r.T+t)[..., 2] <= .1).any():
            report['reason'] = 'invalid_camera_depth'
            return base, report, {}
    # Parameters exist only for inference-time local optimization.
    with torch.enable_grad():
        raw_angle = torch.zeros((n, 4, 3), device=device, dtype=dtype, requires_grad=True)
        raw_height = torch.zeros(n, device=device, dtype=dtype, requires_grad=True)

        def forward():
            delta = bounded_rotvec(raw_angle, limits[None, :, None])*envelope[..., None]
            height = torch.tanh(raw_height)*cfg.height_limit_m*root_envelope
            rotations = base_rot.clone()
            rotations[:, body_ids] = base_rot[:, body_ids] @ axis_angle_to_matrix(delta)
            transl = base['transl']+torch.stack([height*0, height, height*0], -1)
            vertices = model(body_pose=matrix_to_rotation_6d(rotations).reshape(n, 126),
                             global_orient=global6d, betas=base['betas'], transl=transl,
                             rotation_type='r6d')
            return vertices, delta, height, rotations, transl

        def objective(vertices, delta, height):
            sole = model.sole_heights(vertices)
            observations = model.observations(vertices)
            uv = _project(observations, r, t, k)
            contact = (((sole-cfg.clearance_m)/cfg.contact_sigma_m).square()*w).sum()/w.sum().clamp_min(1)
            penetration = (torch.relu(-sole)/cfg.penetration_sigma_m).square().mean()
            projection = (((uv-observed)/cfg.projection_sigma_px).square()*conf[..., None]).sum()/conf.sum().clamp_min(1)
            pose_prior = (delta/np.deg2rad(cfg.pose_prior_deg)).square().mean()
            height_prior = (height/cfg.height_prior_m).square().mean()
            # Penalize changes to the reference, not the reference's fast motion.
            smooth_pose = (torch.diff(delta, n=2, dim=0)*(fps*cfg.smoothing_seconds)**2/np.deg2rad(cfg.pose_prior_deg)).square().mean()
            smooth_height = (torch.diff(height, n=2)*(fps*cfg.smoothing_seconds)**2/cfg.contact_sigma_m).square().mean()
            # Preserve horizontal support-foot trajectories; avoid artificial slide.
            displacement = observations[:, 17:]-before_obs[:, 17:]
            pair_w = torch.minimum(w[1:], w[:-1]).repeat_interleave(3, dim=1)
            velocity = torch.diff(displacement[..., [0, 2]], dim=0)*fps/.10
            slide = (velocity.square()*pair_w[..., None]).mean()
            return contact+penetration+projection+.25*pose_prior+.2*height_prior+smooth_pose+smooth_height+.25*slide

        optimizer = torch.optim.LBFGS([raw_angle, raw_height], lr=.8, max_iter=cfg.max_iterations,
                                     tolerance_grad=1e-6, tolerance_change=1e-8,
                                     history_size=10, line_search_fn='strong_wolfe')
        history = []
        def closure():
            optimizer.zero_grad()
            v, delta, height, _, _ = forward()
            loss = objective(v, delta, height)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite sole-pose objective')
            loss.backward()
            history.append(float(loss.detach()))
            return loss
        try:
            optimizer.step(closure)
            with torch.no_grad():
                after_v, delta, height, rotations, transl = forward()
        except FloatingPointError as exc:
            report['reason'] = str(exc)
            return base, report, {}
    with torch.no_grad():
        after_sole = model.sole_heights(after_v)
        after_obs = model.observations(after_v)
        proposed = {name: value.clone() for name, value in base.items()}
        # Leave all unselected joints and all frozen frames bit-identical.
        pose = base['body_pose'].reshape(n, 21, 3).clone()
        changed = matrix_to_axis_angle(rotations[:, body_ids])
        for i, bid in enumerate(body_ids):
            active = envelope[:, i] > 0
            pose[active, bid] = changed[active, i]
        proposed['body_pose'] = pose.reshape(n, 63)
        proposed['transl'] = transl.detach().clone()
        # Evaluate the *serialized aa proposal*, not only the optimizer's r6d mesh.
        after_v = model(**proposed)
        after_sole = model.sole_heights(after_v)
        after_obs = model.observations(after_v)
        def metrics(sole, obs):
            uv = _project(obs, r, t, k)
            body_conf, foot_conf = conf[:, 5:17], conf[:, 17:]
            pixel = torch.linalg.vector_norm(uv-observed, dim=-1)
            return dict(support_error_m=float(((sole-cfg.clearance_m).abs()*w).sum()/w.sum()),
                        minimum_sole_height_m=float(sole.min()),
                        penetration_over_1cm_frames=int((sole.amin(1) < -.01).sum()),
                        penetration_rms_m=float(torch.relu(-sole).square().mean().sqrt()),
                        body_reprojection_px=float((pixel[:, 5:17]*body_conf).sum()/body_conf.sum().clamp_min(1)),
                        foot_reprojection_px=float((pixel[:, 17:]*foot_conf).sum()/foot_conf.sum().clamp_min(1)))
        before, after = metrics(before_sole, before_obs), metrics(after_sole, after_obs)
        reasons = []
        finite = all(torch.isfinite(value).all() for value in proposed.values())
        if not finite: reasons.append('nonfinite_proposal')
        needs_correction = before['penetration_rms_m'] > .001 or before['support_error_m'] > .005
        if needs_correction and history[-1] >= history[0]*(1-1e-4): reasons.append('optimizer_made_no_progress')
        if after['support_error_m'] > before['support_error_m']+1e-5: reasons.append('support_worsened')
        if after['penetration_rms_m'] > before['penetration_rms_m']+1e-5: reasons.append('penetration_worsened')
        if after['body_reprojection_px'] > before['body_reprojection_px']+cfg.max_projection_increase_px: reasons.append('body_projection_worsened')
        if after['foot_reprojection_px'] > before['foot_reprojection_px']+cfg.max_projection_increase_px: reasons.append('foot_projection_worsened')
        if after['minimum_sole_height_m'] < min(-.005, before['minimum_sole_height_m']-1e-4): reasons.append('remaining_or_worse_penetration')
        maximum_step = float(torch.diff(height).abs().max())
        if maximum_step*fps > .25: reasons.append('abrupt_height_correction')
        flight = torch.as_tensor(airborne, device=device, dtype=torch.bool)
        for name in ('transl', 'body_pose'):
            if not torch.equal(base[name][flight], proposed[name][flight]): reasons.append('airborne_changed')
        report.update(before=before, after=after, accepted=not reasons,
                      reason=';'.join(reasons) if reasons else None,
                      closure_evaluations=len(history), initial_loss=history[0], final_loss=history[-1],
                      optimizer_stop='iteration_budget_or_tolerance; proposal checked independently',
                      maximum_height_correction_m=float(height.abs().max()),
                      maximum_height_step_m=maximum_step,
                      maximum_joint_correction_deg=torch.rad2deg(torch.linalg.vector_norm(delta, dim=-1)).amax(0).tolist(),
                      frozen_airborne_frames=int(flight.sum()), pose_changed=bool(delta.abs().max() > 1e-6))
        arrays = dict(contact_weights=w, airborne=flight, pose_envelope=envelope,
                      proposed_height_correction=height, proposed_joint_delta=delta,
                      before_sole_height=before_sole, after_sole_height=after_sole,
                      before_patch_height=model.patch_heights(before_v),
                      after_patch_height=model.patch_heights(after_v),
                      objective_history=tensor(history))
        trace = {name: value.detach().cpu() for name, value in arrays.items()}
    return proposed if report['accepted'] else base, report, trace


def refine_outputs_pose(outputs, image_keypoints, intrinsics, fps):
    """Apply C after accepted B, preserving the B and camera-space priors."""
    b_report = outputs['ground_refinement']
    if not b_report['accepted']:
        return b_report
    if image_keypoints is None:
        raise ValueError('C requires wholebody foot observations')
    world = outputs['pred_smpl_params_global']
    base = {k: v[0] for k, v in world.items()}
    trace_b = outputs['ground_refinement_trace']
    array = lambda x: x.detach().cpu().numpy()
    proposed, report, trace = refine_pose(
        base, image_keypoints[0], torch.median(intrinsics[0], dim=0).values,
        b_report['camera_rotation_cw'], b_report['camera_translation_cw'],
        array(trace_b['contact_weights']), array(trace_b['airborne']), fps)
    report['trajectory_refinement'] = b_report
    report['camera_rotation_cw'] = b_report['camera_rotation_cw']
    report['camera_translation_cw'] = b_report['camera_translation_cw']
    outputs['smpl_params_before_pose_refinement'] = {k: v.detach().clone() for k, v in world.items()}
    if report['accepted']:
        outputs['pred_smpl_params_global'] = {k: v[None] for k, v in proposed.items()}
        camera = outputs['pred_smpl_params_incam']
        outputs['incam_before_pose_refinement'] = {k: v.detach().clone() for k, v in camera.items()}
        # Consistent fixed-camera rendering of C; observations remain the prior above.
        r = world['transl'].new_tensor(report['camera_rotation_cw'])
        t = world['transl'].new_tensor(report['camera_translation_cw'])
        model = SmplxLite().to(device=r.device)
        root = model.get_skeleton(proposed['betas'])[:, 0]
        outputs['pred_smpl_params_incam'] = dict(
            body_pose=proposed['body_pose'][None], betas=proposed['betas'][None],
            global_orient=matrix_to_axis_angle(r @ axis_angle_to_matrix(proposed['global_orient']))[None],
            transl=((proposed['transl']+root) @ r.T+t-root)[None])
    outputs['ground_refinement'] = report
    outputs['ground_refinement_trace'] = {**{f'trajectory_{k}': v for k, v in trace_b.items()}, **trace}
    return report
