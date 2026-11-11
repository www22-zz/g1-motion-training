"""Inference-only, confidence-gated trajectory refinement for static flat scenes.

World Y is up. The body pose, shape, root rotation, intrinsics and one calibrated
camera transform are FIXED. Only a world translation correction per frame is
optimized. This is a kinematic refinement, not a dynamics or robot feasibility
certificate. Image contact evidence is never derived from the drifting world Y.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

PROTOCOL = 'static_flat_trajectory_v1'
COCO_IDS = np.array([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
SMPL_IDS = np.array([16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])


@dataclass(frozen=True)
class GroundRefinementConfig:
    detection_threshold: float = .5
    contact_threshold: float = .65
    minimum_contact_seconds: float = .08
    image_floor_band_fraction: float = .035
    joint_clearance_m: float = .02
    projection_sigma_px: float = 12.
    contact_sigma_m: float = .015
    contact_velocity_sigma_m_s: float = .12
    correction_prior_m: float = .5
    smoothing_time_seconds: float = .08
    max_correction_m: float = 1.5
    max_projection_increase_px: float = 3.
    max_evaluations: int = 100

    def validate(self):
        for k, v in asdict(self).items():
            if not np.isfinite(v) or v <= 0:
                raise ValueError(f'Invalid {k}: {v}')
        if self.detection_threshold >= 1 or self.contact_threshold >= 1:
            raise ValueError('Confidence thresholds must be below one')


def project(points, rotation, translation, intrinsics):
    camera = points @ rotation.T + translation
    homogeneous = camera @ intrinsics.T
    return homogeneous[..., :2] / np.maximum(homogeneous[..., 2:], .1)


def _remove_short_runs(mask, count):
    result = mask.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for start, end in zip(edges[::2], edges[1::2]):
        if end-start < count:
            result[start:end] = False
    return result


def infer_contacts(keypoints, stationary, body_scale, fps, config=None):
    """Shared image floor band is conservative for near-stationary depth videos.

    Dense COCO23 observations, when supplied, are ordered body17, left big toe,
    small toe, heel, right big toe, small toe, heel. Left/right support and
    airborne evidence remain separate; missing evidence means UNKNOWN.
    """
    cfg = config or GroundRefinementConfig()
    cfg.validate()
    keypoints, stationary = np.asarray(keypoints), np.asarray(stationary)
    n = len(keypoints)
    if keypoints.shape not in ((n, 17, 3), (n, 23, 3)) or stationary.shape != (n, 6):
        raise ValueError('Expected COCO17/23 image points and six stationary probabilities')
    if not np.isfinite(keypoints).all() or not np.isfinite(stationary).all():
        raise ValueError('Nonfinite contact observations')
    if np.any((stationary < 0) | (stationary > 1)):
        raise ValueError('Stationary probabilities must be in [0, 1]')
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(body_scale) or body_scale <= 0:
        raise ValueError('Invalid timebase or image body scale')
    # Use the lower visible foot landmark per side; do not require the entire
    # foot to be flat. Heel/toe articulation is not modified by this solver.
    groups = ([17, 18, 19], [20, 21, 22]) if keypoints.shape[1] == 23 else ([15], [16])
    foot_y, confidence = [], []
    for ids in groups:
        values = keypoints[:, ids]
        valid = values[..., 2] >= cfg.detection_threshold
        y = np.where(valid, values[..., 1], -np.inf).max(axis=1)
        confidence.append(np.where(valid, values[..., 2], 0).max(axis=1))
        foot_y.append(y)
    foot_y, confidence = np.array(foot_y).T, np.array(confidence).T
    valid = np.isfinite(foot_y)
    # This observed floor band is a contact veto, not the optimized 3D plane.
    # It deliberately does NOT follow every frame's lowest 3D point.
    network = np.maximum(stationary[:, [0, 2]], stationary[:, [1, 3]])
    candidates = valid & (network >= cfg.contact_threshold)
    if candidates.sum() < max(3, round(fps*.1)):
        return dict(weights=np.zeros((n, 2)), airborne=np.zeros(n, bool),
                    known=np.zeros(n, bool), floor_image_y=None, reason='insufficient_contact_evidence')
    floor = float(np.quantile(foot_y[candidates], .85))
    band = cfg.image_floor_band_fraction*body_scale
    distance = np.where(valid, np.abs(foot_y-floor), np.inf)
    near = distance <= band
    support = candidates & near
    for side in range(2):
        support[:, side] = _remove_short_runs(support[:, side], max(2, round(fps*cfg.minimum_contact_seconds)))
    weights = np.where(support, network*confidence*np.exp(-.5*(distance/band)**2), 0)
    airborne = (valid.all(1) & ((floor-foot_y) > band).all(1)
                & (network < .25).all(1))
    airborne = _remove_short_runs(airborne, max(2, round(fps*.06)))
    return dict(weights=weights, airborne=airborne, known=support.any(1) | airborne,
                floor_image_y=floor, reason=None)


def refine_trajectory(joints, keypoints, stationary, rotation_cw, translation_cw,
                      intrinsics, fps, body_scale, contact_keypoints=None, config=None):
    """Return correction, report and diagnostic arrays. Never mutates inputs."""
    cfg = config or GroundRefinementConfig()
    cfg.validate()
    joints = np.asarray(joints, dtype=np.float64)
    keypoints = np.asarray(keypoints, dtype=np.float64)
    n = len(joints)
    rotation_cw, translation_cw, intrinsics = map(np.asarray, (rotation_cw, translation_cw, intrinsics))
    if n < 3 or joints.shape != (n, 22, 3) or keypoints.shape != (n, 17, 3):
        raise ValueError('Expected at least three frames of SMPL22 and COCO17')
    if rotation_cw.shape != (3, 3) or translation_cw.shape != (3,) or intrinsics.shape != (3, 3):
        raise ValueError('Expected one fixed camera transform and calibration')
    if not all(np.isfinite(x).all() for x in (joints, keypoints, rotation_cw, translation_cw, intrinsics)):
        raise ValueError('Nonfinite trajectory/camera input')
    if not np.allclose(rotation_cw.T@rotation_cw, np.eye(3), atol=1e-5) or np.linalg.det(rotation_cw) < .99:
        raise ValueError('Invalid camera rotation')
    contacts = infer_contacts(keypoints if contact_keypoints is None else contact_keypoints,
                              stationary, body_scale, fps, cfg)
    weights = contacts['weights']
    report = dict(protocol=PROTOCOL, config=asdict(cfg), frames=n, fps=float(fps),
                  accepted=False, pose_changed=False, camera_changed=False,
                  contact_landmarks='COCO23' if contact_keypoints is not None else 'COCO17',
                  contact_frame_fraction=float((weights > 0).any(1).mean()),
                  known_frame_fraction=float(contacts['known'].mean()),
                  airborne_frames=int(contacts['airborne'].sum()),
                  floor_image_y=contacts['floor_image_y'],
                  limitations='Static camera, flat ground, near-stationary depth; skeleton foot points are not sole mesh vertices.')
    trace = dict(contact_weights=weights, airborne=contacts['airborne'], known=contacts['known'])
    zero = np.zeros((n, 3))
    if (weights > 0).any(1).sum() < max(4, round(.15*fps)):
        report['reason'] = contacts['reason'] or 'too_few_reliable_support_frames'
        return zero, report, trace

    observed = keypoints[:, COCO_IDS, :2]
    obs_conf = np.clip(keypoints[:, COCO_IDS, 2], 0, 1)
    obs_conf[obs_conf < cfg.detection_threshold] = 0
    if (obs_conf > 0).mean() < .4:
        report['reason'] = 'insufficient_body_projection_evidence'
        return zero, report, trace
    body = joints[:, SMPL_IDS]
    if ((body @ rotation_cw.T+translation_cw)[..., 2] <= .1).any():
        report['reason'] = 'invalid_camera_depth'
        return zero, report, trace
    feet = joints[:, [10, 11]]
    w = np.sqrt(weights)
    pair_w = np.sqrt(np.minimum(weights[:-1], weights[1:]))
    smooth = cfg.smoothing_time_seconds**2*fps**2/cfg.contact_sigma_m
    # All residual blocks are time-normalized, including irregular contact masks.
    def residual(flat):
        correction = flat.reshape(n, 3)
        uv = project(body+correction[:, None], rotation_cw, translation_cw, intrinsics)
        moved_feet = feet+correction[:, None]
        image = (uv-observed)*obs_conf[..., None]/cfg.projection_sigma_px
        height = (moved_feet[..., 1]-cfg.joint_clearance_m)*w/cfg.contact_sigma_m
        velocity = np.diff(moved_feet, axis=0)*fps*pair_w[..., None]/cfg.contact_velocity_sigma_m_s
        curvature = np.diff(correction, n=2, axis=0)*smooth
        return np.concatenate([image.ravel(), height.ravel(), velocity.ravel(),
                               (correction/cfg.correction_prior_m).ravel(), curvature.ravel()]) / np.sqrt(fps)

    # Each residual depends on at most three neighbouring frame translations.
    sizes = [n*24, n*2, (n-1)*6, n*3, (n-2)*3]
    jac = lil_matrix((sum(sizes), n*3), dtype=int)
    offset = 0
    for size, rows_per_frame, span in zip(sizes, [24, 2, 6, 3, 3], [1, 1, 2, 1, 3]):
        for i in range(size//rows_per_frame):
            jac[offset+i*rows_per_frame:offset+(i+1)*rows_per_frame, i*3:(i+span)*3] = 1
        offset += size
    solution = least_squares(residual, zero.ravel(), jac_sparsity=jac.tocsr(),
                             loss='soft_l1', f_scale=1/np.sqrt(fps),
                             max_nfev=cfg.max_evaluations, ftol=1e-5, xtol=1e-6, gtol=1e-5,
                             tr_options={'regularize': True})
    correction = solution.x.reshape(n, 3)
    # Do not extrapolate unconstrained sequence ends into a new trajectory.
    anchors = np.flatnonzero((weights > 0).any(1))
    correction[:anchors[0]] = correction[anchors[0]]
    correction[anchors[-1]+1:] = correction[anchors[-1]]
    before_uv = project(body, rotation_cw, translation_cw, intrinsics)
    after_uv = project(body+correction[:, None], rotation_cw, translation_cw, intrinsics)
    confidence_sum = max(float(obs_conf.sum()), 1e-9)
    image_error = lambda uv: float((np.linalg.norm(uv-observed, axis=-1)*obs_conf).sum()/confidence_sum)
    contact_error = lambda points: float((np.abs(points[..., 1]-cfg.joint_clearance_m)*weights).sum()/weights.sum())
    before_contact, after_contact = contact_error(feet), contact_error(feet+correction[:, None])
    before_image, after_image = image_error(before_uv), image_error(after_uv)
    report.update(solver_success=bool(solution.success), solver_message=str(solution.message),
                  evaluations=int(solution.nfev), before_contact_error_m=before_contact,
                  after_contact_error_m=after_contact, before_reprojection_px=before_image,
                  after_reprojection_px=after_image,
                  maximum_correction_m=float(np.linalg.norm(correction, axis=1).max()),
                  maximum_correction_step_m=float(np.linalg.norm(np.diff(correction, axis=0), axis=1).max()))
    reasons = []
    if not solution.success or not np.isfinite(correction).all(): reasons.append('solver_did_not_converge')
    if after_contact > max(.025, before_contact*.8): reasons.append('support_not_improved')
    if after_image > before_image+cfg.max_projection_increase_px: reasons.append('video_alignment_worsened')
    if report['maximum_correction_m'] > cfg.max_correction_m: reasons.append('excessive_correction')
    if report['maximum_correction_step_m'] > .06*30/fps: reasons.append('abrupt_correction')
    flight = contacts['airborne']
    if flight.any():
        report['airborne_minimum_foot_height_m'] = float((feet+correction[:, None])[flight, :, 1].min())
        if report['airborne_minimum_foot_height_m'] < -.01: reasons.append('airborne_ground_penetration')
    report.update(accepted=not reasons, reason=';'.join(reasons) if reasons else None)
    trace.update(proposed_correction=correction, before_foot_height=feet[..., 1],
                 after_foot_height=(feet+correction[:, None])[..., 1])
    return correction if report['accepted'] else zero, report, trace


def refine_outputs(outputs, endecoder, image_keypoints, intrinsics, body_scale, fps,
                   contact_keypoints=None):
    """Torch adapter; outputs already have the legacy IK pose used by baseline A.

    The new trajectory replaces the old translation; no legacy correction or IK
    is run AFTER this stage. Camera-space predictions remain the observed prior.
    """
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    world, camera = outputs['pred_smpl_params_global'], outputs['pred_smpl_params_incam']
    if world['transl'].shape[0] != 1:
        raise ValueError('Ground refinement currently supports one video at a time')
    arr = lambda x: x.detach().cpu().double().numpy()
    world_j = arr(endecoder.fk_v2(**world))[0]
    camera_j = arr(endecoder.fk_v2(**camera))[0]
    rw = arr(axis_angle_to_matrix(world['global_orient']))[0]
    rc = arr(axis_angle_to_matrix(camera['global_orient']))[0]
    # One transform for the sequence, calibrated on its first half-second.
    k = min(len(rw), max(3, round(fps*.5)))
    rotation = Rotation.from_matrix(rc[:k] @ rw[:k].transpose(0, 2, 1)).mean().as_matrix()
    translation = np.median(camera_j[:k, 0]-world_j[:k, 0]@rotation.T, axis=0)
    correction, report, trace = refine_trajectory(
        world_j, arr(image_keypoints)[0], arr(outputs['static_conf_logits'].sigmoid())[0],
        rotation, translation, np.median(arr(intrinsics)[0], axis=0), fps,
        float(np.median(arr(body_scale))),
        arr(contact_keypoints)[0] if contact_keypoints is not None else None)
    report.update(camera_rotation_cw=rotation.tolist(), camera_translation_cw=translation.tolist())
    delta = torch.as_tensor(correction, device=world['transl'].device, dtype=world['transl'].dtype)[None]
    outputs['trajectory_before_refinement'] = world['transl'].clone()
    world['transl'] = world['transl']+delta
    outputs['ground_refinement'] = report
    outputs['ground_refinement_trace'] = {k: torch.as_tensor(v) for k, v in trace.items()}
    return report
