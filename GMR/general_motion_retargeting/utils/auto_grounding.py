"""Default offline sole repair for video-to-G1 conversion.

Image evidence, rather than the floating robot's height, decides support. Auto
mode only handles a fixed camera and a consistent flat-floor image band. Other
scenes keep their input and return an explicit skipped/rejected report.
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .foot_grounding import align_evidence, ground_motion, image_contacts


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_video_evidence(prediction_path, static_camera=None, flat_ground=None):
    """Load observations on their inference clock; do not guess from filenames."""
    import torch

    prediction_path = Path(prediction_path).resolve(strict=True)
    folder = prediction_path.parent
    timing_path = folder / 'video_timing.json'
    timing = json.loads(timing_path.read_text()) if timing_path.is_file() else {}
    settings = timing.get('signature', {}).get('settings') or {}
    camera = static_camera if static_camera is not None else settings.get('static_cam')
    if camera is not True:
        raise ValueError('fixed_camera_not_confirmed')
    if flat_ground is False:
        raise ValueError('nonflat_scene_declared')
    raw_path = folder / 'hmr4d_results_raw.pt'
    # A source-clock export may explicitly point to a separate raw checkpoint.
    prediction = torch.load(prediction_path, map_location='cpu', weights_only=False)
    raw_path = Path(prediction.get('inference_results_path', raw_path)).resolve(strict=True)
    raw = torch.load(raw_path, map_location='cpu', weights_only=False)
    logits = raw['net_outputs']['static_conf_logits']
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError('one_person_contact_logits_required')
    stationary = logits[0].sigmoid().detach().cpu().numpy()
    keypoint_path = folder / 'preprocess/vitpose.pt'
    keypoints = torch.load(keypoint_path, map_location='cpu', weights_only=True).numpy()
    fps = float(raw.get('inference_fps', timing.get('inference_fps', 30.)))
    source_fps = float(prediction.get('fps', 30.))
    source_count = len(prediction['smpl_params_global']['transl'])
    if abs(len(keypoints) / fps - source_count / source_fps) > max(1/fps, 1/source_fps) + 1e-6:
        raise ValueError('prediction_and_observation_timing_mismatch')
    evidence = image_contacts(keypoints, stationary, fps)
    # Without a declared flat floor, require an approximately stationary floor
    # band in image space. This is an eligibility heuristic, not scene truth.
    ankles = keypoints[:, [15, 16]]
    anchors = ((ankles[..., 2] >= .5)
               & (np.maximum(stationary[:, [0, 2]], stationary[:, [1, 3]]) >= .65))
    samples = ankles[..., 1][anchors]
    spread = float(np.quantile(samples, .9) - np.quantile(samples, .1))
    hips = keypoints[:, [11, 12], 1].mean(1)
    feet = ankles[..., 1].max(1)
    upright_fraction = float(((feet - hips) > .15 * evidence['body_scale_px']).mean())
    if flat_ground is None and (spread > .10 * evidence['body_scale_px'] or upright_fraction < .9):
        raise ValueError('flat_upright_scene_not_supported_by_observations')
    info = dict(method='image_contacts_and_actual_g1_soles', static_camera=camera,
                flat_ground='declared' if flat_ground else 'inferred_consistent_floor_band',
                floor_band_spread_px=spread, upright_fraction=upright_fraction,
                floor_image_y=evidence['floor_image_y'], inference_fps=fps,
                inputs_sha256={str(p): _digest(p) for p in
                               (prediction_path, raw_path, keypoint_path, *([timing_path] if timing_path.is_file() else []))})
    return evidence, fps, info


def auto_ground_motion(motion, model, prediction_path, mode='auto',
                       static_camera=None, flat_ground=None, progress=None):
    """Return (motion, report, audit); rejected proposals never replace input."""
    if mode not in ('auto', 'off', 'required'):
        raise ValueError('Unknown grounding mode')
    report = dict(protocol='gmr_auto_grounding_v1', mode=mode, status='skipped',
                  accepted=False, reason=None)
    if mode == 'off':
        report['reason'] = 'disabled'
        return motion, report, {}
    if motion.get('robot') != 'unitree_g1':
        report['reason'] = 'unsupported_robot_geometry'
        return motion, report, {}
    try:
        evidence, fps, info = load_video_evidence(prediction_path, static_camera, flat_ground)
        aligned = align_evidence(motion, evidence, fps)
        candidate, solver, trace = ground_motion(motion, model, aligned, progress=progress)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        report['reason'] = str(exc)
        return motion, report, {}
    report.update(solver)
    report.update(mode=mode, status='applied' if solver['accepted'] else 'rejected',
                  evidence=info, reason=None if solver['accepted'] else ';'.join(solver['reasons']),
                  implementation_sha256={Path(p).name: _digest(p) for p in
                    (__file__, Path(__file__).with_name('foot_grounding.py'))})
    if not solver['accepted']:
        return motion, report, trace
    # Record eligibility and the exact evidence with the serialized motion too.
    candidate['foot_grounding'] = copy.deepcopy(report)
    return candidate, report, trace
