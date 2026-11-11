"""Automatically repair G1 support-foot heights using independent video evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco as mj
import numpy as np

from general_motion_retargeting.params import ROBOT_XML_DICT
from general_motion_retargeting.utils import foot_grounding as implementation


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_evidence(motion, gvhmr_dir):
    import torch
    raw_path = gvhmr_dir / 'hmr4d_results_raw.pt'
    keypoint_path = gvhmr_dir / 'preprocess/vitpose.pt'
    raw = torch.load(raw_path, map_location='cpu', weights_only=False)
    stationary = raw['net_outputs']['static_conf_logits'].sigmoid().detach().cpu().numpy()
    if stationary.shape[0] != 1:
        raise ValueError('One-person GVHMR output is required')
    keypoints = torch.load(keypoint_path, map_location='cpu', weights_only=True).detach().cpu().numpy()
    fps = float(raw['inference_fps'])
    return keypoints, stationary[0], fps, {str(p): digest(p) for p in (raw_path, keypoint_path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion_file', type=Path, required=True, help='GMR pickle, optionally with standing bookends')
    parser.add_argument('--output', type=Path, required=True, help='New directory; rejected proposals keep diagnostics only')
    parser.add_argument('--model', type=Path, default=ROBOT_XML_DICT['unitree_g1'])
    parser.add_argument('--gvhmr_dir', type=Path, help='Default: infer from motion source_file')
    parser.add_argument('--contacts', type=Path, help='Alternative reviewed NPZ: support_weights, flat_weights, airborne, fps, source_motion_sha256')
    parser.add_argument('--static_camera', action='store_true', help='Confirm source camera is fixed, with no zoom')
    parser.add_argument('--flat_ground', action='store_true', help='Confirm one flat floor')
    parser.add_argument('--max_root_correction_m', type=float, default=.6)
    parser.add_argument('--max_leg_correction_rad', type=float, default=.4)
    parser.add_argument('--max_evaluations', type=int, default=80)
    args = parser.parse_args(argv)
    try:
        if not args.flat_ground or (not args.contacts and not args.static_camera):
            raise ValueError('Confirm --flat_ground and, for automatic image evidence, --static_camera')
        source = args.motion_file.expanduser().resolve(strict=True)
        output = args.output.expanduser().resolve()
        model_path = args.model.expanduser().resolve(strict=True)
        if output.exists():
            raise FileExistsError(f'Use a new output directory: {output}')
        raw_bytes = source.read_bytes()
        source_hash = hashlib.sha256(raw_bytes).hexdigest()
        motion = pickle.loads(raw_bytes)
        config = implementation.GroundingConfig(max_root_correction_m=args.max_root_correction_m,
            max_leg_correction_rad=args.max_leg_correction_rad, max_evaluations=args.max_evaluations)
        model = mj.MjModel.from_xml_path(str(model_path))
        inputs = {str(source): source_hash, str(model_path): digest(model_path)}
        evidence_info = {}
        if args.contacts:
            contact_path = args.contacts.expanduser().resolve(strict=True)
            with np.load(contact_path, allow_pickle=False) as data:
                if str(data['source_motion_sha256'].item()) != source_hash:
                    raise ValueError('Reviewed contacts belong to another motion')
                if abs(float(data['fps'].item()) - float(motion['fps'])) > 1e-6:
                    raise ValueError('Reviewed contacts must already use the motion frame rate')
                evidence = {k: data[k] for k in ('support_weights', 'flat_weights', 'airborne')}
            inputs[str(contact_path)] = digest(contact_path)
            evidence_info['method'] = 'reviewed_motion_clock_weights'
        else:
            folder = (args.gvhmr_dir.expanduser().resolve() if args.gvhmr_dir else
                      Path(motion.get('source_file', '')).expanduser().resolve().parent)
            keypoints, stationary, fps, hashes = load_evidence(motion, folder)
            original_evidence = implementation.image_contacts(keypoints, stationary, fps, config)
            evidence = implementation.align_evidence(motion, original_evidence, fps)
            inputs.update(hashes)
            evidence_info = {k: original_evidence[k] for k in ('floor_image_y', 'floor_band_px', 'body_scale_px')}
            evidence_info.update(method='video_floor_band_and_gvhmr_stationary', gvhmr_dir=str(folder), inference_fps=fps)
            timing_path = folder / 'video_timing.json'
            if timing_path.exists():
                evidence_info['original_gvhmr_static_cam'] = json.loads(timing_path.read_text()).get(
                    'signature', {}).get('settings', {}).get('static_cam')
                inputs[str(timing_path)] = digest(timing_path)
        print('GROUNDING_EVIDENCE ' + json.dumps(evidence_info), flush=True)
        candidate, report, trace = implementation.ground_motion(motion, model, evidence, config,
            progress=lambda info: print('GROUNDING_PROGRESS ' + json.dumps(info), flush=True))
        report.update(source=str(source), input_sha256=inputs, evidence=evidence_info,
                      declared_static_camera=args.static_camera, declared_flat_ground=args.flat_ground,
                      implementation_sha256=digest(implementation.__file__), command_sha256=digest(__file__))
        if any(digest(path) != checksum for path, checksum in inputs.items()):
            raise ValueError('An input changed during optimization')
        output.mkdir(parents=True, exist_ok=False)
        with (output/'audit.npz').open('xb') as stream:
            np.savez_compressed(stream, **trace)
        if report['accepted']:
            payload = pickle.dumps(candidate, protocol=pickle.HIGHEST_PROTOCOL)
            report['output_sha256'] = hashlib.sha256(payload).hexdigest()
            with (output/'motion.pkl').open('xb') as stream:
                stream.write(payload)
        with (output/'report.json').open('x') as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
        print('GROUNDING_RESULT ' + json.dumps(report), flush=True)
        return 0 if report['accepted'] else 2
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, pickle.UnpicklingError) as error:
        print('GROUNDING_REJECTED: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
