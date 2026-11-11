"""Reduce G1 standing-transition foot drift, preserving the original action."""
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
from general_motion_retargeting.utils import transition_drift as implementation


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion_file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory')
    parser.add_argument('--model', type=Path, default=ROBOT_XML_DICT['unitree_g1'])
    parser.add_argument('--entry_end', type=int, help='First original action frame, zero-based; default: metadata')
    parser.add_argument('--exit_start', type=int, help='Last original action frame, zero-based; default: metadata')
    parser.add_argument('--entry_support', choices=('auto', 'left', 'right', 'both'), default='auto')
    parser.add_argument('--exit_support', choices=('auto', 'left', 'right', 'both'), default='auto')
    parser.add_argument('--settle_seconds', type=float, default=.8)
    parser.add_argument('--swing_height_m', type=float, default=.035)
    parser.add_argument('--max_root_xy_m', type=float, default=.2)
    parser.add_argument('--max_leg_change_rad', type=float, default=.6)
    parser.add_argument('--max_evaluations', type=int, default=80)
    args = parser.parse_args(argv)
    try:
        source = args.motion_file.expanduser().resolve(strict=True)
        model_path = args.model.expanduser().resolve(strict=True)
        output = args.output.expanduser().resolve()
        if output.exists():
            raise FileExistsError(f'Choose a new output directory: {output}')
        inputs = {str(source): digest(source), str(model_path): digest(model_path)}
        motion = pickle.loads(source.read_bytes())
        cfg = implementation.DriftConfig(settle_seconds=args.settle_seconds, swing_height_m=args.swing_height_m,
            max_root_xy_m=args.max_root_xy_m, max_leg_change_rad=args.max_leg_change_rad,
            max_evaluations=args.max_evaluations)
        candidate, report, trace = implementation.repair_transition_drift(
            motion, mj.MjModel.from_xml_path(str(model_path)), cfg,
            entry_end=args.entry_end, exit_start=args.exit_start,
            entry_support=args.entry_support, exit_support=args.exit_support,
            progress=lambda value: print('TRANSITION_DRIFT_PROGRESS '+json.dumps(value), flush=True))
        report.update(source=str(source), input_sha256=inputs,
                      implementation_sha256=digest(implementation.__file__), command_sha256=digest(__file__))
        if any(digest(path) != value for path, value in inputs.items()):
            raise ValueError('Input changed during processing')
        output.mkdir(parents=True, exist_ok=False)
        with (output/'audit.npz').open('xb') as stream:
            np.savez_compressed(stream, **trace)
        if report['accepted']:
            payload = pickle.dumps(candidate, protocol=pickle.HIGHEST_PROTOCOL)
            report['output_sha256'] = hashlib.sha256(payload).hexdigest()
            with (output/'motion.pkl').open('xb') as stream:
                stream.write(payload)
        with (output/'report.json').open('x') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        print('TRANSITION_DRIFT_RESULT '+json.dumps(report), flush=True)
        return 0 if report['accepted'] else 2
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, pickle.UnpicklingError) as error:
        print('TRANSITION_DRIFT_REJECTED: '+str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
