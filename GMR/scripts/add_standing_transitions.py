"""Create standing -> motion -> standing in a NEW output directory."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

# Also work when launched by absolute path from outside the checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco as mj

from general_motion_retargeting.params import ROBOT_XML_DICT
from general_motion_retargeting.utils import standing_transitions as implementation


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion_file", type=Path, required=True, help="Unpadded GMR pickle, xyzw root rotation")
    parser.add_argument("--output", type=Path, required=True, help="New directory for motion.pkl and report.json")
    parser.add_argument("--model", type=Path, default=ROBOT_XML_DICT["unitree_g1"], help="G1 MuJoCo XML")
    parser.add_argument("--standing_pose", type=Path, help="JSON object: joint name -> radians; overrides default G1 stance")
    parser.add_argument("--transition_seconds", type=float, default=1.5, help="Default duration of each transition")
    parser.add_argument("--entry_seconds", type=float, help="Override entry transition duration")
    parser.add_argument("--exit_seconds", type=float, help="Override exit transition duration")
    parser.add_argument("--hold_seconds", type=float, default=.5, help="Standing hold at each end (zero allowed)")
    parser.add_argument("--boundary_mode", choices=("velocity", "acceleration", "zero"), default="velocity",
                        help="Match original endpoint velocity (default), velocity+acceleration, or neither")
    parser.add_argument("--clearance_mm", type=float, default=1., help="Standing floor clearance in millimeters")
    parser.add_argument("--max_lift_m", type=float, default=.15, help="Reject larger added root-height corrections")
    parser.add_argument("--foot_bodies", nargs=2, default=implementation.FOOT_BODIES)
    args = parser.parse_args(argv)
    try:
        source = args.motion_file.expanduser().resolve(strict=True)
        output = args.output.expanduser().resolve()
        model_path = args.model.expanduser().resolve(strict=True)
        # Reserve nothing and load no pickle if the requested destination is occupied.
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}; choose a new version")
        model_hash = sha256(model_path)
        source_bytes = source.read_bytes()
        source_hash = hashlib.sha256(source_bytes).hexdigest()
        motion = pickle.loads(source_bytes)
        if not isinstance(motion, dict):
            raise ValueError("Expected a GMR motion dictionary")
        pose_bytes = args.standing_pose.expanduser().read_bytes() if args.standing_pose else None
        overrides = json.loads(pose_bytes) if pose_bytes is not None else None
        model = mj.MjModel.from_xml_path(str(model_path))
        standing = implementation.g1_standing_pose(model, overrides)
        candidate, report = implementation.add_standing_transitions(
            motion, model, standing, transition_seconds=args.transition_seconds,
            hold_seconds=args.hold_seconds, entry_seconds=args.entry_seconds, exit_seconds=args.exit_seconds,
            clearance_m=args.clearance_mm / 1000, max_lift_m=args.max_lift_m,
            boundary_mode=args.boundary_mode, foot_bodies=args.foot_bodies)
        report.update(source=str(source), source_sha256=source_hash, model=str(model_path),
                      model_sha256=model_hash, implementation_sha256=sha256(implementation.__file__),
                      command_sha256=sha256(__file__),
                      standing_pose_sha256=hashlib.sha256(pose_bytes).hexdigest() if pose_bytes else None)
        payload = pickle.dumps(candidate, protocol=pickle.HIGHEST_PROTOCOL)
        report["output_sha256"] = hashlib.sha256(payload).hexdigest()
        if sha256(source) != source_hash or sha256(model_path) != model_hash:
            raise RuntimeError("Input changed during processing; no output published")
        output.mkdir(parents=True, exist_ok=False)
        with (output / "motion.pkl").open("xb") as stream:
            stream.write(payload)
        with (output / "report.json").open("x") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps({"output": str(output), "accepted": True,
                          "original_frames": report["original_frames"], "new_frames": report["new_frames"],
                          "original_frame_range_zero_based": report["original_frame_range_zero_based"]}))
        return 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, pickle.UnpicklingError) as error:
        print(f"STANDING_TRANSITIONS_REJECTED: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
