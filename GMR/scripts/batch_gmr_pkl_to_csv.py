"""Export GMR motion as numeric CSV plus a .fps.json timing sidecar."""

import argparse
import json
from pathlib import Path
import pickle
from general_motion_retargeting.utils.motion_storage import stage_dir

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def positive_fps(value):
    fps = float(value)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Frame rate must be finite and positive, got {value!r}")
    return fps


def convert_file(source, output_folder, target_fps=None):
    source, output_folder = Path(source), Path(output_folder)
    with source.open("rb") as f:
        data = pickle.load(f)
    source_fps = positive_fps(data.get("fps", 30))
    fps = source_fps if target_fps is None else positive_fps(target_fps)
    joints = np.asarray(data["dof_pos"])
    position = np.asarray(data["root_pos"])
    rotation = np.asarray(data["root_rot"])  # GMR stores quaternions in xyzw order.
    if joints.ndim != 2 or len(joints) == 0:
        raise ValueError(f"Expected nonempty (frames, joints) dof_pos in {source}")
    source_frames = len(joints)
    if position.shape != (source_frames, 3) or rotation.shape != (source_frames, 4):
        raise ValueError(f"Root pose and joint frame counts do not agree in {source}")
    if not all(np.isfinite(v).all() for v in (position, rotation, joints)):
        raise ValueError(f"Motion contains NaN or infinity: {source}")
    if (np.linalg.norm(rotation, axis=1) < 1e-8).any():
        raise ValueError(f"Motion contains a zero quaternion: {source}")

    if not np.isclose(fps, source_fps, rtol=1e-10, atol=0):
        count = max(1, int(np.ceil(source_frames * fps / source_fps - 1e-9)))
        times = np.arange(source_frames) / source_fps
        target_times = np.minimum(np.arange(count) / fps, times[-1])
        if source_frames == 1:
            position = np.repeat(position, count, axis=0)
            rotation = np.repeat(rotation, count, axis=0)
            joints = np.repeat(joints, count, axis=0)
        else:
            positions = target_times * source_fps
            lo = np.floor(positions).astype(int).clip(0, source_frames - 1)
            hi = (lo + 1).clip(max=source_frames - 1)
            weight = (positions - lo)[:, None]
            position = position[lo] * (1 - weight) + position[hi] * weight
            joints = joints[lo] * (1 - weight) + joints[hi] * weight
            rotation = Slerp(times, Rotation.from_quat(rotation))(target_times).as_quat()

    motion = np.column_stack((position, rotation, joints)).astype(np.float32)
    output_folder.mkdir(parents=True, exist_ok=True)
    csv_path = output_folder / (source.stem + ".csv")
    metadata_path = csv_path.with_suffix(".fps.json")
    metadata = {
        "version": 1,
        "fps": fps,
        "frame_count": len(motion),
        "duration_seconds": len(motion) / fps,
        "source_fps": source_fps,
        "source_frame_count": source_frames,
        "source_file": str(source.resolve()),
        "quaternion_order": "xyzw",
        "joint_count": joints.shape[1],
    }
    if data.get('transition_smoothing', {}).get('accepted'):
        if not np.isclose(fps, source_fps, rtol=1e-10, atol=0):
            raise ValueError('Smoothed references must preserve fps for transition window metadata; resample in csv_to_npz')
        metadata['recommended_interpolation'] = 'c2'
        metadata['transition_smoothing'] = data['transition_smoothing']
    temporary_csv = csv_path.with_suffix(".csv.tmp")
    temporary_metadata = metadata_path.with_suffix(".json.tmp")
    try:
        np.savetxt(temporary_csv, motion, delimiter=",")
        temporary_metadata.write_text(json.dumps(metadata, indent=2) + "\n")
        temporary_csv.replace(csv_path)
        temporary_metadata.replace(metadata_path)
    finally:
        temporary_csv.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
    return csv_path, metadata


def main():
    parser = argparse.ArgumentParser(description="Convert GMR pickle files to CSV for BeyondMimic")
    parser.add_argument("--folder", type=Path, required=True, help="Folder containing GMR .pkl files")
    parser.add_argument("--output_folder", type=Path,
                        help="Override CSV folder; default: ~/motion_data/<motion>/gmr")
    parser.add_argument("--tgt_fps", type=positive_fps, default=None,
                        help="Explicitly resample to this rate; default: preserve each file's fps")
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f"Folder does not exist: {args.folder}")
    files = sorted(args.folder.glob("*.pkl"))
    if not files:
        parser.error(f"No .pkl files found in {args.folder}")
    for i, source in enumerate(files, start=1):
        output_folder = args.output_folder or stage_dir(source, "gmr")
        csv_path, metadata = convert_file(source, output_folder, args.tgt_fps)
        print(f"({i}/{len(files)}) {metadata['source_fps']:.5f} -> {metadata['fps']:.5f} fps, "
              f"{metadata['frame_count']} frames: {csv_path}")


if __name__ == "__main__":
    main()
