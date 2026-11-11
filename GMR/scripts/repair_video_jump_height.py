"""Recover visible foot clearance using a fixed-camera video's ankle tracks.

This is an offline kinematic correction, not a dynamically validated motion.
Writes a new directory and never overwrites the input motion or shared IK config.
"""
import argparse
import copy
import hashlib
import json
import pickle
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks, savgol_filter


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def set_pose(model, data, motion, index):
    data.qpos[:3] = motion["root_pos"][index]
    data.qpos[3:7] = motion["root_rot"][index, [3, 0, 1, 2]]
    data.qpos[7:] = motion["dof_pos"][index]
    mj.mj_forward(model, data)


def sole_heights(model, data, motion, soles):
    result = []
    for i in range(len(motion["root_pos"])):
        set_pose(model, data, motion, i)
        result.append([data.geom_xpos[g, 2] - model.geom_size[g, 0] for g in soles])
    return np.asarray(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", required=True)
    parser.add_argument("--previous", required=True)
    parser.add_argument("--keypoints", required=True)
    parser.add_argument("--xml", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--nose_height_fraction", type=float, default=0.90,
                        help="Approximate standing nose-to-ankle/full-height ratio")
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    motion = pickle.loads(Path(args.motion).read_bytes())
    previous = pickle.loads(Path(args.previous).read_bytes())
    tracks = torch.load(args.keypoints, map_location="cpu", weights_only=True).numpy()
    n = len(motion["root_pos"])
    if tracks.shape != (n, 17, 3) or len(previous["root_pos"]) != n:
        raise ValueError("Motion and COCO-17 video tracks must have matching frames")
    if not np.isfinite(tracks).all() or np.min(tracks[:, [15, 16], 2]) < 0.5:
        raise ValueError("Insufficient ankle tracking confidence; review video manually")
    model = mj.MjModel.from_xml_path(args.xml)
    data = mj.MjData(model)
    soles = [g for g in range(model.ngeom)
             if "ankle" in (model.body(int(model.geom_bodyid[g])).name or "")
             and model.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE]
    if len(soles) != 8:
        raise ValueError("Expected the G1's eight sole collision spheres")
    original_clearance = sole_heights(model, data, motion, soles).min(axis=1)
    previous_clearance = sole_heights(model, data, previous, soles).min(axis=1)

    # Image y increases downwards. The lower of the two ankles is the
    # conservative indicator of double-foot flight. Local downward extrema
    # anchor a slowly changing ground line, rather than forcing every frame down.
    ankle_y = tracks[:, [15, 16], 1].max(axis=1)
    smoothed_y = savgol_filter(ankle_y, 5, 2)
    contacts, _ = find_peaks(smoothed_y, distance=7, prominence=4)
    anchors = np.unique(np.r_[0, contacts, n - 1])
    ground_y = PchipInterpolator(anchors, smoothed_y[anchors])(np.arange(n))
    flight_pixels = np.maximum(ground_y - smoothed_y, 0)

    # Calibrate relative body scale from the first standing frames and the robot
    # mesh extent. Metric clearance remains approximate for a monocular video.
    set_pose(model, data, motion, 0)
    bounds = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == 0:
            continue
        rotation = data.geom_xmat[g].reshape(3, 3)
        box = model.geom_aabb[g]
        center = data.geom_xpos[g] + rotation @ box[:3]
        half_height = np.abs(rotation[2]) @ box[3:]
        bounds.append((center[2] - half_height, center[2] + half_height))
    robot_height = max(b[1] for b in bounds) - min(b[0] for b in bounds)
    nose_to_ankle_pixels = np.median(
        tracks[:16, [15, 16], 1].mean(axis=1) - tracks[:16, 0, 1])
    meters_per_pixel = robot_height * args.nose_height_fraction / nose_to_ankle_pixels
    # Suppress subpixel tracker noise at contacts, with a continuous soft onset.
    noise_px = 2.0
    cleaned_pixels = np.where(flight_pixels <= noise_px, 0,
                              (flight_pixels - noise_px) ** 2 / flight_pixels.clip(1e-9))
    desired_clearance = 0.001 + cleaned_pixels * meters_per_pixel
    repaired = copy.deepcopy(motion)
    repaired["root_pos"] = np.array(motion["root_pos"], copy=True)
    repaired["root_pos"][:, 2] += desired_clearance - original_clearance
    actual = sole_heights(model, data, repaired, soles).min(axis=1)
    if not np.allclose(actual, desired_clearance, atol=1e-6):
        raise AssertionError("FK sole clearance does not match the requested curve")
    if not np.isfinite(repaired["root_pos"]).all() or np.min(actual) < -1e-6:
        raise AssertionError("Nonfinite result or ground penetration")
    assert np.array_equal(repaired["dof_pos"], motion["dof_pos"])
    assert np.array_equal(repaired["root_rot"], motion["root_rot"])
    peaks, _ = find_peaks(flight_pixels, prominence=7, distance=7)
    report = {
        "method": "Video ankle clearance / robot body scale; root-z-only correction of fresh GMR",
        "fps": float(motion["fps"]), "frames": n,
        "robot_height_m": float(robot_height),
        "meters_per_pixel": float(meters_per_pixel),
        "nose_height_fraction": args.nose_height_fraction,
        "contact_anchor_frames": anchors.tolist(),
        "jumps": [{"frame": int(i), "time_s": float(i / motion["fps"]),
                   "video_clearance_pixels": float(flight_pixels[i]),
                   "previous_clearance_m": float(previous_clearance[i]),
                   "fresh_gmr_clearance_m": float(original_clearance[i]),
                   "repaired_clearance_m": float(actual[i])} for i in peaks],
        "maximum_clearance_m": float(actual.max()),
        "minimum_clearance_m": float(actual.min()),
        "maximum_root_step_m": float(np.max(np.linalg.norm(np.diff(repaired["root_pos"], axis=0), axis=1))),
        "joint_angles_and_root_rotation_unchanged_from_fresh_gmr": True,
        "physics_validated": False,
        "limitations": "Approximate monocular scale; fixed-camera short clip; no support IK or dynamics validation.",
        "input_hashes": {str(p): digest(p) for p in [args.motion, args.previous, args.keypoints, args.xml]},
    }
    repaired["video_jump_repair"] = report
    out.mkdir(parents=True)
    (out / "motion.pkl").write_bytes(pickle.dumps(repaired))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    np.savez(out / "height_curves.npz", video_ankle_y=ankle_y,
             ground_y=ground_y, video_clearance_pixels=flight_pixels,
             previous_clearance=previous_clearance, fresh_clearance=original_clearance,
             repaired_clearance=actual)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
