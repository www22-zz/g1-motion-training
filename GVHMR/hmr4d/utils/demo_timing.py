"""Keep the demo's 30 Hz model clock separate from the source video clock."""

import json
import shutil
from fractions import Fraction
from pathlib import Path

import av
import imageio.v3 as iio
import torch
import torch.nn.functional as F
from pytorch3d.transforms import axis_angle_to_quaternion, quaternion_to_axis_angle


MODEL_FPS = 30
TIMING_VERSION = 1


def read_video_timing(path):
    """Read actual display timestamps, normalized to the first decoded frame."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate
        if rate is None or rate <= 0:
            raise ValueError(f"Cannot determine video frame rate: {path}")
        timestamps = [float(frame.time) if frame.time is not None else i / float(rate)
                      for i, frame in enumerate(container.decode(stream))]
    if not timestamps:
        raise ValueError(f"Video contains no frames: {path}")
    start = timestamps[0]
    timestamps = [t - start for t in timestamps]
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError(f"Video timestamps must be strictly increasing: {path}")
    # The renderer writes CFR. Refuse to silently distort a variable-rate source.
    if any(abs(t - i / float(rate)) > 0.002 for i, t in enumerate(timestamps)):
        raise ValueError("Variable-frame-rate input: convert to constant frame rate before running the demo.")
    return {"fps_num": rate.numerator, "fps_den": rate.denominator,
            "frame_count": len(timestamps), "frame_times": timestamps}


def prepare_model_video(source, destination, metadata_path, crf=23, settings=None, invalidate_paths=(),
                        inference_mode="30"):
    """Cache a 30 Hz video, or copy every original frame in source-rate mode.

    Returns (timing, changed). Known derived artifacts are invalidated before
    committing the new cache metadata, so interruption cannot validate stale poses.
    """
    source, destination, metadata_path = map(Path, (source, destination, metadata_path))
    if inference_mode not in ("30", "source"):
        raise ValueError("inference_mode must be '30' or 'source'")
    if source.resolve() == destination.resolve():
        raise ValueError("Use the original video as --video, not the demo's 0_input_video.mp4.")
    stat = source.stat()
    signature = {"version": TIMING_VERSION, "source": str(source.resolve()),
                 "source_size": stat.st_size, "source_mtime_ns": stat.st_mtime_ns,
                 "inference_fps": MODEL_FPS if inference_mode == "30" else "source", "settings": settings}
    if destination.exists() and metadata_path.exists():
        try:
            cached = json.loads(metadata_path.read_text())
            if cached["signature"] == signature:
                return cached, False
        except (ValueError, KeyError):
            pass
    timing = read_video_timing(source)
    partial = destination.with_name(destination.stem + ".partial.mp4")
    destination.parent.mkdir(parents=True, exist_ok=True)
    frames_written = 0
    try:
        if inference_mode == "source":
            shutil.copyfile(source, partial)  # No dropped, duplicated, or re-encoded frames.
            frames_written = timing["frame_count"]
        else:
            # setpts makes source clips with a nonzero start time start at t=0.
            with iio.imopen(source, "r", plugin="pyav") as reader, iio.imopen(partial, "w", plugin="pyav") as writer:
                writer.init_video_stream("libx264", fps=MODEL_FPS)
                writer._video_stream.options = {"crf": str(crf)}
                for frame in reader.iter(filter_sequence=[("setpts", "PTS-STARTPTS"),
                                                           ("fps", "fps=30:start_time=0:round=near")]):
                    writer.write_frame(frame)
                    frames_written += 1
        if frames_written == 0:
            raise ValueError("Resampling produced no frames.")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    inference_fps = timing["fps_num"] / timing["fps_den"] if inference_mode == "source" else MODEL_FPS
    result = {"signature": signature, "source": timing, "inference_frame_count": frames_written,
              "inference_fps": inference_fps, "inference_mode": inference_mode}
    for artifact in invalidate_paths:
        Path(artifact).unlink(missing_ok=True)
    temporary_metadata = metadata_path.with_suffix(".partial.json")
    temporary_metadata.write_text(json.dumps(result, indent=2))
    temporary_metadata.replace(metadata_path)
    return result, True


def _sample(values, positions, rotations=False):
    """Linear interpolation for vectors; shortest-arc SLERP for axis angles."""
    positions = positions.to(device=values.device, dtype=values.dtype).clamp(0, len(values) - 1)
    lo = positions.floor().long()
    hi = (lo + 1).clamp(max=len(values) - 1)
    weight = positions - lo
    if not rotations:
        weight = weight.reshape((-1,) + (1,) * (values.ndim - 1))
        return torch.lerp(values[lo], values[hi], weight)
    shape = values.shape[1:]
    quaternions = axis_angle_to_quaternion(values.reshape(len(values), -1, 3))
    a, b = quaternions[lo], quaternions[hi]
    dot = (a * b).sum(-1, keepdim=True)
    b = torch.where(dot < 0, -b, b)
    dot = dot.abs().clamp(0, 1)
    theta = dot.acos()
    weight = weight[:, None, None]
    denominator = theta.sin().clamp_min(1e-8)
    spherical = ((1 - weight) * theta).sin() / denominator * a + (weight * theta).sin() / denominator * b
    linear = torch.lerp(a, b, weight)
    q = F.normalize(torch.where(dot > 0.9995, linear, spherical), dim=-1)
    sampled = quaternion_to_axis_angle(q).reshape((-1,) + shape)
    # Preserve the exact original representation at known sample times.
    exact = (positions == lo).reshape((-1,) + (1,) * len(shape))
    return torch.where(exact, values[lo], sampled)


def prediction_at_source_times(prediction, timing):
    """Export SMPL parameters on the original clock, without stretching time.

    Source mode copies each prediction directly. In 30 Hz mode, the final
    fraction of a model frame holds the last prediction. Raw network outputs
    remain in the separate inference checkpoint.
    """
    source = timing["source"]
    model_length = len(prediction["smpl_params_global"]["transl"])
    if model_length < 1 or model_length != timing.get("inference_frame_count", model_length):
        raise ValueError("Prediction length does not match the 30 fps inference video. Re-run inference.")
    sequences = [prediction["K_fullimg"]]
    for group in ("smpl_params_global", "smpl_params_incam"):
        sequences.extend(prediction[group].values())
    if any(len(value) != model_length for value in sequences):
        raise ValueError("Prediction parameters must have one entry per inference frame.")
    times = torch.tensor(source["frame_times"], dtype=torch.float64)
    inference_fps = timing.get("inference_fps", MODEL_FPS)
    native = timing.get("inference_mode") == "source"
    if native and len(times) != model_length:
        raise ValueError("Source-rate inference must predict every source frame.")
    positions = torch.arange(model_length, dtype=torch.float64) if native else times * inference_fps
    # PTS can carry rounding error; keep exact 30 Hz samples unchanged.
    positions = torch.where((positions - positions.round()).abs() < 1e-5, positions.round(), positions)
    result = {k: v for k, v in prediction.items() if k != "net_outputs"}
    for group in ("smpl_params_global", "smpl_params_incam"):
        result[group] = {
            name: value.clone() if native else _sample(value, positions, rotations=name in ("body_pose", "global_orient"))
            for name, value in prediction[group].items()
        }
    result["K_fullimg"] = prediction["K_fullimg"].clone() if native else _sample(prediction["K_fullimg"], positions)
    rate = Fraction(source["fps_num"], source["fps_den"])
    result.update(fps=float(rate), fps_num=rate.numerator, fps_den=rate.denominator,
                  frame_times=times, inference_fps=inference_fps,
                  inference_mode=timing.get("inference_mode", "30"),
                  pose_sampling="per_source_frame_prediction" if native else "resampled_inference")
    return result
