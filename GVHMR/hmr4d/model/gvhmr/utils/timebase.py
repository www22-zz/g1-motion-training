"""Experimental rate conversion for a checkpoint whose reference clock is 30 Hz.

These conversions preserve explicit time units, not learned prediction accuracy.
The existing weights have not been trained or validated at the new sampling rate.
"""

import math
from pytorch3d.transforms import (
    rotation_6d_to_matrix, matrix_to_axis_angle, axis_angle_to_matrix, matrix_to_rotation_6d,
)


def reference_step(fps):
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Inference frame rate must be finite and positive")
    return 30.0 / fps


def camera_at_reference_rate(rotations_6d, fps):
    step = reference_step(fps)
    if step == 1.0:
        return rotations_6d
    angles = matrix_to_axis_angle(rotation_6d_to_matrix(rotations_6d))
    return matrix_to_rotation_6d(axis_angle_to_matrix(angles / step))
