"""Read CSV frame-rate metadata without importing Isaac Sim."""

import json
import math
from pathlib import Path


def resolve_input_fps(motion_file, explicit_fps=None):
    """An explicit rate wins; otherwise use the sidecar, then legacy 30 fps."""
    if explicit_fps is not None:
        value = explicit_fps
    else:
        sidecar = Path(motion_file).with_suffix(".fps.json")
        value = json.loads(sidecar.read_text())["fps"] if sidecar.exists() else 30
    fps = float(value)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Input frame rate must be finite and positive, got {value!r}")
    return fps
