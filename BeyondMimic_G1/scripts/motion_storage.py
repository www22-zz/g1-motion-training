"""External motion storage. Kept identical in the three standalone projects.

MOTION_DATA_ROOT and MOTION_MODELS_ROOT may override the per-user defaults.
This module uses only the standard library so all three Python environments work.
"""

import hashlib
import os
from pathlib import Path
import shutil
import tempfile


def data_root():
    return Path(os.environ.get("MOTION_DATA_ROOT", Path.home() / "motion_data")).expanduser().resolve()


def models_root():
    return Path(os.environ.get("MOTION_MODELS_ROOT", Path.home() / "motion_models")).expanduser().resolve()


def motion_name(source, name=None):
    source = Path(source).expanduser().resolve()
    if name is None:
        try:
            parts = source.relative_to(data_root()).parts
        except ValueError:
            parts = ()
        if len(parts) >= 2:
            name = parts[0]
        elif source.stem.startswith("hmr4d_results"):
            name = source.parent.name
        else:
            name = source.stem
    if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError("Motion name must be a single nonempty folder name.")
    return name


def stage_dir(source, stage, name=None):
    if stage not in ("gvhmr", "gmr", "beyondmimic"):
        raise ValueError(f"Unknown motion stage: {stage}")
    return data_root() / motion_name(source, name) / stage


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_video(source, name=None):
    """Keep an original copy, reusing identical input and refusing name collisions."""
    source = Path(source).expanduser().resolve(strict=True)
    destination = data_root() / motion_name(source, name) / ("source" + source.suffix.lower())
    if source == destination:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise FileExistsError(f"Different video already archived at {destination}; use --motion_name.")
        return destination
    fd, temporary = tempfile.mkstemp(prefix=".source-", dir=destination.parent)
    os.close(fd)
    temporary = Path(temporary)
    try:
        shutil.copy2(source, temporary)
        try:
            os.link(temporary, destination)  # Atomic publication without replacing existing data.
        except FileExistsError:
            if sha256(source) != sha256(destination):
                raise FileExistsError(f"Different video already archived at {destination}; use --motion_name.")
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def new_expert_run(source, name=None):
    """Reserve a model run under the external model root."""
    action = motion_name(source, name)
    parent = models_root() / "experts" / action
    parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        candidate = parent / f"run_{index:03d}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            index += 1
