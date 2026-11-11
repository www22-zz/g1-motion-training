#!/usr/bin/env python3
"""Collect version metadata without importing ML libraries or starting Isaac Sim."""
import argparse
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def run(argv, cwd=None):
    try:
        result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=20)
        return {"returncode": result.returncode, "stdout": result.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def collect(label, repositories, isaac_root):
    packages = {}
    for dist in metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            packages[name] = dist.version
    report = {
        "schema_version": 1,
        "label": label,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine()},
        "packages": dict(sorted(packages.items(), key=lambda item: item[0].lower())),
        "gpu": run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader"]),
        "nvcc": run(["nvcc", "--version"]),
        "storage_roots": {key: os.environ.get(key) for key in
                          ("MOTION_DATA_ROOT", "MOTION_MODELS_ROOT")},
        "repositories": {},
        "validation": "Metadata only; no package imports, GPU compute, conversion or training.",
    }
    for name, root in repositories:
        root = root.expanduser().resolve()
        report["repositories"][name] = {
            "path": str(root),
            "head": run(["git", "rev-parse", "HEAD"], cwd=root),
            "branch": run(["git", "branch", "--show-current"], cwd=root),
            "status": run(["git", "status", "--short"], cwd=root),
        }
        version = root / "VERSION"
        if version.is_file():
            report["repositories"][name]["version_file"] = version.read_text().strip()
    if isaac_root:
        version = isaac_root.expanduser() / "VERSION"
        report["isaac_sim_version_file"] = version.read_text().strip() if version.is_file() else None
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--isaac-root", type=Path)
    args = parser.parse_args()
    repositories = []
    for value in args.repo:
        name, separator, path = value.partition("=")
        if not separator or not name or not path:
            parser.error("--repo must be NAME=PATH")
        repositories.append((name, Path(path)))
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = collect(args.label, repositories, args.isaac_root)
    # Refuse to overwrite a previous machine/version record.
    with output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Environment metadata written: {output}")


if __name__ == "__main__":
    main()
