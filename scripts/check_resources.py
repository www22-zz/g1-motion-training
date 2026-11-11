#!/usr/bin/env python3
"""Check required handoff assets and SHA256 without importing ML/simulation packages."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--manifest', type=Path, default=Path(__file__).resolve().parents[1]/'manifests/resource-files.json')
    parser.add_argument('--skip-hash', action='store_true', help='Presence/size check only; not an integrity verification.')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    failures = []
    optional = []
    verified = 0
    for item in manifest['files']:
        path = args.repo_root/item['path']
        if not path.is_file():
            (failures if item['required'] else optional).append(item['path'])
            continue
        if path.stat().st_size != item['bytes']:
            failures.append(item['path']+' (size mismatch)')
            continue
        if not args.skip_hash:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(4*1024*1024), b''):
                    digest.update(block)
            if digest.hexdigest() != item['sha256']:
                failures.append(item['path']+' (SHA256 mismatch)')
                continue
        verified += 1
    print(json.dumps({'verified_files':verified, 'hashes_checked':not args.skip_hash,
                      'required_missing_or_mismatched':failures, 'optional_missing':optional}, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
