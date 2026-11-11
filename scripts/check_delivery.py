#!/usr/bin/env python3
"""Verify delivered archives before unpacking; does not modify environments."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('delivery_root', type=Path)
    parser.add_argument('--group', choices=['all', 'environment', 'pretrained'], default='all')
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).resolve().parents[1]/'manifests/delivery-files.json').read_text())
    errors = []
    count = 0
    for item in manifest['files']:
        if args.group != 'all' and item['group'] != args.group:
            continue
        path = args.delivery_root/item['path']
        if not path.is_file() or path.stat().st_size != item['bytes']:
            errors.append(item['path']+' (missing or size mismatch)')
            continue
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(4*1024*1024), b''):
                digest.update(block)
        if digest.hexdigest() != item['sha256']:
            errors.append(item['path']+' (SHA256 mismatch)')
        else:
            count += 1
    print(json.dumps({'verified_archives':count, 'errors':errors}, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == '__main__':
    main()
