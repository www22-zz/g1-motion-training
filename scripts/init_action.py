#!/usr/bin/env python3
"""Create empty standard action directories; never overwrite an existing artifact."""
import argparse
import os
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.action):
        parser.error('Use letters, numbers, underscore or hyphen; start with a letter/number.')
    data = Path(os.environ.get('MOTION_DATA_ROOT', Path.home()/'motion_data')).expanduser()/args.action
    models = Path(os.environ.get('MOTION_MODELS_ROOT', Path.home()/'motion_models')).expanduser()/'experts'/args.action
    for stage in ['gvhmr', 'gmr', 'beyondmimic', 'annotations', 'previews', 'reports', 'provenance']:
        (data/stage).mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    print(f'Action data: {data.resolve()}')
    print(f'Expert root: {models.resolve()}')
    print('No run directory or data/model file has been created or replaced.')


if __name__ == '__main__':
    main()
