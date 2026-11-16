"""Validate the pinned five experts and create a new external DAgger run."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multiteacher_dagger.storage import prepare
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--selection', type=Path,
                        default=Path('/home/wzq/motion_models/experts/standing/selected_policy.json'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = prepare(args.run_dir, args.selection, args.data_dir)
    print('PREFLIGHT_PASSED', manifest['teacher_input_dimensions'], flush=True)
    print('MANIFEST', args.run_dir/'manifest.json', flush=True)


if __name__ == '__main__':
    main()
