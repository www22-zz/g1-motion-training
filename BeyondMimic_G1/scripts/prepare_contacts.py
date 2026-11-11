"""Generate/reuse versioned contact labels for a final robot reference NPZ."""
import argparse
from pathlib import Path
from contact_workflow import ensure_labels

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion_file',type=Path,required=True)
    parser.add_argument('--labels',type=Path,help='Publish an existing reviewed annotation instead of auto-labelling')
    args=parser.parse_args()
    print(ensure_labels(args.motion_file,args.labels),flush=True)
