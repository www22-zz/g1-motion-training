"""Pure supervised multi-teacher DAgger, separate from the Isaac PPO pilots."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT / 'scripts', ROOT / 'source/whole_body_tracking/whole_body_tracking/utils'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
