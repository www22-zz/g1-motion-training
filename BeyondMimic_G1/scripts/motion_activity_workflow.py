"""Immutable external reference-activity annotation cache for the local pipeline."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from motion_storage import data_root, motion_name, sha256

UTILS = Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking/utils'
sys.path.insert(0, str(UTILS))
from motion_activity import ActivityConfig, PROTOCOL, infer_activity


def ensure_activity_labels(motion_file, config=None):
    motion_file = Path(motion_file).expanduser().resolve(strict=True)
    config = config or ActivityConfig()
    config.validate()
    from dataclasses import asdict
    recipe = {'protocol': PROTOCOL, 'motion_sha256': sha256(motion_file),
              'algorithm_sha256': sha256(UTILS/'motion_activity.py'), 'config': asdict(config)}
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:20]
    destination = data_root()/motion_name(motion_file)/'annotations'/'activity_auto'/f'{motion_file.stem}_{key}'
    if not destination.exists():
        with np.load(motion_file, allow_pickle=False) as archive:
            data = infer_activity(archive, config)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_root = Path(tempfile.mkdtemp(prefix='.preparing-', dir=destination.parent))
        temporary = temporary_root/'version'
        temporary.mkdir()
        try:
            np.savez_compressed(temporary/'activity.npz', moving=data['moving'], signals=data['signals'],
                                fps=np.asarray(data['fps']), recipe_json=np.asarray(json.dumps(recipe, sort_keys=True)))
            summary = {**recipe, 'motion_file': str(motion_file), 'frames': len(data['moving']),
                       'moving_seconds': float(data['moving'].sum()/data['fps']),
                       'static_seconds': float((~data['moving']).sum()/data['fps']),
                       'signal_names': data['signal_names'], 'segments': data['segments']}
            # SVG has no plotting dependency and can be opened directly in a browser.
            width, height = 1200, 120
            rectangles = []
            for segment in data['segments']:
                a, b = segment['start_frame'], segment['end_frame_exclusive']
                color = '#e58a2b' if segment['state'] == 'moving' else '#4b91cf'
                rectangles.append(f'<rect x="{a/len(data["moving"])*width:.2f}" y="35" '
                                  f'width="{(b-a)/len(data["moving"])*width:.2f}" height="45" fill="{color}">'
                                  f'<title>{segment["state"]}: {a/data["fps"]:.2f}–{b/data["fps"]:.2f}s</title></rect>')
            (temporary/'timeline.svg').write_text(
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">'
                '<rect width="100%" height="100%" fill="white"/>'
                '<text x="8" y="22" font-size="17">Reference activity: orange=moving, blue=static</text>'
                + ''.join(rectangles) + f'<text x="8" y="105" font-size="15">0 s — {len(data["moving"])/data["fps"]:.2f} s</text></svg>')
            np.savetxt(temporary/'signals.csv', np.column_stack([
                np.arange(len(data['moving']))/data['fps'], data['moving'].astype(int), data['signals']]),
                delimiter=',', header=','.join(['time_s', 'moving']+data['signal_names']), comments='')
            summary['labels_sha256'] = sha256(temporary/'activity.npz')
            (temporary/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
            try:
                temporary.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
        finally:
            shutil.rmtree(temporary_root)
    summary = json.loads((destination/'summary.json').read_text())
    labels = destination/'activity.npz'
    if sha256(labels) != summary['labels_sha256']:
        raise ValueError('Cached activity labels changed; refusing to overwrite the annotation')
    with np.load(labels, allow_pickle=False) as archive:
        if json.loads(str(archive['recipe_json'].item())) != recipe:
            raise ValueError('Activity label cache recipe mismatch')
    print(f'ACTIVITY_LABELS_READY {labels}', flush=True)
    return labels


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion_file', type=Path, required=True)
    parser.add_argument('--config', type=Path, help='Optional JSON overrides of ActivityConfig defaults')
    args = parser.parse_args()
    config = ActivityConfig(**json.loads(args.config.read_text())) if args.config else ActivityConfig()
    ensure_activity_labels(args.motion_file, config)
