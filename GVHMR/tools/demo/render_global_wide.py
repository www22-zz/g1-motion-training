"""Render existing predictions with a wider camera; never run inference."""
from pathlib import Path
import sys

# Match demo.py's imports when invoked directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.demo import demo

original_camera = demo.get_global_cameras_static


def wide_camera(verts, **kwargs):
    low = verts.amin(dim=(0, 1))
    high = verts.amax(dim=(0, 1))
    # Include vertical motion as well as horizontal travel in the framing.
    kwargs['beta'] = max(6.0, float((high - low).max()) * 3.0)
    kwargs['target_center_height'] = float((low[1] + high[1]) / 2)
    return original_camera(verts, **kwargs)


if __name__ == '__main__':
    cfg = demo.parse_args_to_cfg()
    if not Path(cfg.paths.hmr4d_results).is_file():
        raise FileNotFoundError('Existing hmr4d_results.pt is required; extract motion first.')
    cfg.paths.global_video = str(Path(cfg.paths.global_video).with_name('2_global_wide.mp4'))
    demo.get_global_cameras_static = wide_camera
    demo.render_global(cfg)
    print(f'Wide preview: {cfg.paths.global_video}')
