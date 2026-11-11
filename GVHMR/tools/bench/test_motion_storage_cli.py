"""Exercise actual demo configuration and caching with tiny CPU-only videos."""
from fractions import Fraction
import os
from pathlib import Path
import sys
import tempfile
import unittest
import io
from contextlib import redirect_stderr
from unittest.mock import patch

import imageio.v3 as iio
import numpy as np

from tools.demo.demo import parse_args_to_cfg


class DemoStorageTest(unittest.TestCase):
    def test_pose_refinement_requires_dense_feet_and_static_flat_scene(self):
        for flags in ([], ['-s'], ['-s', '--flat_ground', '--foot_observations', 'ankles']):
            with patch.object(sys, 'argv', ['demo.py', '--ground_refinement', 'contact_pose', *flags]), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                parse_args_to_cfg()
            self.assertEqual(error.exception.code, 2)

    @unittest.skipUnless(Path('inputs/checkpoints/vitpose/vitpose-h-wholebody.pth').is_file(), 'Wholebody asset required')
    def test_switching_c_to_b_preserves_existing_prediction(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source.mp4'
            with iio.imopen(source, 'w', plugin='pyav') as writer:
                writer.init_video_stream('libx264', fps=30)
                for _ in range(4): writer.write_frame(np.zeros((32,32,3),dtype=np.uint8))
            base=['demo.py','--video',str(source),'--output_root',str(root/'outputs'),'-s','--flat_ground','--ground_refinement']
            with patch.object(sys,'argv',base+['contact_pose']): cfg=parse_args_to_cfg()
            metadata=Path(cfg.paths.video_timing).read_bytes()
            recipe=json.loads(metadata)['signature']['settings']['ground_refinement']
            self.assertEqual(recipe['mode'],'contact_pose')
            self.assertIn('body_model_sha256',recipe)
            Path(cfg.paths.hmr4d_results).write_bytes(b'preserved C')
            with patch.object(sys,'argv',base+['contact']),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                parse_args_to_cfg()
            self.assertEqual(Path(cfg.paths.hmr4d_results).read_bytes(),b'preserved C')
            self.assertEqual(Path(cfg.paths.video_timing).read_bytes(),metadata)

    def test_contact_mode_requires_explicit_static_and_flat_scene(self):
        for flags in ([], ['-s'], ['--flat_ground']):
            with patch.object(sys, 'argv', ['demo.py', '--ground_refinement', 'contact', *flags]), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                parse_args_to_cfg()
            self.assertEqual(error.exception.code, 2)

    def test_refinement_cannot_replace_existing_legacy_prediction(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'source.mp4'
            with iio.imopen(source, 'w', plugin='pyav') as writer:
                writer.init_video_stream('libx264', fps=30)
                for _ in range(4): writer.write_frame(np.zeros((32, 32, 3), dtype=np.uint8))
            base = ['demo.py', '--video', str(source), '--output_root', str(root/'outputs'), '-s']
            with patch.object(sys, 'argv', base): cfg = parse_args_to_cfg()
            Path(cfg.paths.hmr4d_results).write_bytes(b'preserved checkpoint')
            with patch.object(sys, 'argv', [*base, '--flat_ground', '--ground_refinement', 'contact',
                                           '--foot_observations', 'ankles']), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                parse_args_to_cfg()
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(Path(cfg.paths.hmr4d_results).read_bytes(), b'preserved checkpoint')

    def test_legacy_command_cannot_overwrite_a_refined_prediction(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);source = root/'source.mp4'
            with iio.imopen(source, 'w', plugin='pyav') as writer:
                writer.init_video_stream('libx264', fps=30)
                for _ in range(4): writer.write_frame(np.zeros((32, 32, 3), dtype=np.uint8))
            base = ['demo.py', '--video', str(source), '--output_root', str(root/'outputs'), '-s']
            with patch.object(sys, 'argv', [*base, '--flat_ground', '--ground_refinement', 'contact',
                                           '--foot_observations', 'ankles']): cfg = parse_args_to_cfg()
            Path(cfg.paths.hmr4d_results).write_bytes(b'preserved refined result')
            metadata = Path(cfg.paths.video_timing).read_bytes()
            with patch.object(sys, 'argv', base), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args_to_cfg()
            self.assertEqual(Path(cfg.paths.hmr4d_results).read_bytes(), b'preserved refined result')
            self.assertEqual(Path(cfg.paths.video_timing).read_bytes(), metadata)

    def test_default_source_rate_and_explicit_output_override(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "walking.mp4"
            data = root / "data"
            with iio.imopen(source, "w", plugin="pyav") as writer:
                writer.init_video_stream("libx264", fps=Fraction(60000, 1001))
                for _ in range(7):
                    writer.write_frame(np.zeros((32, 32, 3), dtype=np.uint8))
            with patch.dict(os.environ, {"MOTION_DATA_ROOT": str(data)}):
                with patch.object(sys, "argv", ["demo.py", "--video", str(source), "-s"]):
                    cfg = parse_args_to_cfg()
                self.assertEqual(Path(cfg.output_dir), data / "walking/gvhmr")
                self.assertEqual(cfg.inference_mode, "source")
                self.assertAlmostEqual(cfg.inference_fps, 60000 / 1001)
                archived = data / "walking/source.mp4"
                self.assertEqual(source.read_bytes(), archived.read_bytes())
                self.assertEqual(Path(cfg.source_video_path), archived)
                self.assertEqual(Path(cfg.video_path).read_bytes(), archived.read_bytes())
                with patch.object(sys, "argv", ["demo.py", "--video", str(archived), "-s"]):
                    cfg = parse_args_to_cfg()
                self.assertEqual(Path(cfg.output_dir), data / "walking/gvhmr")
                custom = root / "custom"
                with patch.object(sys, "argv", ["demo.py", "--video", str(source), "--output_root", str(custom),
                                                "--inference_fps", "30", "-s"]):
                    cfg = parse_args_to_cfg()
                self.assertEqual(Path(cfg.output_dir), custom / "walking")
                self.assertEqual(cfg.inference_fps, 30)
                self.assertEqual(Path(cfg.source_video_path), source)


if __name__ == "__main__":
    unittest.main()
