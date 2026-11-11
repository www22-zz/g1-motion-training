import contextlib
import io
import os
import pathlib
import pickle
import runpy
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import general_motion_retargeting as gmr
from general_motion_retargeting.utils import smpl
from general_motion_retargeting.utils import auto_grounding


def motion(frames=120, fps=60.):
    times = torch.arange(frames, dtype=torch.float64) / fps
    joints = torch.zeros(frames, 2, 3, dtype=torch.float64)
    joints[:, :, 0] = times[:, None]  # 1 metre per second along x.
    data = {"pose_body": np.zeros((frames, 63)), "mocap_frame_rate": torch.tensor(fps, dtype=torch.float64)}
    model = SimpleNamespace(parents=np.array([-1, 0]))
    output = SimpleNamespace(global_orient=torch.zeros(frames, 3), full_pose=torch.zeros(frames, 6), joints=joints)
    return data, model, output


class GvhmrTimingTest(unittest.TestCase):
    def test_loader_fps_metadata_and_legacy_fallback(self):
        params = {"body_pose": torch.zeros(2, 63), "betas": torch.zeros(2, 10),
                  "global_orient": torch.zeros(2, 3), "transl": torch.zeros(2, 3)}
        for metadata, expected in [({}, 30.), ({"fps": 60.}, 60.),
                                   ({"fps": 30., "fps_num": 60000, "fps_den": 1001}, 60000 / 1001)]:
            with self.subTest(metadata=metadata), tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "motion.pt"
                torch.save({"smpl_params_global": params, **metadata}, path)
                with patch.object(smpl.smplx, "create", return_value=lambda **kwargs: None):
                    data, _, _, _ = smpl.load_gvhmr_pred_file(path, tmp)
                self.assertAlmostEqual(data["mocap_frame_rate"].item(), expected, places=10)

    def test_invalid_rates_rejected(self):
        for metadata in [{"fps": 0}, {"fps": -30}, {"fps": float("nan")}, {"fps": float("inf")},
                         {"fps_num": 60000, "fps_den": 0}, {"fps_num": 60000}]:
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                smpl._gvhmr_frame_rate(metadata)
        with self.assertRaises(ValueError):
            smpl.get_gvhmr_data_offline_fast(*motion(), tgt_fps=0)

    def test_preserves_fractional_source_rate_and_all_frames(self):
        fps = 60000 / 1001
        frames, rate = smpl.get_gvhmr_data_offline_fast(*motion(719, fps))
        self.assertEqual(len(frames), 719)
        self.assertEqual(rate, fps)
        self.assertAlmostEqual(frames[-1]["pelvis"][0][0], 718 / fps)
        self.assertAlmostEqual(len(frames) / rate, 719 / fps)

    def test_non_integer_downsampling_preserves_velocity_and_duration(self):
        source_fps = 60000 / 1001
        frames, fps = smpl.get_gvhmr_data_offline_fast(*motion(719, source_fps), tgt_fps=30)
        self.assertEqual(len(frames), 360)
        self.assertEqual(fps, 30)
        self.assertLess(abs(len(frames) / fps - 719 / source_fps), 1 / fps)
        np.testing.assert_allclose([f["pelvis"][0][0] for f in frames], np.arange(360) / 30)

    def test_upsampling_and_shortest_rotation(self):
        data, model, output = motion(2, 30)
        output.global_orient[:, 2] = torch.deg2rad(torch.tensor([170., -170.]))
        frames, fps = smpl.get_gvhmr_data_offline_fast(data, model, output, tgt_fps=60)
        self.assertEqual((len(frames), fps), (4, 60))
        # Remove the existing Y-up -> Z-up coordinate correction before checking.
        correction = Rotation.from_matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        midpoint = correction.inv() * Rotation.from_quat(frames[1]["pelvis"][1], scalar_first=True)
        np.testing.assert_allclose(midpoint.as_matrix(), np.diag([-1, -1, 1]), atol=1e-6)
        self.assertAlmostEqual(frames[-1]["pelvis"][0][0], 1 / 30)  # Hold the final sample.

    def test_single_frame_motion(self):
        for target in [None, 30, 120]:
            frames, fps = smpl.get_gvhmr_data_offline_fast(*motion(1, 60), tgt_fps=target)
            self.assertEqual(len(frames), 2 if target == 120 else 1)
            self.assertEqual(fps, 60 if target is None else target)

    def test_cli_saves_first_frame_and_actual_fps(self):
        data, model, output = motion(3, 60000 / 1001)
        steps, viewer_rates, closes = [], [], []

        class Retarget:
            def __init__(self, **kwargs):
                self.scaled_human_data = {}

            def retarget(self, frame):
                return np.r_[frame["pelvis"][0], [1., 0., 0., 0.], np.zeros(29)]

            def initialize_root_pose(self, frame):
                return True

        class Viewer:
            def __init__(self, **kwargs):
                viewer_rates.append(kwargs["motion_fps"])

            def step(self, **kwargs):
                steps.append(kwargs["root_pos"].copy())

            def close(self):
                closes.append(True)

        script = pathlib.Path(__file__).resolve().parents[1] / "scripts/gvhmr_to_robot.py"
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "out.pkl"
            prediction_file = pathlib.Path(tmp) / "dummy.pt"
            prediction_file.touch()
            argv = [str(script), "--gvhmr_pred_file", str(prediction_file), "--save_path", str(path)]
            with patch.object(sys, "argv", argv), patch.object(gmr, "GeneralMotionRetargeting", Retarget), \
                 patch.object(gmr, "RobotMotionViewer", Viewer), \
                 patch.object(smpl, "load_gvhmr_pred_file", return_value=(data, model, output, 1.7)), \
                 contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(script), run_name="__main__")
            with path.open("rb") as f:
                saved = pickle.load(f)
            before_interrupt = path.read_bytes()
            with patch.object(sys, "argv", argv), patch.object(gmr, "GeneralMotionRetargeting", Retarget), \
                 patch.object(gmr, "RobotMotionViewer", Viewer), \
                 patch.object(Viewer, "step", side_effect=KeyboardInterrupt), \
                 patch.object(smpl, "load_gvhmr_pred_file", return_value=(data, model, output, 1.7)), \
                 contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(script), run_name="__main__")
            self.assertEqual(path.read_bytes(), before_interrupt)
            # Omitting --save_path now stores a complete motion in the external data root.
            data_root = pathlib.Path(tmp) / "motion_data"
            auto_argv = [str(script), "--gvhmr_pred_file", str(prediction_file), "--motion_name", "walking", "--headless"]
            with patch.dict(os.environ, {"MOTION_DATA_ROOT": str(data_root)}), \
                 patch.object(sys, "argv", auto_argv), patch.object(gmr, "GeneralMotionRetargeting", Retarget), \
                 patch.object(gmr, "RobotMotionViewer", side_effect=AssertionError("Headless mode opened a viewer")), \
                 patch.object(smpl, "load_gvhmr_pred_file", return_value=(data, model, output, 1.7)), \
                 contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(script), run_name="__main__")
            with (data_root / "walking/gmr/motion.pkl").open("rb") as f:
                automatic = pickle.load(f)
            np.testing.assert_array_equal(automatic["dof_pos"], saved["dof_pos"])
            self.assertEqual(automatic["motion_name"], "walking")
        self.assertEqual(saved["root_pos"].shape, (3, 3))
        self.assertEqual(saved["dof_pos"].shape, (3, 29))
        np.testing.assert_array_equal(saved["root_pos"][0], [0., 0., 0.])
        self.assertEqual(saved["fps"], 60000 / 1001)
        self.assertEqual(viewer_rates, [saved["fps"]] * 2)
        self.assertEqual(len(steps), 3)
        self.assertEqual(closes, [True, True])

    def test_default_repairs_before_preview_and_required_failure_preserves_export(self):
        data, model, output = motion(3, 30.)
        shown = []

        class Retarget:
            def __init__(self, **kwargs):
                pass

            def initialize_root_pose(self, frame):
                return True

            def retarget(self, frame):
                return np.r_[frame['pelvis'][0], [1., 0., 0., 0.], np.zeros(29)]

        class Viewer:
            def __init__(self, **kwargs):
                pass

            def step(self, **kwargs):
                shown.append(kwargs['root_pos'].copy())

            def close(self):
                pass

        def corrected(raw, model, source, **kwargs):
            self.assertEqual(kwargs['mode'], 'auto')
            out = dict(raw, root_pos=raw['root_pos'] + [0., 0., .123])
            return out, {'accepted': True, 'status': 'applied'}, {}

        script = pathlib.Path(__file__).resolve().parents[1] / 'scripts/gvhmr_to_robot.py'
        with tempfile.TemporaryDirectory() as tmp:
            target, source = pathlib.Path(tmp)/'motion.pkl', pathlib.Path(tmp)/'source.pt'
            source.touch()
            argv = [str(script), '--gvhmr_pred_file', str(source), '--save_path', str(target)]
            with patch.object(sys, 'argv', argv), patch.object(gmr, 'GeneralMotionRetargeting', Retarget), \
                 patch.object(gmr, 'RobotMotionViewer', Viewer), \
                 patch.object(smpl, 'load_gvhmr_pred_file', return_value=(data, model, output, 1.7)), \
                 patch.object(auto_grounding, 'auto_ground_motion', side_effect=corrected), \
                 contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(script), run_name='__main__')
            saved = pickle.loads(target.read_bytes())
            np.testing.assert_array_equal(np.asarray(shown), saved['root_pos'])
            np.testing.assert_allclose(saved['root_pos'][:, 2], .123)
            raw = pickle.loads(target.with_suffix('.raw.pkl').read_bytes())
            np.testing.assert_array_equal(raw['root_pos'][:, 2], 0.)
            before = target.read_bytes()
            with patch.object(sys, 'argv', argv + ['--grounding', 'required']), \
                 patch.object(gmr, 'GeneralMotionRetargeting', Retarget), \
                 patch.object(gmr, 'RobotMotionViewer', side_effect=AssertionError('Unexpected preview')), \
                 patch.object(smpl, 'load_gvhmr_pred_file', return_value=(data, model, output, 1.7)), \
                 patch.object(auto_grounding, 'auto_ground_motion', return_value=(raw,
                     {'accepted': False, 'status': 'skipped', 'reason': 'no_evidence'}, {})), \
                 contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as error:
                runpy.run_path(str(script), run_name='__main__')
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(target.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
