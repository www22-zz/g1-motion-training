"""CPU checks: python -m unittest tools.bench.test_demo_timing -v"""

from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

import imageio.v3 as iio
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix

from hmr4d.utils.demo_timing import (
    prepare_model_video,
    prediction_at_source_times,
    read_video_timing,
)


def prediction(length):
    params = {"body_pose": torch.zeros(length, 63), "global_orient": torch.zeros(length, 3),
              "transl": torch.arange(length).float()[:, None].expand(-1, 3) / 30,
              "betas": torch.ones(length, 10)}
    return {"smpl_params_global": params, "smpl_params_incam": {k: v.clone() for k, v in params.items()},
            "K_fullimg": torch.eye(3).repeat(length, 1, 1), "net_outputs": {"raw": True}}


def timing(rate, length):
    return {"source": {"fps_num": rate.numerator, "fps_den": rate.denominator,
                       "frame_times": [i / float(rate) for i in range(length)]}}


class MotionTimingTest(unittest.TestCase):
    def test_preserves_elapsed_time_not_endpoint_stretch(self):
        rate = Fraction(60000, 1001)
        result = prediction_at_source_times(prediction(360), timing(rate, 719))
        times = torch.arange(719).float() / float(rate)
        torch.testing.assert_close(result["smpl_params_global"]["transl"][:, 0], times.clamp(max=359 / 30))
        self.assertEqual(result["smpl_params_global"]["body_pose"].shape, (719, 63))
        torch.testing.assert_close(result["smpl_params_global"]["betas"], torch.ones(719, 10))
        self.assertEqual(result["K_fullimg"].shape, (719, 3, 3))
        self.assertEqual((result["fps_num"], result["fps_den"]), (60000, 1001))
        self.assertNotIn("net_outputs", result)

    def test_rotation_uses_short_arc_at_pi_boundary(self):
        pred = prediction(2)
        for group in ("smpl_params_global", "smpl_params_incam"):
            pred[group]["global_orient"][:, 2] = torch.deg2rad(torch.tensor([170., -170.]))
            pred[group]["body_pose"][:, 2] = torch.deg2rad(torch.tensor([170., -170.]))
        result = prediction_at_source_times(pred, timing(Fraction(60), 3))
        expected = torch.diag(torch.tensor([-1., -1., 1.]))
        for group in ("smpl_params_global", "smpl_params_incam"):
            for key in ("global_orient", "body_pose"):
                actual = axis_angle_to_matrix(result[group][key][1, :3])
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(actual.T @ actual, torch.eye(3), atol=1e-6, rtol=1e-6)

    def test_30fps_identity_and_single_frame(self):
        pred = prediction(9)
        pred["smpl_params_global"]["body_pose"] = torch.randn(9, 63)
        result = prediction_at_source_times(pred, timing(Fraction(30), 9))
        for key, value in pred["smpl_params_global"].items():
            torch.testing.assert_close(result["smpl_params_global"][key], value, atol=0, rtol=0)
        result = prediction_at_source_times(prediction(1), timing(Fraction(60), 2))
        self.assertTrue(torch.isfinite(result["smpl_params_global"]["body_pose"]).all())
        torch.testing.assert_close(result["smpl_params_global"]["transl"], torch.zeros(2, 3))

    def test_timestamp_video_resampling_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, model, metadata = (root / name for name in ("source.mp4", "model.mp4", "timing.json"))
            with iio.imopen(source, "w", plugin="pyav") as writer:
                writer.init_video_stream("libx264", fps=Fraction(60000, 1001))
                for i in range(120):
                    writer.write_frame(np.full((32, 32, 3), i, dtype=np.uint8))
            original = source.read_bytes()
            info, changed = prepare_model_video(source, model, metadata)
            self.assertTrue(changed)
            self.assertEqual(info["source"]["frame_count"], 120)
            self.assertEqual(info["inference_frame_count"], 60)
            model_info = read_video_timing(model)
            self.assertEqual((model_info["fps_num"], model_info["fps_den"]), (30, 1))
            source_duration = 120 / (60000 / 1001)
            self.assertLess(abs(model_info["frame_count"] / 30 - source_duration), 1 / 30)
            self.assertEqual(source.read_bytes(), original)
            artifact = root / "poses.pt"
            artifact.touch()
            self.assertFalse(prepare_model_video(source, model, metadata, invalidate_paths=[artifact])[1])
            self.assertTrue(artifact.exists())
            self.assertTrue(prepare_model_video(source, model, metadata, settings={"static_cam": True},
                                               invalidate_paths=[artifact])[1])
            self.assertFalse(artifact.exists())
            with self.assertRaises(ValueError):
                prepare_model_video(source, source, metadata)

    def test_rejects_stale_prediction_length(self):
        info = timing(Fraction(60), 20)
        info["inference_frame_count"] = 10
        with self.assertRaises(ValueError):
            prediction_at_source_times(prediction(20), info)


if __name__ == "__main__":
    unittest.main()
