from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

import imageio.v3 as iio
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_rotation_6d, rotation_6d_to_matrix, matrix_to_axis_angle

from hmr4d.utils.demo_timing import prepare_model_video, prediction_at_source_times
from hmr4d.model.gvhmr.utils.timebase import reference_step, camera_at_reference_rate
from hmr4d.network.base_arch.embeddings.rotary_embedding import ROPE
from hmr4d.network.gvhmr.relative_transformer import NetworkEncoderRoPE
from hmr4d.utils.geo.hmr_global import rollout_local_transl_vel


class SourceRateInferenceTest(unittest.TestCase):
    def test_source_video_is_byte_identical_and_every_frame_is_exported(self):
        for fps in (Fraction(30), Fraction(60000, 1001)):
            with self.subTest(fps=fps), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, model, metadata = (root / n for n in ("source.mp4", "input.mp4", "timing.json"))
                with iio.imopen(source, "w", plugin="pyav") as writer:
                    writer.init_video_stream("libx264", fps=fps)
                    for i in range(7):
                        writer.write_frame(np.full((32, 32, 3), i * 20, dtype=np.uint8))
                timing, changed = prepare_model_video(source, model, metadata, inference_mode="source")
                self.assertTrue(changed)
                self.assertEqual(source.read_bytes(), model.read_bytes())
                self.assertEqual(timing["inference_frame_count"], 7)
                self.assertEqual(timing["inference_fps"], float(fps))
                params = {"body_pose": torch.randn(7, 63), "global_orient": torch.randn(7, 3),
                          "transl": torch.randn(7, 3), "betas": torch.randn(7, 10)}
                pred = {"smpl_params_global": params, "smpl_params_incam": params,
                        "K_fullimg": torch.eye(3).repeat(7, 1, 1)}
                exported = prediction_at_source_times(pred, timing)
                for group in ("smpl_params_global", "smpl_params_incam"):
                    for key, value in params.items():
                        self.assertTrue(torch.equal(exported[group][key], value))
                self.assertEqual(exported["pose_sampling"], "per_source_frame_prediction")
                self.assertFalse(prepare_model_video(source, model, metadata, inference_mode="source")[1])

    def test_camera_rotation_uses_reference_interval(self):
        angle = torch.tensor([[0., 0., np.pi / 120]])  # 1.5 degrees per 60 Hz frame.
        encoded = matrix_to_rotation_6d(axis_angle_to_matrix(angle))
        scaled = camera_at_reference_rate(encoded, 60)
        torch.testing.assert_close(matrix_to_axis_angle(rotation_6d_to_matrix(scaled)), angle * 2)
        self.assertIs(camera_at_reference_rate(encoded, 30), encoded)

    def test_reference_displacements_integrate_at_same_physical_speed(self):
        endings = []
        for fps in (30, 60):
            displacement = torch.zeros(fps + 1, 3)
            displacement[:, 0] = (1 / 30) * reference_step(fps)
            trajectory = rollout_local_transl_vel(displacement, torch.zeros_like(displacement))
            endings.append(trajectory[-1])
        torch.testing.assert_close(endings[0], torch.tensor([1., 0., 0.]))
        torch.testing.assert_close(endings[0], endings[1])
        for rate in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                reference_step(rate)

    def test_rotary_positions_match_at_equal_physical_times(self):
        rope = ROPE(8)
        x30 = torch.ones(1, 2, 4, 8)
        x60 = torch.ones(1, 2, 8, 8)
        torch.testing.assert_close(rope.rotate_queries_or_keys(x30),
                                   rope.rotate_queries_or_keys(x60, position_scale=.5)[:, :, ::2])

    def test_temporal_network_receives_and_predicts_all_frames(self):
        network = NetworkEncoderRoPE(latent_dim=32, num_layers=2, num_heads=4, imgseq_dim=16,
                                     max_len=4, dropout=0).eval()
        inputs = dict(length=torch.tensor([10]), obs=torch.ones(1, 10, 17, 3),
                      f_cliffcam=torch.zeros(1, 10, 3), f_cam_angvel=torch.zeros(1, 10, 6),
                      f_imgseq=torch.zeros(1, 10, 16))
        seen = []
        handle = network.blocks[0].attn.register_forward_pre_hook(lambda module, args: seen.append(args[0].shape[1]))
        with torch.no_grad():
            native = network(**inputs, time_scale=.5)
            baseline = network(**inputs)
            explicit_baseline = network(**inputs, time_scale=1)
        handle.remove()
        self.assertEqual(native["pred_x"].shape, (1, 10, 151))
        self.assertEqual(seen, [10, 10, 10])
        for key in baseline:
            self.assertTrue(torch.equal(baseline[key], explicit_baseline[key]))


if __name__ == "__main__":
    unittest.main()
