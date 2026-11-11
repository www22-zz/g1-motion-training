import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.batch_gmr_pkl_to_csv import convert_file


def make_motion(frames, fps):
    position = np.zeros((frames, 3))
    position[:, 0] = np.arange(frames) / fps
    return {"fps": fps, "root_pos": position,
            "root_rot": np.tile([0., 0., 0., 1.], (frames, 1)), "dof_pos": np.zeros((frames, 29))}


class CsvExportTimingTest(unittest.TestCase):
    def write_motion(self, root, data, name="motion"):
        path = root / (name + ".pkl")
        with path.open("wb") as f:
            pickle.dump(data, f)
        return path

    def test_default_preserves_each_rate_and_every_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fps, count in [(30., 60), (60000 / 1001, 719), (60., 120)]:
                with self.subTest(fps=fps):
                    motion = make_motion(count, fps)
                    source = self.write_motion(root, motion, str(fps))
                    csv, metadata = convert_file(source, root / "csv")
                    actual = np.loadtxt(csv, delimiter=",", ndmin=2)
                    expected = np.column_stack((motion["root_pos"], motion["root_rot"], motion["dof_pos"])).astype(np.float32)
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(metadata["fps"], fps)
                    self.assertEqual(metadata["frame_count"], count)
                    self.assertEqual(json.loads(csv.with_suffix(".fps.json").read_text()), metadata)

    def test_explicit_downsample_uses_time_and_preserves_speed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_fps = 60000 / 1001
            source = self.write_motion(root, make_motion(719, source_fps))
            csv, meta = convert_file(source, root / "csv", target_fps=30)
            values = np.loadtxt(csv, delimiter=",")
            self.assertEqual(values.shape, (360, 36))
            self.assertEqual(meta["fps"], 30)
            np.testing.assert_allclose(values[:, 0], np.arange(360) / 30, atol=1e-6)
            self.assertLess(abs(meta["duration_seconds"] - 719 / source_fps), 1 / 30)

    def test_upsample_rotations_follow_short_arc(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion = make_motion(2, 30)
            motion["root_rot"] = Rotation.from_euler("z", [170., -170.], degrees=True).as_quat()
            source = self.write_motion(root, motion)
            csv, meta = convert_file(source, root / "csv", target_fps=60)
            values = np.loadtxt(csv, delimiter=",")
            self.assertEqual((meta["fps"], len(values)), (60, 4))
            np.testing.assert_allclose(Rotation.from_quat(values[1, 3:7]).as_matrix(), np.diag([-1, -1, 1]), atol=1e-6)
            self.assertAlmostEqual(values[-1, 0], 1 / 30)

    def test_legacy_fallback_and_single_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion = make_motion(1, 30)
            motion.pop("fps")
            source = self.write_motion(root, motion)
            csv, meta = convert_file(source, root / "csv")
            self.assertEqual(meta["fps"], 30)
            self.assertEqual(np.loadtxt(csv, delimiter=",", ndmin=2).shape, (1, 36))
            csv, meta = convert_file(source, root / "csv", target_fps=60)
            self.assertEqual(meta["frame_count"], 2)

    def test_invalid_rate_or_motion_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.write_motion(root, make_motion(2, 30))
            for rate in [0, -30, float("nan"), float("inf")]:
                with self.subTest(rate=rate), self.assertRaises(ValueError):
                    convert_file(source, root / "csv", target_fps=rate)
            motion = make_motion(2, 30)
            motion["root_rot"][:] = 0
            source = self.write_motion(root, motion)
            with self.assertRaises(ValueError):
                convert_file(source, root / "csv")

    def test_smoothed_reference_retains_transition_windows_for_c2_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            motion = make_motion(40, 30)
            motion['transition_smoothing'] = {'accepted': True, 'windows': [{'frames_inclusive': [3, 25]}]}
            source = self.write_motion(root, motion)
            csv, meta = convert_file(source, root/'csv')
            self.assertEqual(meta['recommended_interpolation'], 'c2')
            self.assertEqual(meta['transition_smoothing']['windows'][0]['frames_inclusive'], [3, 25])
            with self.assertRaisesRegex(ValueError, 'preserve fps'):
                convert_file(source, root/'resampled', target_fps=60)


if __name__ == "__main__":
    unittest.main()
