import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location("csv_motion_timing", Path(__file__).resolve().parents[1] / "scripts/motion_timing.py")
timing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timing)


class CsvTimingMetadataTest(unittest.TestCase):
    def test_sidecar_supports_30_60_and_fractional_fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "motion.csv"
            for fps in [30., 60., 60000 / 1001]:
                with self.subTest(fps=fps):
                    csv.with_suffix(".fps.json").write_text(json.dumps({"fps": fps}))
                    self.assertEqual(timing.resolve_input_fps(csv), fps)

    def test_old_csv_defaults_to_30_and_explicit_rate_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "motion.csv"
            self.assertEqual(timing.resolve_input_fps(csv), 30)
            csv.with_suffix(".fps.json").write_text(json.dumps({"fps": 60}))
            self.assertEqual(timing.resolve_input_fps(csv, 30), 30)
            self.assertEqual(timing.resolve_input_fps(csv, 60000 / 1001), 60000 / 1001)

    def test_invalid_metadata_does_not_silently_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "motion.csv"
            for fps in [0, -30, float("nan"), float("inf")]:
                csv.with_suffix(".fps.json").write_text(json.dumps({"fps": fps}))
                with self.subTest(fps=fps), self.assertRaises(ValueError):
                    timing.resolve_input_fps(csv)


if __name__ == "__main__":
    unittest.main()
