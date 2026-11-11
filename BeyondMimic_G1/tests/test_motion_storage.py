"""Storage routing checks without starting Isaac Sim or training."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch
import numpy  # Preload before restoring mocked module dictionaries between CLI runs.

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
spec = importlib.util.spec_from_file_location("storage_under_test", SCRIPTS / "motion_storage.py")
storage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(storage)


class StorageTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.models = self.root / "models"
        env = patch.dict(os.environ, {"MOTION_DATA_ROOT": str(self.data), "MOTION_MODELS_ROOT": str(self.models)})
        env.start()
        self.addCleanup(env.stop)

    def test_three_projects_share_action_identity_and_implementation(self):
        for path in [self.data / "walking" / "source.mp4",
                     self.data / "walking" / "gvhmr/hmr4d_results.pt",
                     self.data / "walking" / "gmr/motion.pkl",
                     self.data / "walking" / "gmr/motion.csv",
                     self.data / "walking" / "beyondmimic/motion.npz"]:
            self.assertEqual(storage.motion_name(path), "walking")
        self.assertEqual(storage.motion_name(self.root / "old/tennis/hmr4d_results.pt"), "tennis")
        reference = (SCRIPTS / "motion_storage.py").read_bytes()
        for path in [ROOT.parent / "GVHMR/hmr4d/utils/motion_storage.py",
                     ROOT.parent / "GMR/general_motion_retargeting/utils/motion_storage.py"]:
            if path.exists():
                self.assertEqual(path.read_bytes(), reference)

    def test_archiving_reuses_identical_data_and_rejects_name_collision(self):
        source = self.root / "walking.mp4"
        source.write_bytes(b"original video")
        stored = storage.archive_video(source)
        self.assertEqual(stored, self.data / "walking/source.mp4")
        self.assertEqual(storage.archive_video(source), stored)
        self.assertEqual(storage.archive_video(stored), stored)
        source.write_bytes(b"different video")
        with self.assertRaises(FileExistsError):
            storage.archive_video(source)
        self.assertEqual(stored.read_bytes(), b"original video")
        self.assertEqual(storage.archive_video(source, "walking_002").read_bytes(), b"different video")
        for name in ["..", "../outside", "/absolute", "a\\b"]:
            with self.assertRaises(ValueError):
                storage.archive_video(source, name)

    def test_runs_are_reserved_separately_without_overwriting_models(self):
        source = self.data / "walking/beyondmimic/motion.npz"
        first = storage.new_expert_run(source)
        (first / "best.pt").write_bytes(b"existing model")
        second = storage.new_expert_run(source)
        self.assertEqual(first, self.models / "experts/walking/run_001")
        self.assertEqual(second, self.models / "experts/walking/run_002")
        self.assertEqual((first / "best.pt").read_bytes(), b"existing model")

    def test_default_models_root_without_environment_override(self):
        with patch.dict(os.environ):
            os.environ.pop("MOTION_MODELS_ROOT", None)
            with patch.object(Path, "home", return_value=self.root):
                run = storage.new_expert_run(self.data / "walking/beyondmimic/motion.npz")
        self.assertEqual(run, self.root / "motion_models/experts/walking/run_001")
        self.assertFalse((self.data / "walking/models").exists())

    def parse_entry(self, filename, arguments):
        class StopBeforeSimulation(Exception):
            pass

        captured = []

        class Launcher:
            @staticmethod
            def add_app_launcher_args(parser):
                parser.add_argument("--device", default="cpu")

            def __init__(self, args):
                captured.append(args)
                raise StopBeforeSimulation

        app = ModuleType("isaaclab.app")
        app.AppLauncher = Launcher
        with patch.dict(sys.modules, {"isaaclab": ModuleType("isaaclab"), "isaaclab.app": app}), \
             patch.object(sys, "argv", [filename, *arguments]), \
             patch.object(sys, "path", [str(SCRIPTS), *sys.path]), \
             contextlib.redirect_stdout(io.StringIO()), self.assertRaises(StopBeforeSimulation):
            runpy.run_path(str(SCRIPTS / filename), run_name="__main__")
        return captured[0]

    def test_npz_defaults_to_external_local_save_and_preserves_explicit_paths(self):
        csv = self.data / "walking/gmr/motion.csv"
        csv.parent.mkdir(parents=True)
        csv.touch()
        csv.with_suffix(".fps.json").write_text(json.dumps({"fps": 60000 / 1001}))
        args = self.parse_entry("csv_to_npz.py", ["--input_file", str(csv), "--preview"])
        self.assertEqual(Path(args.local_output), self.data / "walking/beyondmimic/motion.npz")
        self.assertEqual(args.input_fps, 60000 / 1001)
        self.assertEqual(args.output_fps, 50)
        self.assertFalse(args.upload_wandb)
        custom = self.root / "custom.npz"
        args = self.parse_entry("csv_to_npz.py", ["--input_file", str(csv), "--local_output", str(custom)])
        self.assertEqual(Path(args.local_output), custom)

    def test_training_allocates_new_runs_and_resume_keeps_existing_directory(self):
        npz = self.data / "walking/beyondmimic/motion.npz"
        npz.parent.mkdir(parents=True)
        npz.touch()
        args = self.parse_entry("train_local.py", ["--motion_file", str(npz)])
        self.assertEqual(Path(args.log_dir), self.models / "experts/walking/run_001")
        args2 = self.parse_entry("train_local.py", ["--motion_file", str(npz)])
        self.assertEqual(Path(args2.log_dir), self.models / "experts/walking/run_002")
        old = self.root / "legacy_run/last.pt"
        old.parent.mkdir()
        old.touch()
        resumed = self.parse_entry("train_local.py", ["--motion_file", str(npz), "--resume", str(old)])
        self.assertEqual(Path(resumed.log_dir), old.parent)
        custom = self.root / "custom_run"
        args = self.parse_entry("train_local.py", ["--motion_file", str(npz), "--log_dir", str(custom)])
        self.assertEqual(Path(args.log_dir), custom)


if __name__ == "__main__":
    unittest.main()
