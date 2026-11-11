"""Regression check for the bundled YOLO checkpoint with weights-only loading."""

import io
import pickle
import unittest

import torch
from ultralytics.nn.tasks import DetectionModel

from hmr4d import PROJ_ROOT
from hmr4d.utils.preproc.tracker import Tracker


class UnapprovedPayload:
    pass


@unittest.skipUnless(hasattr(torch.serialization, "safe_globals"), "Requires PyTorch safe_globals")
@unittest.skipUnless((PROJ_ROOT / "inputs/checkpoints/yolo/yolov8x.pt").exists(), "Requires local YOLO weights")
class TrackerCheckpointTest(unittest.TestCase):
    def test_loads_real_checkpoint_without_leaving_globals_enabled(self):
        before = set(torch.serialization.get_safe_globals())
        tracker = Tracker()
        self.assertIsInstance(tracker.yolo.model, DetectionModel)
        self.assertEqual(set(torch.serialization.get_safe_globals()), before)
        payload = io.BytesIO()
        torch.save(UnapprovedPayload(), payload)
        payload.seek(0)
        with self.assertRaises(pickle.UnpicklingError):
            torch.load(payload, weights_only=True)


if __name__ == "__main__":
    unittest.main()
