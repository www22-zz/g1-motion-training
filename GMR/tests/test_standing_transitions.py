import contextlib
import hashlib
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from general_motion_retargeting.params import ROBOT_XML_DICT
from general_motion_retargeting.utils.standing_transitions import (
    FootGeometry, add_standing_transitions, g1_standing_pose,
)
from scripts.add_standing_transitions import main
from scripts.batch_gmr_pkl_to_csv import convert_file


class StandingTransitionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mj.MjModel.from_xml_path(str(ROBOT_XML_DICT["unitree_g1"]))
        cls.standing = g1_standing_pose(cls.model)

    def motion(self, fps=30., frames=12, dtype=np.float64):
        joints = np.tile(self.standing, (frames, 1))
        # Endpoints move, have nonzero knee velocity, and cross the yaw +/-pi boundary.
        joints[:, 3] += np.linspace(0, .03, frames)
        position = np.zeros((frames, 3))
        position[:, 0] = np.arange(frames) * .01
        rotation = Rotation.from_euler("z", np.linspace(175, 185, frames), degrees=True).as_quat()
        geometry = FootGeometry(self.model)
        for i in range(frames):
            h, _ = geometry.evaluate(position[i], rotation[i], joints[i])
            position[i, 2] += .002 - h.min()
        return {"fps": fps, "root_pos": position.astype(dtype), "root_rot": rotation.astype(dtype),
                "dof_pos": joints.astype(dtype), "local_body_pos": np.zeros((frames, 2, 3)),
                "motion_name": "synthetic", "robot": "unitree_g1"}

    def test_preserves_original_and_grounded_standing_at_multiple_rates(self):
        for fps in (30., 60., 60000 / 1001):
            for dtype in (np.float32, np.float64):
                with self.subTest(fps=fps, dtype=dtype):
                    source = self.motion(fps=fps, dtype=dtype)
                    original = pickle.dumps(source)
                    out, report = add_standing_transitions(source, self.model, self.standing)
                    offset, end = report["original_frame_range_zero_based"]
                    added = round(1.5 * fps) + round(.5 * fps)
                    self.assertEqual((offset, end, report["new_frames"]),
                                     (added, added + 11, 12 + 2 * added))
                    for key in ("root_pos", "root_rot", "dof_pos"):
                        self.assertEqual(out[key].dtype, source[key].dtype)
                        np.testing.assert_array_equal(out[key][offset:end+1], source[key])
                    self.assertEqual(pickle.dumps(source), original)
                    self.assertIsNone(out["local_body_pos"])
                    np.testing.assert_allclose(np.linalg.norm(out["root_rot"], axis=1), 1, atol=1e-6)
                    geometry = FootGeometry(self.model)
                    for i in (0, len(out["root_pos"]) - 1):
                        heights, _ = geometry.evaluate(out["root_pos"][i], out["root_rot"][i], out["dof_pos"][i])
                        np.testing.assert_allclose(heights, .001, atol=1e-6)
                        np.testing.assert_allclose(out["dof_pos"][i], self.standing, atol=1e-7)
                    for part in report["segments"]:
                        self.assertGreaterEqual(min(part["minimum_foot_clearance_m"]), -1e-6)

    def test_yaw_short_arc_and_original_quaternion_sign_are_preserved(self):
        source = self.motion()
        source["root_rot"][::2] *= -1
        out, report = add_standing_transitions(source, self.model, self.standing)
        rotations = Rotation.from_quat(out["root_rot"])
        self.assertLess((rotations[:-1].inv() * rotations[1:]).magnitude().max(), .1)
        a, b = report["original_frame_range_zero_based"]
        np.testing.assert_array_equal(out["root_rot"][a:b+1], source["root_rot"])

    def test_custom_pose_durations_zero_hold_and_single_frame(self):
        stance = g1_standing_pose(self.model, {"left_elbow_joint": .45, "right_elbow_joint": .45})
        out, report = add_standing_transitions(self.motion(frames=1), self.model, stance,
                                               entry_seconds=.4, exit_seconds=.8, hold_seconds=0)
        self.assertEqual(report["new_frames"], 12 + 1 + 24)
        self.assertEqual(report["original_frame_range_zero_based"], [12, 12])
        self.assertIsNone(report["transition_seconds_each"])
        np.testing.assert_allclose(out["dof_pos"][[0, -1]], np.tile(stance, (2, 1)))

    def test_bad_data_and_repeated_padding_are_rejected(self):
        for key, value in (("fps", 0), ("fps", float("nan")), ("quaternion_order", "wxyz"),
                           ("standing_transitions", {})):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                source = self.motion()
                source[key] = value
                add_standing_transitions(source, self.model, self.standing)
        for key in ("root_rot", "dof_pos"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                source = self.motion()
                source[key][0, 0] = float("nan")
                add_standing_transitions(source, self.model, self.standing)
        source = self.motion()
        source["root_pos"][0, 2] -= .1
        with self.assertRaisesRegex(ValueError, "endpoint penetrates"):
            add_standing_transitions(source, self.model, self.standing)
        source = self.motion()
        source["root_vel"] = np.zeros((12, 3))
        with self.assertRaisesRegex(ValueError, "frame-aligned"):
            add_standing_transitions(source, self.model, self.standing)

    def test_limits_and_interpolation_overshoot_are_rejected(self):
        with self.assertRaises(ValueError):
            g1_standing_pose(self.model, {"not_a_joint": 0})
        with self.assertRaisesRegex(ValueError, "Joint limit"):
            g1_standing_pose(self.model, {"left_knee_joint": 20})
        source = self.motion(frames=3)
        source["dof_pos"][1:, 16] = -.5
        with self.assertRaisesRegex(ValueError, "Joint limit"):
            add_standing_transitions(source, self.model, self.standing, transition_seconds=3.)
        for options in ({"transition_seconds": 0}, {"hold_seconds": -1}, {"entry_seconds": .001},
                        {"max_lift_m": float("nan")}, {"clearance_m": -.1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                add_standing_transitions(self.motion(), self.model, self.standing, **options)

    def test_analytic_collision_support_for_rotated_cylinder_box_capsule_ellipsoid(self):
        for kind, size, half_height in (("cylinder", ".1 .2", np.sqrt(.025)),
                                        ("box", ".1 .1 .2", .3 / np.sqrt(2)),
                                        ("capsule", ".1 .2", .1 + .2 / np.sqrt(2)),
                                        ("ellipsoid", ".1 .1 .2", np.sqrt(.025))):
            xml = f'''<mujoco><worldbody><body><freejoint/>
              <body name="left" pos="0 .3 0"><geom type="{kind}" size="{size}" euler="0 45 0"/></body>
              <body name="right" pos="0 -.3 0"><geom type="{kind}" size="{size}" euler="0 45 0"/></body>
              </body></worldbody></mujoco>'''
            model = mj.MjModel.from_xml_string(xml)
            heights, _ = FootGeometry(model, ("left", "right")).evaluate(
                np.array([0, 0, 1]), np.array([0, 0, 0, 1.]), np.zeros(0))
            # A cylinder's vertical extent is (r+h)/sqrt(2), unlike an ellipsoid.
            expected = .3 / np.sqrt(2) if kind == "cylinder" else half_height
            np.testing.assert_allclose(heights, 1 - expected, atol=1e-12)

    def test_cli_new_directory_hashes_no_overwrite_and_csv_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "original.pkl"
            source.write_bytes(pickle.dumps(self.motion()))
            original = source.read_bytes()
            output = root / "standing"
            pose = root / "pose.json"
            pose.write_text(json.dumps({"left_elbow_joint": .4}))
            command = ["--motion_file", str(source), "--output", str(output), "--standing_pose", str(pose)]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(command), 0)
                self.assertEqual(main(command), 2)
            self.assertEqual(source.read_bytes(), original)
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(report["source_sha256"], hashlib.sha256(original).hexdigest())
            self.assertEqual(report["output_sha256"], hashlib.sha256((output / "motion.pkl").read_bytes()).hexdigest())
            out = pickle.loads((output / "motion.pkl").read_bytes())
            self.assertEqual(out["standing_transitions"]["source_sha256"], report["source_sha256"])
            csv, metadata = convert_file(output / "motion.pkl", root / "csv")
            self.assertEqual(metadata["frame_count"], len(out["root_pos"]))
            self.assertEqual(np.loadtxt(csv, delimiter=",").shape, (report["new_frames"], 36))


if __name__ == "__main__":
    unittest.main()
