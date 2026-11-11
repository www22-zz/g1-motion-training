import unittest
from unittest.mock import Mock

import mink
import mujoco
import numpy as np

from general_motion_retargeting import GeneralMotionRetargeting


class RootInitializationTest(unittest.TestCase):
    def make_retargeter(self, free=True):
        root_joint = "<freejoint/>" if free else ""
        model = mujoco.MjModel.from_xml_string(f"""
            <mujoco><worldbody><body name="pelvis">{root_joint}
            <geom type="sphere" size="0.1"/>
            <body name="arm" pos="0 0 0.2"><joint name="arm_joint"/>
            <geom type="sphere" size="0.05"/></body>
            </body></worldbody></mujoco>""")
        retargeter = object.__new__(GeneralMotionRetargeting)
        retargeter.model = model
        retargeter.configuration = mink.Configuration(model)
        retargeter.robot_root_name = "pelvis"
        retargeter.human_root_name = "pelvis"
        return retargeter

    def test_initializes_free_root_without_changing_articulated_joints(self):
        retargeter = self.make_retargeter()
        before = retargeter.configuration.data.qpos.copy()
        before[-1] = 0.35
        retargeter.configuration.update(before)
        position = np.array([1., 2., 0.9])
        quaternion = np.array([0.5, 0., 0., np.sqrt(3) / 2])  # 120 degrees around z, wxyz.
        retargeter.scaled_human_data = {"pelvis": [position, quaternion]}
        retargeter.update_targets = Mock()
        frame = {"pelvis": [position, quaternion]}
        self.assertTrue(retargeter.initialize_root_pose(frame))
        retargeter.update_targets.assert_called_once_with(frame)
        np.testing.assert_allclose(retargeter.configuration.data.qpos[:3], position)
        np.testing.assert_allclose(retargeter.configuration.data.qpos[3:7], quaternion)
        self.assertEqual(retargeter.configuration.data.qpos[-1], 0.35)

    def test_fixed_base_is_unchanged(self):
        retargeter = self.make_retargeter(free=False)
        retargeter.update_targets = Mock()
        before = retargeter.configuration.data.qpos.copy()
        self.assertFalse(retargeter.initialize_root_pose({}))
        retargeter.update_targets.assert_not_called()
        np.testing.assert_array_equal(retargeter.configuration.data.qpos, before)


if __name__ == "__main__":
    unittest.main()
