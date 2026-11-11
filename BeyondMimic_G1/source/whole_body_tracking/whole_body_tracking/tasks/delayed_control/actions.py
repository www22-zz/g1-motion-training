"""Delay processed joint-position targets on the physics clock, not raw policy actions."""
import torch
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils import configclass
from whole_body_tracking.utils.control_delay import TargetDelayBuffer


class DelayedJointPositionAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.transport = TargetDelayBuffer(self.num_envs, self.action_dim, cfg.max_delay_steps, self.device)
        self.applied_target = torch.zeros_like(self.processed_actions)
        self.reset()

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if not hasattr(self, 'transport'):
            return
        ids = self.transport.ids if env_ids is None else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        lags = torch.randint(self.cfg.min_delay_steps, self.cfg.max_delay_steps + 1, (len(ids),), device=self.device)
        self.transport.reset(ids, lags)

    def apply_actions(self):
        pose = self._asset.data.joint_pos.torch[:, self._joint_ids]
        self.applied_target.copy_(self.transport.push(self.processed_actions, pose))
        self._asset.set_joint_position_target_index(target=self.applied_target, joint_ids=self._joint_ids)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    min_delay_steps: int = 0
    max_delay_steps: int = 4
