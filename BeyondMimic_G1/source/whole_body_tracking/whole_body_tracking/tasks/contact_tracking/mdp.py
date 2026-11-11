"""Reference-contact diagnostics sampled before autoreset and reference advance."""
import numpy as np
import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from whole_body_tracking.utils.contact_labels import FOOT_NAMES, load_labels
from whole_body_tracking.utils.contact_terms import weighted_mismatch


class ContactMotionCommand(MotionCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        labels = load_labels(cfg.contact_labels, cfg.motion_file, cfg.contact_urdf)
        if not np.isclose(float(labels['fps']), 1/env.step_dt):
            raise ValueError('Contact labels must match the control frequency')
        self.contact_mask = torch.as_tensor(labels['contact_mask'], device=self.device, dtype=torch.float32)
        self.contact_weight = torch.as_tensor(labels['contact_weight'], device=self.device, dtype=torch.float32)
        self.cylinders = torch.as_tensor(labels['cylinders'], device=self.device, dtype=torch.float32)
        self.foot_ids = self.robot.find_bodies(list(FOOT_NAMES), preserve_order=True)[0]
        self.contact_snapshot = None

    def capture_contact(self):
        forces = []
        for side in ('left', 'right'):
            sensor = self._env.scene[f'{side}_ground_contact']
            matrix = sensor.data.normal_force_matrix_w
            if matrix is None:
                raise RuntimeError('Ground-filtered contact force matrix is unavailable')
            value = matrix.torch if hasattr(matrix, 'torch') else matrix
            if value.shape[-2] == 0:
                raise RuntimeError('Ground contact filter matched no shapes')
            forces.append(value[..., 2].sum(dim=(1, 2)).abs())
        force_z = torch.stack(forces, dim=-1)
        actual = force_z > self.cfg.contact_force_threshold
        phase = self.time_steps.clone()
        target, weight = self.contact_mask[phase], self.contact_weight[phase]
        pos = self.robot.data.body_pos_w[:, self.foot_ids]
        quat = self.robot.data.body_quat_w[:, self.foot_ids]
        n, _, k = pos.shape[0], self.cylinders.shape[0], self.cylinders.shape[1]
        q = quat[:, :, None].expand(n, 2, k, 4).reshape(-1, 4)
        local = self.cylinders[None, :, :, :3].expand(n, -1, -1, -1)
        axes = self.cylinders[None, :, :, 3:6].expand(n, -1, -1, -1)
        offset = quat_apply(q, local.reshape(-1, 3)).reshape(n, 2, k, 3)
        axis = quat_apply(q, axes.reshape(-1, 3)).reshape(n, 2, k, 3)
        # Finite-cylinder support point: end-cap offset plus radial support.
        point_offset = offset - torch.sign(axis[..., 2:3])*axis*self.cylinders[None, :, :, 6:7]
        vertical = torch.zeros_like(axis)
        vertical[..., 2] = 1
        radial = vertical-axis[..., 2:3]*axis
        radial /= torch.linalg.vector_norm(radial, dim=-1, keepdim=True).clamp_min(1e-6)
        point_offset -= radial*self.cylinders[None, :, :, 7:8]
        bottom = pos[:, :, None, 2] + point_offset[..., 2]
        lowest = bottom.argmin(-1)
        selected = torch.gather(point_offset, 2, lowest[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
        velocity = self.robot.data.body_lin_vel_w[:, self.foot_ids] + torch.cross(
            self.robot.data.body_ang_vel_w[:, self.foot_ids], selected, dim=-1)
        self.contact_snapshot = {
            'frame': phase, 'actual': actual, 'target': target, 'weight': weight, 'force_z': force_z,
            'mismatch': weighted_mismatch(actual, target, weight),
            'sole_clearance_m': bottom.min(-1).values-self._env.scene.env_origins[:, None, 2],
            'slip_speed_m_s': torch.linalg.vector_norm(velocity[..., :2], dim=-1),
            'joint_mae_rad': (self.robot.data.joint_pos-self.motion.joint_pos[phase]).abs().mean(-1),
        }
        return self.contact_snapshot


@configclass
class ContactMotionCommandCfg(MotionCommandCfg):
    class_type: type = ContactMotionCommand
    contact_labels: str = ''
    contact_urdf: str = ''
    contact_force_threshold: float = 10.


def contact_monitor(env, command_name='motion'):
    command = env.command_manager.get_term(command_name)
    sample = command.capture_contact()
    # Returned reward is always exactly zero in both experiment conditions.
    command.metrics['contact_mismatch'] = sample['mismatch']
    command.metrics['contact_known_fraction'] = sample['weight'].mean(-1)
    return torch.zeros(env.num_envs, device=env.device)


def contact_mismatch(env, command_name='motion'):
    command = env.command_manager.get_term(command_name)
    # Monitor is configured first, before resets/command advancement.
    return command.contact_snapshot['mismatch']
