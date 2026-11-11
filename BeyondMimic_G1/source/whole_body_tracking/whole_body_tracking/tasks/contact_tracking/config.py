"""Isolated configuration: one extra mismatch penalty, no observation changes."""
from pathlib import Path
from isaaclab.managers import RewardTermCfg
from isaaclab.sensors import ContactSensorCfg
from whole_body_tracking.tasks.tracking.config.g1.flat_env_cfg import G1FlatEnvCfg
from whole_body_tracking.tasks.contact_tracking.mdp import (
    ContactMotionCommandCfg, contact_monitor, contact_mismatch,
)
from whole_body_tracking.utils.contact_labels import load_labels


def contact_cfg(motion_path, labels_path, penalty_weight=.5, force_threshold=10.):
    if penalty_weight < 0 or force_threshold <= 0:
        raise ValueError('Penalty weight must be nonnegative and force threshold positive')
    cfg = G1FlatEnvCfg()
    urdf = Path(cfg.scene.robot.spawn.asset_path)
    load_labels(labels_path, motion_path, urdf)
    original = cfg.commands.motion
    command = ContactMotionCommandCfg()
    for name in vars(original):
        if name != 'class_type':
            setattr(command, name, getattr(original, name))
    command.motion_file = str(Path(motion_path).resolve())
    command.contact_labels = str(Path(labels_path).resolve())
    command.contact_urdf = str(urdf.resolve())
    command.contact_force_threshold = force_threshold
    command.debug_vis = False
    cfg.commands.motion = command
    for side in ('left', 'right'):
        setattr(cfg.scene, f'{side}_ground_contact', ContactSensorCfg(
            prim_path=f'{{ENV_REGEX_NS}}/Robot/{side}_ankle_roll_link',
            filter_prim_paths_expr=['/World/ground/terrain/CollisionPlane'], history_length=1, debug_vis=False,
        ))
    cfg.scene.contact_forces.debug_vis = False
    cfg.scene.terrain.visual_material = None
    # Appended in this order: monitor always runs, penalty consumes its snapshot.
    cfg.rewards.contact_monitor = RewardTermCfg(func=contact_monitor, weight=1.)
    cfg.rewards.reference_contact_mismatch = RewardTermCfg(func=contact_mismatch, weight=-penalty_weight)
    return cfg
