"""Export this project's local checkpoint and resolved Isaac control settings.

Run with the Isaac Sim Python interpreter. The resulting bundle is for the
standalone play_mujoco.py, and does not change the training checkpoint.
"""
import argparse
import copy
import hashlib
import importlib.metadata
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'source/whole_body_tracking'))
from temporal_history_workflow import restore_cfg, create_env, validate_export_metadata
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--motion_file', type=Path, required=True)
parser.add_argument('--output', type=Path)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
env = None
exit_code = 1
try:
    import numpy as np
    import torch
    # CPU playback uses FP32. cuDNN may otherwise use TF32 for the temporal
    # encoder even when matmul TF32 is disabled, making trained Conv1d actors
    # fail the strict parity check. Validate the same FP32 calculation on both
    # devices; do not relax tolerances or change the saved training weights.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from rsl_rl.runners import OnPolicyRunner
    from whole_body_tracking.tasks.tracking.config.g1.flat_env_cfg import G1FlatEnvCfg
    from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg
    from whole_body_tracking.utils.checkpoint_runner import atomic_torch_save, reset_motion_env
    from play_mujoco import PortableActor

    data = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    info = data['infos']
    signature = info['signature']
    if info.get('checkpoint_version') != 1 or signature['task'] not in ('G1FlatEnvCfg', 'G1ContactTrackingV1', 'G1ContactTrackingV2'):
        raise ValueError('Only compatible local G1 tracking/contact checkpoints are supported.')
    if hashlib.sha256(args.motion_file.read_bytes()).hexdigest() != signature['motion_sha256']:
        raise ValueError('The motion does not match the checkpoint.')
    output = args.output or args.checkpoint.parent / 'mujoco' / args.checkpoint.name
    if output.exists():
        raise ValueError('Export already exists; use a new output name')
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if signature.get('future_contact_reference') is not None:
        from contact_workflow import checkpoint_cfg
        initial_cfg = checkpoint_cfg(args.motion_file, args.checkpoint, signature)
    else:
        initial_cfg = G1FlatEnvCfg()
    cfg = restore_cfg(initial_cfg, signature)
    cfg.seed = signature['seed']
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.commands.motion.motion_file = str(args.motion_file.resolve())
    cfg.commands.motion.debug_vis = cfg.scene.contact_forces.debug_vis = False
    cfg.scene.terrain.visual_material = None
    cfg.observations.policy.enable_corruption = False
    # Export nominal control parameters, not a startup sample of joint bias.
    cfg.events.add_joint_default_pos = None
    cfg.events.push_robot = None
    env = create_env(cfg)
    wrapped = RslRlVecEnvWrapper(env)
    robot = env.scene['robot']
    motion = env.command_manager.get_term('motion')
    agent = G1FlatPPORunnerCfg()
    agent.device = args.device
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version('rsl-rl-lib'))
    runner_cfg = agent.to_dict()
    for key in ('actor', 'critic', 'algorithm'):
        runner_cfg[key] = copy.deepcopy(signature[key])
    runner = OnPolicyRunner(wrapped, runner_cfg, log_dir=None, device=args.device)
    runner.alg.load(data, {'actor': True, 'critic': True}, strict=True)
    runner.alg.eval_mode()
    actor = PortableActor(data['actor_state_dict'], signature['actor'])

    def values(value):
        if hasattr(value, 'torch'):
            value = value.torch
        return value.detach().cpu().tolist()

    action = env.action_manager.get_term('joint_pos')
    from types import SimpleNamespace
    from contact_tracking.smoke import geometry_audit
    from whole_body_tracking.utils.contact_labels import foot_cylinders
    collision_audit = geometry_audit(env, SimpleNamespace(cylinders=torch.tensor(foot_cylinders(cfg.scene.robot.spawn.asset_path))))
    metadata = {
        'format_version': 1, 'collision_shape': 'cylinder',
        'export_policy_precision': 'fp32_matmul_and_cudnn_tf32_disabled',
        'control_delay': copy.deepcopy(signature.get('control_delay')),
        'actor_history': copy.deepcopy(signature.get('actor_history')),
        'temporal_history_encoder': copy.deepcopy(signature.get('temporal_history_encoder')),
        'future_reference': copy.deepcopy(signature.get('future_reference')),
        'future_root_reference': copy.deepcopy(signature.get('future_root_reference')),
        'future_contact_reference': copy.deepcopy(signature.get('future_contact_reference')),
        'validation_only': bool(info.get('validation_only', False)),
        'collision_audit': collision_audit, 'training_task': signature['task'],
        'contact_labels_sha256': signature.get('contact_labels_sha256'),
        'urdf_sha256': hashlib.sha256(Path(cfg.scene.robot.spawn.asset_path).read_bytes()).hexdigest(), 'checkpoint': str(args.checkpoint.resolve()),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'completed_iterations': info['completed_iterations'],
        'motion_file': str(args.motion_file.resolve()), 'motion_sha256': signature['motion_sha256'],
        'urdf': cfg.scene.robot.spawn.asset_path, 'physics_dt': cfg.sim.dt,
        'control_dt': env.step_dt, 'joint_names': robot.joint_names,
        'body_names': motion.cfg.body_names, 'anchor_body_name': motion.cfg.anchor_body_name,
        'default_joint_pos': values(robot.data.default_joint_pos[0]),
        'stiffness': values(robot.data.joint_stiffness[0]),
        'damping': values(robot.data.joint_damping[0]),
        'armature': values(robot.data.joint_armature[0]),
        'effort_limit': values(robot.data.joint_effort_limits[0]),
        'action_scale': values(action._scale[0]),
        'clip_actions': agent.clip_actions,
        'observation_names': env.observation_manager.active_terms['policy'],
        'actor_config': signature['actor'],
        'termination': {
            'anchor_height': cfg.terminations.anchor_pos.params['threshold'],
            'anchor_gravity_z': cfg.terminations.anchor_ori.params['threshold'],
            'end_effector_height': cfg.terminations.ee_body_pos.params['threshold'],
            'end_effector_names': cfg.terminations.ee_body_pos.params['body_names'],
        },
    }
    validate_export_metadata(metadata)
    probes = []
    for frame in np.linspace(0, motion.motion.time_step_total - 2, 5, dtype=int):
        motion.set_evaluation_starts(torch.tensor([int(frame)], device=env.device))
        with torch.inference_mode():
            obs = reset_motion_env(wrapped)
        # Include both reference resets and states after a real control step.
        # The latter exercise non-identity anchor rotations and previous actions.
        for _ in range(6 if metadata['actor_history'] is not None else 2):
            policy_obs = obs['policy'].detach().cpu().clone()
            with torch.inference_mode():
                expected_action = runner.get_inference_policy(device=args.device)(obs).cpu()
                actual = actor(policy_obs)
            if not torch.allclose(expected_action, actual, atol=1e-5, rtol=1e-5):
                raise ValueError('Portable actor differs from the training actor.')
            probes.append({
                'frame': int(motion.time_steps[0]), 'obs': policy_obs,
                'action': expected_action.clone(),
                'previous_action': env.action_manager.action[0].detach().cpu().clone(),
                'actor_history_frames': (env.actor_history.snapshot()[0].detach().cpu().clone() if metadata['actor_history'] is not None else None),
                'root_pose': robot.data.root_pose_w.torch[0].detach().cpu().clone(),
                'root_com_velocity': robot.data.root_vel_w.torch[0].detach().cpu().clone(),
                'joint_pos': robot.data.joint_pos.torch[0].detach().cpu().clone(),
                'joint_vel': robot.data.joint_vel.torch[0].detach().cpu().clone(),
            })
            with torch.inference_mode():
                obs, _, _, _ = wrapped.step(expected_action.to(args.device))
    contact_data = None
    if metadata['future_contact_reference'] is not None:
        from contact_labels import load_labels
        from contact_future_workflow import validate_payload
        labels = load_labels(cfg.commands.motion.contact_labels, args.motion_file, cfg.commands.motion.contact_urdf)
        contact_data = {
            'mask': torch.tensor(labels['contact_mask'], dtype=torch.float32),
            'weight': torch.tensor(labels['contact_weight'], dtype=torch.float32),
        }
        validate_payload(metadata['future_contact_reference'], contact_data)
    bundle = {'metadata': metadata, 'actor_state_dict': data['actor_state_dict'], 'probes': probes,
              'future_contact_data': contact_data}
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != checkpoint_hash:
        raise RuntimeError('Checkpoint changed during export')
    atomic_torch_save(bundle, output.resolve())
    print(f'MUJOCO_BUNDLE_SAVED {output.resolve()} probes={len(probes)} actor_parity=PASS', flush=True)
    exit_code = 0
except BaseException:
    import traceback
    traceback.print_exc()
finally:
    if env is not None:
        env.close()
    app.close(exit_code=exit_code)
