"""View a local G1 PPO checkpoint using physical joint control, without training."""
import argparse
import copy
import hashlib
import importlib.metadata
from pathlib import Path
import sys
import time
from contact_workflow import checkpoint_cfg
from temporal_history_workflow import restore_cfg, create_env

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'source/whole_body_tracking'))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--motion_file', type=Path, required=True)
parser.add_argument('--contact_labels', type=Path, help='Optional annotation location override; hash must match checkpoint.')
parser.add_argument('--start_frame', type=int, default=0)
parser.add_argument('--steps', type=int, default=0, help='Exit after this many control steps; 0 plays continuously.')
parser.add_argument('--realtime', action='store_true', help='Limit playback to the simulation control rate.')
parser.add_argument('--seed', type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.checkpoint.is_file() or not args.motion_file.is_file():
    parser.error('Checkpoint and motion file must exist.')
if args.steps < 0 or args.start_frame < 0:
    parser.error('--steps and --start_frame must be non-negative.')

app = AppLauncher(args).app
env = None
exit_code = 1
try:
    import numpy as np
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from rsl_rl.runners import OnPolicyRunner
    from whole_body_tracking.tasks.tracking.config.g1.flat_env_cfg import G1FlatEnvCfg
    from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg
    from whole_body_tracking.utils.checkpoint_runner import reset_motion_env

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    infos = checkpoint.get('infos') or {}
    if infos.get('checkpoint_version') != 1:
        raise ValueError('Use a best.pt/last.pt from train_local.py.')
    signature = infos['signature']
    if hashlib.sha256(args.motion_file.read_bytes()).hexdigest() != signature['motion_sha256']:
        raise ValueError('Motion file differs from the data used for this checkpoint.')
    with np.load(args.motion_file) as motion:
        frames = len(motion['joint_pos'])
        fps = float(np.asarray(motion['fps']).reshape(-1)[0])
        joint_names, body_names = list(motion['joint_names']), list(motion['body_names'])
        root_positions = motion['body_pos_w'][:, 0]
        center = (root_positions.min(axis=0) + root_positions.max(axis=0)) / 2
        distance = max(3.0, float(np.ptp(root_positions[:, :2], axis=0).max()) * 1.2)
    if args.start_frame >= frames - 1:
        raise ValueError('--start_frame must leave at least one motion transition.')

    cfg = checkpoint_cfg(args.motion_file,args.checkpoint,signature,args.contact_labels)
    cfg = restore_cfg(cfg, signature)
    cfg.seed = args.seed
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.commands.motion.motion_file = str(args.motion_file.resolve())
    cfg.commands.motion.debug_vis = False
    cfg.scene.contact_forces.debug_vis = False
    cfg.scene.terrain.visual_material = None
    cfg.events.push_robot = None
    cfg.episode_length_s = (frames + 1) / fps
    cfg.viewer.origin_type = 'world'
    target = (float(center[0]), float(center[1]), 0.8)
    eye = (target[0] + distance, target[1] - distance, 0.8 + distance * 0.65)
    cfg.viewer.eye, cfg.viewer.lookat = eye, target
    if not np.isclose(1 / (cfg.sim.dt * cfg.decimation), fps):
        raise ValueError('Motion and control frequencies do not match.')
    env = create_env(cfg)
    robot = env.scene['robot']
    if joint_names != robot.joint_names or body_names != robot.body_names:
        raise ValueError('Motion joint/body order does not match the robot.')
    command = env.command_manager.get_term('motion')
    command.set_evaluation_starts(torch.full((1,), args.start_frame, device=env.device, dtype=torch.long))
    env.sim.set_camera_view(eye=eye, target=target)
    wrapped = RslRlVecEnvWrapper(env)
    agent = G1FlatPPORunnerCfg()
    agent.device = args.device
    agent.logger = 'tensorboard'
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version('rsl-rl-lib'))
    runner_cfg = agent.to_dict()
    for key in ('actor', 'critic', 'algorithm'):
        runner_cfg[key] = copy.deepcopy(signature[key])
    runner = OnPolicyRunner(wrapped, runner_cfg, log_dir=None, device=args.device)
    runner.alg.load(checkpoint, {'actor': True, 'critic': True}, strict=True)
    policy = runner.get_inference_policy(device=args.device)
    def restart_clip():
        return reset_motion_env(wrapped)

    obs = restart_clip()
    print(f'POLICY_LOADED {args.checkpoint} iteration={infos["completed_iterations"]}', flush=True)
    print('PHYSICS_PLAYBACK: fixed camera; policy controls joints; no learning or model saves.', flush=True)
    count = segment_steps = attempts = completions = 0
    horizon = frames - 1 - args.start_frame
    error_sum = 0.0
    with torch.inference_mode():
        while app.is_running() and (args.steps == 0 or count < args.steps):
            started = time.perf_counter()
            actions = policy(obs.to(args.device))
            if not torch.isfinite(actions).all():
                raise ValueError('Non-finite policy actions.')
            obs, _, done, _ = wrapped.step(actions.to(env.device))
            count += 1
            segment_steps += 1
            error_sum += float(command.metrics['error_body_pos'][0])
            failed = bool(done[0])
            if failed or segment_steps >= horizon:
                attempts += 1
                completions += int(not failed)
                print(f'PLAY_ATTEMPT {attempts} result={"FAILED" if failed else "COMPLETED"} '
                      f'steps={segment_steps}/{horizon} mean_body_error_m={error_sum / segment_steps:.4f}', flush=True)
                # Restart both outcomes at the exact selected frame with fresh alignment.
                obs = restart_clip()
                segment_steps, error_sum = 0, 0.0
            if args.realtime:
                time.sleep(max(0.0, env.step_dt - (time.perf_counter() - started)))
    print(f'PLAYBACK_FINISHED steps={count} attempts={attempts} completions={completions}', flush=True)
    exit_code = 0
except KeyboardInterrupt:
    exit_code = 0
except BaseException:
    import traceback
    traceback.print_exc()
finally:
    if env is not None:
        env.close()
    app.close(exit_code=exit_code)
