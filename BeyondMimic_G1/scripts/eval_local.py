"""Evaluate local tracking checkpoints without training, logging runs, or saving models."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from contact_workflow import checkpoint_cfg
from temporal_history_workflow import restore_cfg, create_env

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'source/whole_body_tracking'))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, nargs='+', required=True)
parser.add_argument('--motion_file', type=Path, required=True)
parser.add_argument('--contact_labels', type=Path, help='Optional annotation location override; hash must match the checkpoint.')
parser.add_argument('--num_envs', type=int, help='Defaults to the original training environment count.')
parser.add_argument('--verify_reset', action='store_true', help='Run a controlled stale-reference regression check first.')
parser.add_argument('--update_best', action='store_true', help='Re-rank best.pt and last.pt after evaluating both, preserving complete resume state.')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.motion_file.is_file() or any(not p.is_file() for p in args.checkpoint):
    parser.error('Motion and checkpoint files must exist.')
if args.num_envs is not None and args.num_envs <= 0:
    parser.error('--num_envs must be positive.')
if args.update_best and (len(args.checkpoint) != 2 or {p.name for p in args.checkpoint} != {'best.pt', 'last.pt'}
                        or len({p.resolve().parent for p in args.checkpoint}) != 1):
    parser.error('--update_best requires best.pt and last.pt in the same run directory.')

app = AppLauncher(args).app
env = None
exit_code = 1
try:
    import numpy as np
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from whole_body_tracking.tasks.tracking.config.g1.flat_env_cfg import G1FlatEnvCfg
    from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg
    from whole_body_tracking.tasks.tracking.mdp.terminations import bad_motion_body_pos_z_only
    from whole_body_tracking.utils.checkpoint_runner import (
        EVALUATION_PROTOCOL, LocalCheckpointRunner, reconcile_checkpoint_ranking, requires_evaluation_upgrade,
    )

    first = torch.load(args.checkpoint[0], map_location='cpu', weights_only=False)
    signature = first['infos']['signature']
    motion_hash = hashlib.sha256(args.motion_file.read_bytes()).hexdigest()
    if motion_hash != signature['motion_sha256']:
        raise ValueError('Motion differs from the training data.')
    cfg = checkpoint_cfg(args.motion_file,args.checkpoint[0],signature,args.contact_labels)
    cfg = restore_cfg(cfg, signature)
    cfg.seed = signature['seed']
    cfg.scene.num_envs = args.num_envs or signature['num_envs']
    if args.update_best and cfg.scene.num_envs != signature['num_envs']:
        raise ValueError('Update best only with the original training environment layout.')
    cfg.sim.device = args.device
    cfg.commands.motion.motion_file = str(args.motion_file.resolve())
    cfg.scene.terrain.visual_material = None
    cfg.commands.motion.debug_vis = False
    cfg.scene.contact_forces.debug_vis = False
    with np.load(args.motion_file) as motion:
        joint_names, body_names = list(motion['joint_names']), list(motion['body_names'])
        if str(motion['quaternion_order'].item()) != 'xyzw':
            raise ValueError('Use corrected xyzw motion data.')
        if not np.isclose(float(np.asarray(motion['fps']).reshape(-1)[0]), 1 / (cfg.sim.dt * cfg.decimation)):
            raise ValueError('Motion frequency does not match the control rate.')
    env = create_env(cfg)
    robot = env.scene['robot']
    if joint_names != robot.joint_names or body_names != robot.body_names:
        raise ValueError('Motion joint/body order does not match the robot.')
    wrapped = RslRlVecEnvWrapper(env)
    command = env.command_manager.get_term('motion')
    command.refresh_reference()
    agent = G1FlatPPORunnerCfg()
    agent.device = args.device
    agent.logger = 'tensorboard'
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version('rsl-rl-lib'))
    runner_cfg = agent.to_dict()
    for key in ('actor', 'critic', 'algorithm'):
        runner_cfg[key] = copy.deepcopy(signature[key])
    eval_signature = {**signature, 'eval_protocol': EVALUATION_PROTOCOL}
    runner = LocalCheckpointRunner(wrapped, runner_cfg, log_dir=None, device=args.device,
        signature=eval_signature, eval_envs=signature['eval_envs'], eval_seed=signature['eval_seed'])

    if args.verify_reset:
        n = runner.eval_envs
        starts = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        starts[:n] = torch.linspace(0, (command.motion.time_step_total - 2) // 2, n, device=env.device).long()
        command.set_evaluation_starts(starts)
        # Deliberately leave targets from another reference, reproducing the bug.
        command.body_pos_relative_w.add_(1000)
        wrapped.reset()
        bodies = ['left_ankle_roll_link', 'right_ankle_roll_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link']
        stale = bad_motion_body_pos_z_only(env, 'motion', .25, bodies)[:n].sum().item()
        frame, sampler = command.time_steps.clone(), command.bin_failed_count.clone()
        failures, random_state = command._current_bin_failed.clone(), torch.cuda.get_rng_state_all()
        command.refresh_reference()
        fresh = bad_motion_body_pos_z_only(env, 'motion', .25, bodies)[:n].sum().item()
        assert torch.equal(frame, command.time_steps), 'Reference frame advanced during refresh'
        assert torch.equal(sampler, command.bin_failed_count), 'Sampler changed during refresh'
        assert torch.equal(failures, command._current_bin_failed), 'Failure counters changed during refresh'
        assert all(torch.equal(a, b) for a, b in zip(random_state, torch.cuda.get_rng_state_all())), 'Refresh consumed RNG'
        assert stale == n and fresh == 0, (stale, fresh, n)
        command.set_evaluation_starts(None)
        print('RESET_REGRESSION ' + json.dumps({'environments_checked': n,
            'stale_reference_false_failures': int(stale), 'after_refresh_false_failures': int(fresh),
            'frame_sampler_rng_unchanged': True}), flush=True)

    evaluated = {}
    hashes = {}
    for path in args.checkpoint:
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        data = torch.load(path, map_location='cpu', weights_only=False)
        infos = data['infos']
        if infos.get('checkpoint_version') != 1:
            raise ValueError('Use local training checkpoints.')
        requires_evaluation_upgrade(infos['signature'], eval_signature)
        runner.alg.load(data, {'actor': True, 'critic': True}, strict=True)
        runner.restore_tolerance(infos)
        metrics = runner.evaluate()
        if metrics is None:
            raise RuntimeError('Evaluation was interrupted.')
        for model_key in ('actor_state_dict', 'critic_state_dict'):
            after_state = runner.alg.save()[model_key]
            assert all(torch.equal(v.to('cpu'), data[model_key][key]) for key, v in after_state.items()), 'Evaluation changed model state'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == before, 'Checkpoint file was modified'
        evaluated[path.resolve()] = data, metrics
        hashes[path] = before
        print('LOCAL_EVALUATION ' + json.dumps({'checkpoint': str(path.resolve()),
            'iteration': infos['completed_iterations'], 'protocol': EVALUATION_PROTOCOL,
            'num_envs': env.num_envs, 'eval_envs': runner.eval_envs, 'metrics': metrics,
            'checkpoint_and_model_unchanged': True}), flush=True)
    if args.update_best:
        if any(hashlib.sha256(p.read_bytes()).hexdigest() != value for p, value in hashes.items()):
            raise RuntimeError('Checkpoint changed during evaluation; refusing to update best.')
        result = reconcile_checkpoint_ranking(evaluated, eval_signature)
        print('BEST_CHECKPOINT_UPDATED ' + json.dumps(result), flush=True)
    exit_code = 0
except BaseException:
    import traceback
    traceback.print_exc()
finally:
    if env is not None:
        env.close()
    app.close(exit_code=exit_code)
