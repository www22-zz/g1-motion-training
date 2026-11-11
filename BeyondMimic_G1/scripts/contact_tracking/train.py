"""Opt-in reference-contact experiment, initialized from scratch against an existing baseline.

--iterations is the TOTAL target, including completed iterations loaded by
--resume. The simulator starts new episodes when resuming.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from motion_storage import new_expert_run

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'source/whole_body_tracking'))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--motion_file', required=True)
parser.add_argument('--labels', type=Path, required=True)
parser.add_argument('--baseline_run', type=Path, required=True)
parser.add_argument('--contact_weight', type=float, default=.5)
parser.add_argument('--force_threshold', type=float, default=10.)
parser.add_argument('--smoke_steps', type=int, default=0, help='No PPO updates; validate environment and labels only.')
parser.add_argument('--smoke_report', type=Path)
parser.add_argument('--num_envs', type=int, default=4096)
parser.add_argument('--iterations', type=int, default=None, help='Defaults to the baseline best.pt iteration count for a matched-budget comparison.')
parser.add_argument('--log_dir', help='Override run directory; default: ~/motion_models/experts/<motion>/run_NNN')
parser.add_argument('--resume', type=Path, help='Resume best.pt or last.pt in this same log directory.')
parser.add_argument('--save_interval', type=int, default=50, help='Overwrite last.pt every N completed iterations.')
parser.add_argument('--eval_interval', type=int, default=100, help='Evaluate at the first update, every N updates, and normal completion.')
parser.add_argument('--eval_envs', type=int, default=32, help='Number of fixed evaluation starts scored within the training scene.')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--logger', choices=['tensorboard', 'wandb'], default='tensorboard')
parser.add_argument('--wandb_project', default='g1-motion-tracking')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
import torch
baseline_info = json.loads((args.baseline_run / 'run_info.json').read_text())
baseline_last = torch.load(args.baseline_run / 'last.pt', map_location='cpu', weights_only=False)
baseline_best = torch.load(args.baseline_run / 'best.pt', map_location='cpu', weights_only=False)
if baseline_last['infos']['signature'] != baseline_info['signature']:
    parser.error('Baseline checkpoint and run_info disagree')
if args.iterations is None:
    args.iterations = baseline_best['infos']['completed_iterations']
if args.contact_weight < 0 or args.force_threshold <= 0 or args.smoke_steps < 0:
    parser.error('Invalid contact weight, force threshold or smoke steps')
if args.smoke_steps and (args.smoke_report is None or args.smoke_report.exists()):
    parser.error('Smoke mode requires a new --smoke_report path')
for name in ['num_envs', 'iterations', 'save_interval', 'eval_interval', 'eval_envs']:
    if getattr(args, name) <= 0:
        parser.error(f'--{name} must be positive')
motion_path = Path(args.motion_file).expanduser().resolve()
if not motion_path.is_file():
    parser.error(f'Motion file does not exist: {motion_path}')
log_dir = (args.smoke_report.parent if args.smoke_steps else
           Path(args.log_dir).expanduser().resolve() if args.log_dir else
           args.resume.expanduser().resolve().parent if args.resume else new_expert_run(motion_path))
args.log_dir = str(log_dir)
if args.resume:
    args.resume = args.resume.expanduser().resolve()
    if not args.resume.is_file() or args.resume.parent != log_dir:
        parser.error('--resume must be an existing checkpoint in the same --log_dir')
elif not args.smoke_steps and list(log_dir.glob('*.pt')):
    parser.error('This log directory already contains checkpoints. Use --resume or a new --log_dir.')
print(f'TRAINING_OUTPUT {log_dir}', flush=True)

app = AppLauncher(args).app
exit_code = 1
env = None
try:
    import numpy as np
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from whole_body_tracking.tasks.contact_tracking.config import contact_cfg
    from whole_body_tracking.utils.contact_labels import sha256
    from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg
    from whole_body_tracking.utils.checkpoint_runner import EVALUATION_PROTOCOL, LocalCheckpointRunner

    resume_infos = {}
    if args.resume:
        resume_infos = torch.load(args.resume, map_location='cpu', weights_only=False).get('infos') or {}
        if resume_infos.get('checkpoint_version') != 1:
            raise ValueError('Resume requires best.pt/last.pt created by this entry.')

    cfg = contact_cfg(motion_path, args.labels, args.contact_weight, args.force_threshold)
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.commands.motion.motion_file = str(motion_path)
    cfg.scene.terrain.visual_material = None
    cfg.commands.motion.debug_vis = False
    cfg.scene.contact_forces.debug_vis = False
    agent = G1FlatPPORunnerCfg()
    agent.seed = args.seed
    agent.device = args.device
    if args.logger == 'wandb':
        old_project = resume_infos.get('wandb_project')
        if old_project and old_project != args.wandb_project:
            raise ValueError('Keep --wandb_project unchanged when resuming a W&B run.')
        agent.logger = {
            'class_name': 'whole_body_tracking.utils.wandb_writer:LocalWandbLogWriter',
            'project_name': args.wandb_project,
            'resume_run_id': resume_infos.get('wandb_run_id'),
            'resume_entity': resume_infos.get('wandb_entity'),
        }
    else:
        agent.logger = 'tensorboard'
    agent.save_interval = args.save_interval
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version('rsl-rl-lib'))

    with np.load(motion_path) as motion:
        if 'quaternion_order' not in motion or str(motion['quaternion_order'].item()) != 'xyzw':
            raise ValueError('Use corrected IsaacLab 3 xyzw motion data: tennis_isaaclab3.npz.')
        if 'joint_names' not in motion or 'body_names' not in motion:
            raise ValueError('Motion requires joint_names/body_names metadata.')
        if len(motion['joint_pos']) < 2:
            raise ValueError('Motion requires at least two frames.')
        if not np.isclose(float(np.asarray(motion['fps']).reshape(-1)[0]), 1 / (cfg.sim.dt * cfg.decimation)):
            raise ValueError('Motion fps must match the tracking control rate.')
        joint_names = list(motion['joint_names'])
        body_names = list(motion['body_names'])

    log_dir.mkdir(parents=True, exist_ok=True)
    env = ManagerBasedRLEnv(cfg=cfg)
    robot = env.scene['robot']
    if joint_names != robot.joint_names or body_names != robot.body_names:
        raise ValueError('Motion joint/body ordering does not match the robot.')
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner_cfg = agent.to_dict()
    signature = {
        'task': 'G1ContactTrackingV1',
        'contact_labels_sha256': sha256(args.labels), 'contact_weight': args.contact_weight,
        'force_threshold': args.force_threshold,
        'contact_code_sha256': hashlib.sha256(b''.join(p.read_bytes() for p in [
            Path(__file__), ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/contact_tracking/config.py',
            ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/contact_tracking/mdp.py',
            ROOT/'source/whole_body_tracking/whole_body_tracking/utils/contact_labels.py',
            ROOT/'source/whole_body_tracking/whole_body_tracking/utils/contact_terms.py'])).hexdigest(),
        'motion_sha256': hashlib.sha256(motion_path.read_bytes()).hexdigest(),
        'num_envs': args.num_envs, 'seed': args.seed, 'eval_seed': 12345,
        'eval_envs': min(args.eval_envs, args.num_envs), 'eval_protocol': EVALUATION_PROTOCOL,
        'num_steps_per_env': runner_cfg['num_steps_per_env'],
        'actor': copy.deepcopy(runner_cfg['actor']), 'critic': copy.deepcopy(runner_cfg['critic']),
        'algorithm': copy.deepcopy(runner_cfg['algorithm']),
    }
    run_info = {
        'motion_file': str(motion_path), 'motion_sha256': signature['motion_sha256'],
        'arguments': vars(args), 'signature': signature,
        'environment': cfg.to_dict(), 'agent': runner_cfg,
        'baseline_run': str(args.baseline_run.resolve()),
        'baseline_best_sha256': sha256(args.baseline_run/'best.pt'),
        'baseline_last_sha256': sha256(args.baseline_run/'last.pt'),
        'initialization': 'from_scratch_same_seed; baseline weights are NOT loaded',
    }
    base_sig = baseline_info['signature']
    if signature['motion_sha256'] != base_sig['motion_sha256']:
        raise ValueError('Baseline reference differs from contact experiment')
    for key in ('seed', 'num_steps_per_env', 'actor', 'critic', 'algorithm', 'eval_seed', 'eval_protocol'):
        if signature[key] != base_sig[key]:
            raise ValueError(f'Baseline training contract differs: {key}')
    if not args.smoke_steps and (args.num_envs != base_sig['num_envs'] or signature['eval_envs'] != base_sig['eval_envs']):
        raise ValueError('Keep baseline environment/evaluation counts for comparison')
    from smoke import environment_differences
    differences = environment_differences(run_info['environment'], baseline_info['environment'])
    if differences:
        raise ValueError(f'Unexpected baseline environment differences: {differences}')
    if args.smoke_steps:
        from smoke import smoke_check
        result = smoke_check(env, wrapped, args.smoke_steps, run_info)
        args.smoke_report.parent.mkdir(parents=True, exist_ok=True)
        args.smoke_report.write_text(json.dumps(result, indent=2, default=str)+'\n')
        print('CONTACT_SMOKE ' + json.dumps(result, default=str), flush=True)
    else:
        # Preserve the implementation used by this run, including shared tracking
        # code. Historical baseline code was not snapshotted; do not infer parity.
        from smoke import geometry_audit
        run_info['spawned_collision_audit'] = geometry_audit(env, env.command_manager.get_term('motion'))
        import shutil
        source_paths = [Path(__file__), Path(__file__).with_name('smoke.py'),
            *list((ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/tracking').rglob('*.py')),
            *list((ROOT/'source/whole_body_tracking/whole_body_tracking/tasks/contact_tracking').glob('*.py')),
            *[ROOT/'source/whole_body_tracking/whole_body_tracking/utils'/name
              for name in ('contact_labels.py', 'contact_terms.py', 'checkpoint_runner.py')],
            ROOT/'source/whole_body_tracking/whole_body_tracking/robots/g1.py']
        run_info['source_sha256'] = {str(path.relative_to(ROOT)): sha256(path) for path in source_paths}
        run_info['dependencies'] = {name: importlib.metadata.version(name) for name in ('torch', 'rsl-rl-lib', 'numpy')}
        code_dir = log_dir/('code_resume_'+str(resume_infos.get('completed_iterations', 0)) if args.resume else 'code_initial')
        if code_dir.exists():
            raise ValueError('Source snapshot already exists; use an unused run directory')
        for path in source_paths:
            dest = code_dir/path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
        runner = LocalCheckpointRunner(
            wrapped, copy.deepcopy(runner_cfg), str(log_dir), device=args.device,
            signature=signature, save_interval=args.save_interval,
            eval_interval=args.eval_interval, eval_envs=args.eval_envs,
        )
        if args.resume:
            runner.load_resume(str(args.resume))
        info_path = log_dir / 'run_info.json'
        temporary_info = info_path.with_suffix('.json.tmp')
        temporary_info.write_text(json.dumps(run_info, indent=2, default=str) + '\n')
        temporary_info.replace(info_path)
        print('TRACKING_ENV_READY', args.num_envs, robot.num_joints, flush=True)
        runner.learn_until(args.iterations)
    exit_code = 0
except BaseException:
    import traceback
    traceback.print_exc()
finally:
    if env is not None:
        env.close()
    app.close(exit_code=exit_code)
