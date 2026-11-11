"""Temporal history encoder on the run_006 recipe; train from scratch in a NEW run.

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
from motion_storage import new_expert_run
from history_workflow import add_options as add_history_options, resolve as resolve_history, apply_cfg as apply_history_cfg, create_env
from temporal_history_workflow import resolve as resolve_encoder, actor_config
from control_delay_workflow import add_options as add_delay_options, resolve as resolve_delay, apply_cfg as apply_delay_cfg
from contact_workflow import resolve_settings, signature_fields, make_cfg, write_json
from future_reference_workflow import resolve as resolve_future
from root_future_workflow import resolve as resolve_root
from contact_future_workflow import add_options, resolve as resolve_contact, apply_cfg

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'source/whole_body_tracking'))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--motion_file', required=True)
add_options(parser)
add_delay_options(parser)
add_history_options(parser)
parser.add_argument('--smoke_checkpoint', type=Path, help='Optional untrained validation fixture; requires --smoke_steps and a new path.')
parser.add_argument('--adaptive_tolerance', choices=['auto','on','off'], default='auto',
                    help='New runs default on; resume inherits the saved objective.')
parser.add_argument('--contact_supervision', choices=['auto','on','off'], default='auto', help='New runs default on; auto-resume inherits the saved objective.')
parser.add_argument('--no_contact_supervision', dest='contact_supervision', action='store_const', const='off')
parser.add_argument('--contact_labels', type=Path, help='Use explicit reviewed labels; otherwise generate/reuse automatically.')
parser.add_argument('--contact_weight', type=float, help='Mismatch penalty magnitude; default 0.5 or inherited from resume.')
parser.add_argument('--force_threshold', type=float, help='Ground normal force contact threshold; default 10 N or inherited.')
parser.add_argument('--smoke_steps', type=int, default=0, help='Environment validation only, no actor/optimizer/PPO updates.')
parser.add_argument('--smoke_report', type=Path, help='New report path required with --smoke_steps.')
parser.add_argument('--num_envs', type=int, default=4096)
parser.add_argument('--iterations', type=int, default=2000, help='Total target iterations, including resumed work.')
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
if not args.resume:
    if args.future_root_reference == 'auto': args.future_root_reference = 'off'
    if args.control_delay == 'auto': args.control_delay = 'on'
for name in ['num_envs', 'iterations', 'save_interval', 'eval_interval', 'eval_envs']:
    if getattr(args, name) <= 0:
        parser.error(f'--{name} must be positive')
if args.smoke_steps < 0 or (args.smoke_steps and (args.smoke_report is None or args.smoke_report.exists())):
    parser.error('Smoke mode requires positive steps and a new --smoke_report path')
if args.smoke_checkpoint is not None and (not args.smoke_steps or args.smoke_checkpoint.exists()):
    parser.error('--smoke_checkpoint requires smoke mode and a new output path')
motion_path = Path(args.motion_file).expanduser().resolve()
if not motion_path.is_file():
    parser.error(f'Motion file does not exist: {motion_path}')
log_dir = (args.smoke_report.resolve().parent if args.smoke_steps else
           Path(args.log_dir).expanduser().resolve() if args.log_dir else
           args.resume.expanduser().resolve().parent if args.resume else new_expert_run(motion_path))
args.log_dir = str(log_dir)
if args.resume:
    args.resume = args.resume.expanduser().resolve()
    if not args.resume.is_file() or (not args.smoke_steps and args.resume.parent != log_dir):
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
    from whole_body_tracking.tasks.tracking.config.g1.flat_env_cfg import G1FlatEnvCfg
    from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg
    from whole_body_tracking.utils.checkpoint_runner import EVALUATION_PROTOCOL, LocalCheckpointRunner

    resume_infos = {}
    if args.resume:
        resume_infos = torch.load(args.resume, map_location='cpu', weights_only=False).get('infos') or {}
        if resume_infos.get('checkpoint_version') != 1:
            raise ValueError('Resume requires best.pt/last.pt created by this entry.')

    future = resolve_future(motion_path, args.future_reference, args.future_offsets,
                            resume_infos.get('signature'))
    root_future = resolve_root(motion_path, future, args.future_root_reference, resume_infos.get('signature'))
    args.future_root_reference = root_future['mode']
    args.future_reference, args.future_offsets = future['mode'], future['offsets_seconds']
    future_fields = {'future_root_reference': root_future, 'future_reference': future, 'future_training_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.resume and resume_infos['signature'].get('future_training_code_sha256') != future_fields['future_training_code_sha256']:
        raise ValueError('Future trainer changed; exact resume requires the same implementation')
    print('FUTURE_REFERENCE ' + json.dumps(future), flush=True)
    print('FUTURE_ROOT_REFERENCE ' + json.dumps(root_future), flush=True)

    settings = resolve_settings(motion_path, args.contact_supervision, args.contact_labels,
                                args.contact_weight, args.force_threshold,
                                resume_infos.get('signature'), args.resume)
    args.contact_labels = settings['labels']
    args.contact_weight, args.force_threshold = settings['weight'], settings['force']
    contact_fields = signature_fields(settings, resume_infos.get('signature'))
    if not settings['enabled']:
        raise ValueError('Future contact input currently requires --contact_supervision on')
    contact_future = resolve_contact(motion_path, settings['labels'], future, args.future_contact_reference, resume_infos.get('signature'))
    args.future_contact_reference = contact_future['mode']
    future_fields['future_contact_reference'] = contact_future
    print('FUTURE_CONTACT_REFERENCE ' + json.dumps(contact_future), flush=True)
    cfg = apply_cfg(make_cfg(motion_path, settings), future, root_future, contact_future)
    delay = resolve_delay(args.control_delay, args.delay_min_ms, args.delay_max_ms, cfg.sim.dt,
                          resume_infos.get('signature') if args.resume else None)
    cfg = apply_delay_cfg(cfg, delay)
    if delay is not None:
        future_fields['control_delay'] = delay
    print('CONTROL_DELAY ' + json.dumps(delay or {'enabled':False}), flush=True)
    history = resolve_history(args.actor_history, resume_infos.get('signature') if args.resume else None)
    args.actor_history = history['mode']
    if history['mode'] != 'on': raise ValueError('Temporal history v1 requires --actor_history on')
    encoder = resolve_encoder(resume_infos.get('signature') if args.resume else None)
    future_fields['temporal_history_encoder'] = encoder
    print('TEMPORAL_HISTORY_ENCODER ' + json.dumps(encoder), flush=True)
    cfg = apply_history_cfg(cfg, history)
    future_fields['actor_history'] = history
    print('ACTOR_HISTORY ' + json.dumps(history), flush=True)
    inherited_adaptive = resume_infos.get('signature', {}).get('adaptive_tolerance')
    adaptive_enabled = (bool(inherited_adaptive) if args.resume else True) if args.adaptive_tolerance == 'auto' else args.adaptive_tolerance == 'on'
    if args.resume and adaptive_enabled != bool(inherited_adaptive):
        raise ValueError('Changing adaptive tolerance requires a new run, not --resume')
    adaptive_fields = {}
    if adaptive_enabled:
        from whole_body_tracking.utils.adaptive_tolerance import DEFAULTS
        from motion_activity_workflow import ensure_activity_labels
        activity_labels = ensure_activity_labels(motion_path)
        utils_dir = Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking/utils'
        digest = hashlib.sha256(b''.join((utils_dir/name).read_bytes() for name in
            ['adaptive_tolerance.py','motion_activity.py','checkpoint_runner.py'])).hexdigest()
        adaptive_fields = {'adaptive_tolerance': DEFAULTS.copy(), 'adaptive_code_sha256': digest,
                           'activity_labels_sha256': hashlib.sha256(activity_labels.read_bytes()).hexdigest()}
        if args.resume and any(resume_infos['signature'].get(k) != v for k,v in adaptive_fields.items()):
            raise ValueError('Adaptive implementation/configuration/labels differ from saved run')
    print('ADAPTIVE_TOLERANCE ' + json.dumps(adaptive_fields or {'enabled':False}), flush=True)
    print('CONTACT_SUPERVISION ' + json.dumps(settings), flush=True)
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
    env = create_env(cfg)
    robot = env.scene['robot']
    if joint_names != robot.joint_names or body_names != robot.body_names:
        raise ValueError('Motion joint/body ordering does not match the robot.')
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner_cfg = agent.to_dict()
    runner_cfg['actor'] = actor_config(runner_cfg['actor'], encoder)
    signature = {
        **contact_fields, **adaptive_fields, **future_fields, 'motion_sha256': hashlib.sha256(motion_path.read_bytes()).hexdigest(),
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
    }
    run_info['contact_supervision'] = settings
    if settings['enabled']:
        from contact_tracking.smoke import geometry_audit
        run_info['spawned_collision_audit'] = geometry_audit(env, env.command_manager.get_term('motion'))
    if args.smoke_steps:
        from history_smoke import smoke_check
        result = smoke_check(env, wrapped, args.smoke_steps, settings, future, root_future, contact_future, history)
        result['signature'] = signature
        if adaptive_enabled:
            from types import SimpleNamespace
            from whole_body_tracking.utils.adaptive_tolerance import AdaptiveTolerance
            controller = AdaptiveTolerance()
            original = copy.deepcopy(env.reward_manager.get_term_cfg('motion_body_pos'))
            before = original.func(env, **original.params)
            controller.std = .2
            LocalCheckpointRunner.apply_tolerance(SimpleNamespace(env=wrapped, adaptive=controller))
            current = env.reward_manager.get_term_cfg('motion_body_pos')
            after = current.func(env, **current.params)
            assert current.params['std'] == .2 and torch.isfinite(after).all()
            assert torch.all(after <= before+1e-7)
            env.reward_manager.set_term_cfg('motion_body_pos', original)
            result['adaptive_reward_update'] = {'initial_std':original.params['std'], 'checked_std':.2,
                                               'narrower_reward_verified':True}
        if delay is not None:
            from control_delay_smoke import smoke_check as delay_smoke
            result['control_delay_validation'] = delay_smoke(env, wrapped)
        if args.smoke_checkpoint is not None:
            from rsl_rl.runners import OnPolicyRunner
            from whole_body_tracking.utils.checkpoint_runner import atomic_torch_save
            fixture_runner = OnPolicyRunner(wrapped, copy.deepcopy(runner_cfg), log_dir=None, device=args.device)
            from temporal_history_smoke import check_actor
            result['temporal_actor_validation'] = check_actor(fixture_runner, wrapped, runner_cfg)
            payload = fixture_runner.alg.save()
            payload.update(iter=0, infos={'checkpoint_version':1, 'completed_iterations':0,
                'signature':signature, 'validation_only':True})
            if adaptive_enabled:
                from whole_body_tracking.utils.adaptive_tolerance import AdaptiveTolerance
                payload['infos']['adaptive_tolerance_state'] = AdaptiveTolerance(signature['adaptive_tolerance']).state_dict()
            atomic_torch_save(payload, args.smoke_checkpoint.resolve())
            write_json(args.smoke_checkpoint.parent/'run_info.json', run_info)
            result['validation_fixture'] = str(args.smoke_checkpoint.resolve())
            result['actor_input_dimension'] = 672
            result['current_mlp_input_dimension'] = int(payload['actor_state_dict']['mlp.0.weight'].shape[1])
        write_json(args.smoke_report, result)
        print('LOCAL_CONTACT_SMOKE ' + json.dumps(result), flush=True)
    else:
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
