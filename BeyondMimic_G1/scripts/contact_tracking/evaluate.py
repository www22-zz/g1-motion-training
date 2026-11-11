"""Compare existing actors on full, uninterrupted references; no PPO updates."""
import argparse
import copy
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'source/whole_body_tracking'))
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint', type=Path, nargs='+', required=True)
p.add_argument('--motion_file', type=Path, required=True)
p.add_argument('--labels', type=Path, required=True)
p.add_argument('--output', type=Path, required=True, help='New external report directory')
p.add_argument('--num_envs', type=int, default=32)
p.add_argument('--force_threshold', type=float, default=10.)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
if a.output.exists() or a.num_envs < 1 or a.force_threshold <= 0:
    p.error('Use a new output directory and positive environment count/force threshold')
app = AppLauncher(a).app
env = None
exit_code = 1
try:
    import numpy as np
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from whole_body_tracking.tasks.contact_tracking.config import contact_cfg
    from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg
    from whole_body_tracking.utils.checkpoint_runner import LocalCheckpointRunner, reset_motion_env
    from whole_body_tracking.utils.contact_labels import sha256
    from smoke import geometry_audit

    hashes = {str(path.resolve()): sha256(path) for path in a.checkpoint}
    first = torch.load(a.checkpoint[0], map_location='cpu', weights_only=False)
    signature = first['infos']['signature']
    cfg = contact_cfg(a.motion_file, a.labels, 0., a.force_threshold)
    cfg.seed, cfg.scene.num_envs, cfg.sim.device = signature['seed'], a.num_envs, a.device
    cfg.events.push_robot = None
    cfg.observations.policy.enable_corruption = False
    env = ManagerBasedRLEnv(cfg=cfg)
    wrapped = RslRlVecEnvWrapper(env)
    command = env.command_manager.get_term('motion')
    collision_audit = geometry_audit(env, command)
    horizon = command.motion.time_step_total-1
    env.cfg.episode_length_s = (horizon+2)*env.step_dt
    agent = G1FlatPPORunnerCfg()
    agent.device, agent.logger = a.device, 'tensorboard'
    agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version('rsl-rl-lib'))
    runner_cfg = agent.to_dict()
    for key in ('actor', 'critic', 'algorithm'):
        runner_cfg[key] = copy.deepcopy(signature[key])
    runner = LocalCheckpointRunner(wrapped, runner_cfg, log_dir=None, device=a.device, signature=signature)
    a.output.mkdir(parents=True)
    results = []
    for index, path in enumerate(a.checkpoint):
        saved = torch.load(path, map_location='cpu', weights_only=False)
        sig = saved['infos']['signature']
        if sig['motion_sha256'] != sha256(a.motion_file):
            raise ValueError('Checkpoint reference differs from evaluated reference')
        if 'contact_labels_sha256' in sig and sig['contact_labels_sha256'] != sha256(a.labels):
            raise ValueError('Checkpoint was trained with different contact annotations')
        for key in ('actor', 'critic'):
            if sig[key] != signature[key]:
                raise ValueError('Actor/critic observation contracts differ')
        runner.alg.load(saved, {'actor': True, 'critic': True}, strict=True)
        runner.alg.eval_mode()
        command.set_evaluation_starts(torch.zeros(env.num_envs, dtype=torch.long, device=env.device))
        torch.manual_seed(12345)
        obs = reset_motion_env(wrapped)
        alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        counts = torch.zeros(env.num_envs, device=env.device)
        records = {key: [] for key in ('frame', 'active', 'done', 'actual', 'target', 'weight', 'force_z',
                                      'sole_clearance_m', 'slip_speed_m_s', 'joint_mae_rad')}
        with torch.inference_mode():
            policy = runner.alg.get_policy()
            for step in range(horizon):
                expected = command.time_steps.clone()
                active = alive.clone()
                actions = policy(obs.to(a.device))
                obs, _, done, _ = wrapped.step(actions.to(env.device))
                sample = command.contact_snapshot
                if not torch.equal(sample['frame'][active], expected[active]):
                    raise AssertionError('Evaluation contact frame mismatch')
                for key in records:
                    value = active if key == 'active' else done.bool() if key == 'done' else sample[key]
                    records[key].append(value.detach().cpu().numpy().copy())
                counts[active & ~done.bool()] += 1
                alive &= ~done.bool()
                if not alive.any():
                    break
        records = {key: np.stack(value) for key, value in records.items()}
        active = records['active']
        confidence = records['weight']*active[...,None]
        error = np.abs(records['actual'].astype(float)-records['target'])
        denominator = confidence.sum()
        slip_weight = confidence*records['target']*records['actual']
        flight = (records['target'].sum(-1)==0) & (records['weight'].min(-1)>0) & active
        contact = (records['target']==1) & (records['weight']>0) & active[...,None]
        airborne = (records['target']==0) & (records['weight']>0) & active[...,None]

        def rate(numerator, denominator):
            return float(numerator/denominator) if denominator else None

        result = {
            'checkpoint': str(path.resolve()), 'checkpoint_sha256': hashes[str(path.resolve())],
            'iteration': saved['infos']['completed_iterations'], 'environments': env.num_envs,
            'full_reference_completion_rate': float(alive.float().mean()),
            'mean_progress': float((counts/horizon).mean()),
            'contact_mismatch_rate': rate((error*confidence).sum(), denominator),
            'contact_mismatch_by_foot': [rate((error*confidence)[...,j].sum(),confidence[...,j].sum()) for j in range(2)],
            'missed_support_rate': rate(((~records['actual']) & contact).sum(),contact.sum()),
            'unexpected_contact_rate': rate((records['actual'] & airborne).sum(),airborne.sum()),
            'flight_both_feet_clear_rate': rate((flight & ~records['actual'].any(-1)).sum(), flight.sum()),
            'measured_reference_flight_samples': int(flight.sum()),
            'mean_contact_point_slip_speed_m_s': rate((records['slip_speed_m_s']*slip_weight).sum(),slip_weight.sum()),
            'joint_mae_rad': rate((records['joint_mae_rad']*active).sum(),active.sum()),
            'valid_physics_samples': int(active.sum()),
        }
        np.savez_compressed(a.output/f'trace_{index:02d}.npz', **records)
        if sha256(path) != hashes[str(path.resolve())]:
            raise RuntimeError('Checkpoint changed during evaluation')
        # Evaluation must not update learned weights or observation normalization.
        state = runner.alg.save()
        for key in ('actor_state_dict', 'critic_state_dict'):
            if not all(torch.equal(value.cpu(), saved[key][name].cpu()) for name, value in state[key].items()):
                raise AssertionError('Evaluation changed model state')
        results.append(result)
        print('CONTACT_EVALUATION '+json.dumps(result), flush=True)
    report = {'protocol': 'contact_full_reference_v1', 'ppo_updates': 0,
              'motion_sha256': sha256(a.motion_file), 'labels_sha256': sha256(a.labels),
              'force_threshold_N': a.force_threshold, 'seed': cfg.seed, 'reset_frame': 0,
              'spawned_collision_audit': collision_audit,
              'pushes': False, 'observation_noise': False,
              'autoreset_samples_excluded_after_first_failure': True,
              'slip_metric': 'velocity of estimated lowest cylinder point, conditional on actual and reference ground contact',
              'results': results,
              'limitations': ['Contact estimates are reference-derived, not human force measurements',
                             'Single training seed comparison does not establish statistical superiority',
                             'Metrics conditional on survival must be considered together with completion rate']}
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    exit_code = 0
except BaseException:
    import traceback
    traceback.print_exc()
finally:
    if env is not None:
        env.close()
    app.close(exit_code=exit_code)
