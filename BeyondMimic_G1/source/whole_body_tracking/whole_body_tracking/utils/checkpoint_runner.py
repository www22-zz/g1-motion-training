"""Local PPO runner with atomic best/latest checkpoints and fixed motion evaluation.

Targets the installed RSL-RL 5 runner. Evaluation reuses the simulator, then
resets training episodes; checkpoints resume learning, not exact physics frames.
"""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import random
import signal
import tempfile
import time

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import check_nan


EVALUATION_PROTOCOL = 2


def reset_motion_env(env):
    """Refresh aligned targets after reset's physics forward, before reading obs.

    This does not advance reference time, take a physics step, or modify the
    adaptive sampling history. The initial observations from reset are stale.
    """
    env.reset()
    env.unwrapped.command_manager.get_term('motion').refresh_reference()
    return env.get_observations()


def requires_evaluation_upgrade(saved: dict, current: dict) -> bool:
    """Allow only the known reset fix when resuming an otherwise identical run."""
    if saved == current:
        return False
    upgraded = dict(saved)
    if upgraded.get('eval_protocol') == 1 and current.get('eval_protocol') == EVALUATION_PROTOCOL:
        upgraded['eval_protocol'] = EVALUATION_PROTOCOL
        if upgraded == current:
            return True
    raise ValueError('Resume settings do not match: keep the same motion, task, seed, environment count, evaluation settings and PPO configuration.')


def atomic_torch_save(payload: dict, target: Path) -> None:
    """Replace a complete checkpoint only after its temporary file is durable."""
    target.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f'.{target.name}.', suffix='.tmp', delete=False) as stream:
            name = stream.name
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, target)
        directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)


def evaluation_rank(metrics: dict) -> tuple[float, float, float]:
    values = (metrics['completion_rate'], metrics['mean_progress'], -metrics['mean_position_error'])
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Non-finite evaluation metrics; refusing to replace best.pt.')
    return values


def reconcile_checkpoint_ranking(evaluated: dict, signature: dict) -> dict:
    """Promote the measured winner to best.pt and update saved scoring metadata.

    evaluated maps checkpoint Paths to (complete payload, fresh metrics). All
    candidates must belong to the same run and use the current protocol. Keep
    best on an exact tie. Never substitute best's optimizer/state into last.
    """
    if not evaluated or signature.get('eval_protocol') != EVALUATION_PROTOCOL:
        raise ValueError('Re-ranking requires current-protocol evaluation results.')
    parents = {Path(path).parent for path in evaluated}
    if len(parents) != 1 or any(Path(path).name not in ('best.pt', 'last.pt') for path in evaluated):
        raise ValueError('Re-rank only best.pt/last.pt in one run directory.')
    for payload, metrics in evaluated.values():
        if (payload.get('infos') or {}).get('checkpoint_version') != 1:
            raise ValueError('Use complete local checkpoints.')
        requires_evaluation_upgrade(payload['infos']['signature'], signature)
        evaluation_rank(metrics)
    ordered = sorted(evaluated, key=lambda path: Path(path).name != 'best.pt')
    winner = max(ordered, key=lambda path: evaluation_rank(evaluated[path][1]))
    winner_data, winner_metrics = evaluated[winner]
    winner_iteration = winner_data['infos']['completed_iterations']

    def refreshed(payload):
        result = dict(payload)
        result['infos'] = copy.deepcopy(payload['infos'])
        result['infos'].update(signature=copy.deepcopy(signature),
            best_metrics=copy.deepcopy(winner_metrics), best_iteration=winner_iteration,
            last_eval_iteration=payload['infos']['completed_iterations'])
        return result

    directory = next(iter(parents))
    # Each replacement is atomic. Write best first so a partial update can be
    # rechecked from the remaining old-protocol last checkpoint on next resume.
    atomic_torch_save(refreshed(winner_data), directory / 'best.pt')
    for path, (payload, _) in evaluated.items():
        if Path(path).name == 'last.pt':
            atomic_torch_save(refreshed(payload), Path(path))
    return {'best_iteration': winner_iteration, 'best_metrics': copy.deepcopy(winner_metrics)}


def rng_state() -> dict:
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


def restore_rng(state: dict) -> None:
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def _skip_event(*args, **kwargs) -> None:
    """Disable external pushes during the fixed evaluation only."""


class LocalCheckpointRunner(OnPolicyRunner):
    def __init__(self, *args, signature: dict, save_interval: int = 50,
                 eval_interval: int = 100, eval_envs: int = 32, eval_seed: int = 12345, **kwargs):
        super().__init__(*args, **kwargs)
        self.signature = signature
        self.save_interval = save_interval
        self.eval_interval = eval_interval
        self.eval_envs = min(eval_envs, self.env.num_envs)
        self.eval_seed = eval_seed
        self.best_metrics = None
        self.best_iteration = None
        self.stop_requested = False
        self.last_saved_iteration = None
        self.last_eval_iteration = None
        self._past_training_time = 0.0
        self.adaptive = None
        if signature.get('adaptive_tolerance'):
            from whole_body_tracking.utils.adaptive_tolerance import AdaptiveTolerance
            from whole_body_tracking.utils.motion_activity import infer_activity
            self.adaptive = AdaptiveTolerance(signature['adaptive_tolerance'])
            command = self.env.unwrapped.command_manager.get_term('motion')
            with np.load(command.cfg.motion_file) as reference:
                moving = infer_activity(reference)['moving']
            self.activity_moving = torch.as_tensor(moving, device=self.env.device)
            self.apply_tolerance()

    def apply_tolerance(self):
        if self.adaptive is not None:
            manager = self.env.unwrapped.reward_manager
            cfg = copy.deepcopy(manager.get_term_cfg('motion_body_pos'))
            cfg.params['std'] = self.adaptive.std
            manager.set_term_cfg('motion_body_pos', cfg)

    def restore_tolerance(self, infos):
        if self.adaptive is not None:
            if 'adaptive_tolerance_state' not in infos:
                raise ValueError('Adaptive checkpoint is missing controller state')
            self.adaptive.load_state_dict(infos['adaptive_tolerance_state'])
            self.apply_tolerance()

    def request_stop(self, signum, frame) -> None:
        if not self.stop_requested:
            print('STOP_REQUESTED: finishing the current update, then saving last.pt.', flush=True)
        self.stop_requested = True

    def _checkpoint(self, name: str) -> None:
        for model in (self.alg.actor, self.alg.critic):
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError('Non-finite parameters; previous checkpoint has been preserved.')
        command = self.env.unwrapped.command_manager.get_term('motion')
        writer = self.logger.writer
        payload = self.alg.save()
        payload['iter'] = self.current_learning_iteration
        payload['infos'] = {
            'checkpoint_version': 1,
            'completed_iterations': self.current_learning_iteration,
            'signature': self.signature,
            'best_metrics': self.best_metrics,
            'best_iteration': self.best_iteration,
            'last_eval_iteration': self.last_eval_iteration,
            'learning_rate': self.alg.learning_rate,
            'rng_state': rng_state(),
            'motion_sampler': command.bin_failed_count.detach().cpu(),
            'total_timesteps': self.logger.tot_timesteps,
            'total_time': self._past_training_time + self.logger.tot_time,
            'wandb_run_id': getattr(writer, 'run_id', None),
            'wandb_entity': getattr(writer, 'run_entity', None),
            'wandb_project': getattr(writer, 'project_name', None),
        }
        if self.adaptive is not None:
            payload['infos']['adaptive_tolerance_state'] = self.adaptive.state_dict()
        path = Path(self.logger.log_dir) / name
        atomic_torch_save(payload, path)
        if name == 'last.pt':
            self.last_saved_iteration = self.current_learning_iteration
        print(f'CHECKPOINT_SAVED {name} completed_iterations={self.current_learning_iteration}', flush=True)
        self.logger.save_model(str(path), self.current_learning_iteration)

    def load_resume(self, path: str) -> None:
        data = torch.load(path, map_location='cpu', weights_only=False)
        infos = data.get('infos') or {}
        if infos.get('checkpoint_version') != 1:
            raise ValueError('Use a best.pt/last.pt generated by this entry; old compatibility models are not resumable here.')
        upgrade_evaluation = requires_evaluation_upgrade(infos.get('signature') or {}, self.signature)
        if upgrade_evaluation:
            evaluated = {}
            try:
                for name in ('best.pt', 'last.pt'):
                    candidate_path = Path(path).parent / name
                    if not candidate_path.is_file():
                        continue
                    candidate = torch.load(candidate_path, map_location='cpu', weights_only=False)
                    requires_evaluation_upgrade(candidate['infos']['signature'], self.signature)
                    self.alg.load(candidate, {'actor': True, 'critic': True}, strict=True)
                    metrics = self.evaluate()
                    if metrics is None:
                        raise RuntimeError('Evaluation migration was interrupted.')
                    evaluated[candidate_path] = candidate, metrics
            finally:
                self.alg.load(data, {'actor': True, 'critic': True}, strict=True)
            result = reconcile_checkpoint_ranking(evaluated, self.signature)
            print(f'EVALUATION_BASELINE_RECHECKED protocol={EVALUATION_PROTOCOL} result={result}', flush=True)
            # best.pt may now hold the other candidate; load the complete selected
            # resume file, including its own optimizer, normalizers and RNG state.
            data = torch.load(path, map_location='cpu', weights_only=False)
            infos = data['infos']
        super().load(path, map_location=self.device)
        self.current_learning_iteration = infos['completed_iterations']
        self.alg.learning_rate = infos['learning_rate']
        self.best_metrics = infos['best_metrics']
        self.best_iteration = infos['best_iteration']
        self.last_eval_iteration = infos['last_eval_iteration']
        self.logger.tot_timesteps = infos['total_timesteps']
        self._past_training_time = infos['total_time']
        if getattr(self, 'adaptive', None) is not None:
            self.restore_tolerance(infos)
        command = self.env.unwrapped.command_manager.get_term('motion')
        command.bin_failed_count.copy_(infos['motion_sampler'].to(command.device))
        restore_rng(infos['rng_state'])
        self.last_saved_iteration = self.current_learning_iteration
        print(f'RESUME_LOADED completed_iterations={self.current_learning_iteration} optimizer_states={len(self.alg.optimizer.state)}', flush=True)

    @torch.inference_mode()
    def evaluate(self) -> dict | None:
        """Evaluate fixed reference segments, excluding restarts after a failure.

        Startup robot randomizations remain fixed by the run seed. Initial pose
        jitter and external pushes are disabled; observation noise uses a fixed
        RNG seed. No optimizer or observation-normalizer updates occur here.
        """
        from whole_body_tracking.utils.motion_activity import infer_activity, ActivityStatistics
        raw = self.env.unwrapped
        command = raw.command_manager.get_term('motion')
        with np.load(command.cfg.motion_file, allow_pickle=False) as reference:
            activity = infer_activity(reference)
        activity_stats = ActivityStatistics(activity['moving'])
        saved_rng = rng_state()
        sampler = command.bin_failed_count.clone()
        failed = command._current_bin_failed.clone()
        duration = raw.cfg.episode_length_s
        push = raw.event_manager.get_term_cfg('push_robot')
        disabled_push = copy.deepcopy(push)
        disabled_push.func = _skip_event
        n = self.eval_envs
        starts = torch.zeros(self.env.num_envs, dtype=torch.long, device=raw.device)
        starts[:n] = torch.linspace(0, (command.motion.time_step_total - 2) // 2, n, device=raw.device).long()
        horizon = command.motion.time_step_total - 1 - starts[:n]
        alive = torch.ones(n, dtype=torch.bool, device=raw.device)
        completed = torch.zeros_like(alive)
        steps = torch.zeros(n, device=raw.device)
        error_sum = torch.zeros(n, device=raw.device)
        error_count = torch.zeros(n, device=raw.device)
        first_step_failures = 0
        try:
            random.seed(self.eval_seed)
            np.random.seed(self.eval_seed)
            torch.manual_seed(self.eval_seed)
            command.set_evaluation_starts(starts)
            raw.cfg.episode_length_s = (command.motion.time_step_total + 1) * raw.step_dt
            raw.event_manager.set_term_cfg('push_robot', disabled_push)
            self.alg.eval_mode()
            obs = reset_motion_env(self.env)
            policy = self.alg.get_policy()
            for step_index in range(int(horizon.max().item())):
                if self.stop_requested:
                    return None
                action = policy(obs.to(self.device))
                reference_frames = command.time_steps[:n].clone()
                obs, reward, done, _ = self.env.step(action.to(raw.device))
                check_nan(obs, reward, done)
                if step_index == 0:
                    first_step_failures = int(done[:n].sum().item())
                valid = alive & ~done[:n].bool()
                # Metrics are refreshed before the command advances its frame.
                error = command.metrics['error_body_pos'][:n]
                # Failure frames may already have been reset: count the failure
                # at its commanded phase, never treat reset pose error as success.
                selected = alive.cpu().numpy()
                activity_stats.add(reference_frames.cpu().numpy()[selected],
                    error.cpu().numpy()[selected],
                    command.metrics['error_body_pos_mse'][:n].cpu().numpy()[selected],
                    done[:n].bool().cpu().numpy()[selected])
                error_sum[valid] += error[valid]
                error_count[valid] += 1
                steps[valid] += 1
                completed |= valid & (steps >= horizon)
                alive &= ~done[:n].bool() & ~completed
                if not alive.any():
                    break
            # Failed episodes are penalized by completion/progress. Report
            # actual measured tracking error, without artificial meter penalties.
            valid_samples = error_count.sum()
            mean_error = error_sum.sum() / valid_samples.clamp_min(1)
            result = {
                'completion_rate': float(completed.float().mean().item()),
                'mean_progress': float((steps / horizon).mean().item()),
                'mean_position_error': float(mean_error.item()),
                'valid_tracking_samples': int(valid_samples.item()),
                'first_step_failures': first_step_failures,
                **activity_stats.summary(),
            }
            evaluation_rank(result)
            return result
        finally:
            command.set_evaluation_starts(None)
            raw.cfg.episode_length_s = duration
            raw.event_manager.set_term_cfg('push_robot', push)
            self.alg.train_mode()
            restore_rng(saved_rng)
            # Reset episodes after evaluation. Evaluation steps never enter PPO
            # storage or the training reward/normalizer statistics.
            raw.termination_manager.terminated.zero_()
            raw.termination_manager.time_outs.zero_()
            reset_motion_env(self.env)
            command.bin_failed_count.copy_(sampler)
            command._current_bin_failed.copy_(failed)
            self.logger.cur_reward_sum.zero_()
            self.logger.cur_episode_length.zero_()
            self.logger.ep_extras.clear()
            raw.extras['log'] = {}

    def learn_until(self, target_iterations: int) -> None:
        """Target is the TOTAL completed iteration count, including resumed work."""
        if target_iterations <= self.current_learning_iteration:
            print(f'TARGET_ALREADY_REACHED completed_iterations={self.current_learning_iteration}', flush=True)
            return
        if self.is_distributed:
            raise ValueError('This local checkpoint/evaluation entry supports a single GPU.')
        old_handlers = {sig: signal.signal(sig, self.request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        start_it = self.current_learning_iteration
        self.alg.train_mode()
        try:
            self.logger.init_logging_writer()
            self.env.unwrapped.command_manager.get_term('motion').refresh_reference()
            obs = self.env.get_observations().to(self.device)
            while self.current_learning_iteration < target_iterations and not self.stop_requested:
                if self.adaptive is not None:
                    command = self.env.unwrapped.command_manager.get_term('motion')
                    counts = torch.zeros(len(self.activity_moving), device=self.env.device)
                    sums = torch.zeros_like(counts)
                    failed_count = torch.zeros((), device=self.env.device)
                start = time.perf_counter()
                with torch.inference_mode():
                    for _ in range(self.cfg['num_steps_per_env']):
                        actions = self.alg.act(obs)
                        if self.adaptive is not None:
                            phase = command.time_steps.clone()
                        obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                        if self.adaptive is not None:
                            valid = ~dones.bool()
                            counts.scatter_add_(0, phase[valid], torch.ones_like(phase[valid], dtype=counts.dtype))
                            sums.scatter_add_(0, phase[valid], command.metrics['error_body_pos_mse'][valid])
                            timeouts = extras.get('time_outs', torch.zeros_like(dones)).bool()
                            failed_count += (dones.bool() & ~timeouts).sum()
                        check_nan(obs, rewards, dones)
                        obs = obs.to(self.device)
                        rewards, dones = rewards.to(self.device), dones.to(self.device)
                        self.alg.process_env_step(obs, rewards, dones, extras)
                        self.logger.process_env_step(rewards, dones, extras, None)
                    collect_time = time.perf_counter() - start
                    start = time.perf_counter()
                    self.alg.compute_returns(obs)
                losses = self.alg.update()
                learn_time = time.perf_counter() - start
                self.current_learning_iteration += 1
                completed = self.current_learning_iteration
                if self.adaptive is not None:
                    seen = self.activity_moving & (counts > 0)
                    coverage = float(seen.sum().item()/max(1, self.activity_moving.sum().item()))
                    mse = float((sums[seen]/counts[seen]).mean().item()) if seen.any() else None
                    failures = float(failed_count.item()/(self.env.num_envs*self.cfg['num_steps_per_env']))
                    self.adaptive.step(mse, coverage, failures, completed)
                    self.apply_tolerance()
                    for key, value in dict(body_position_std=self.adaptive.std,
                        moving_mse_ema=self.adaptive.ema_mse, moving_coverage=coverage,
                        failure_fraction=failures, eval_ready=int(self.adaptive.eval_ready)).items():
                        self.logger.writer.add_scalar('Tolerance/'+key, value, completed-1)
                self.logger.log(
                    it=completed - 1, start_it=start_it, total_it=target_iterations,
                    collect_time=collect_time, learn_time=learn_time, loss_dict=losses,
                    learning_rate=self.alg.learning_rate, action_std=self.alg.get_policy().output_std,
                    rnd_weight=None,
                )
                if completed == 1 or completed % self.save_interval == 0:
                    self._checkpoint('last.pt')
                should_eval = (self.best_metrics is None or completed % self.eval_interval == 0
                               or completed == target_iterations)
                if should_eval and not self.stop_requested:
                    metrics = self.evaluate()
                    obs = self.env.get_observations().to(self.device)
                    if metrics is not None:
                        if self.adaptive is not None:
                            self.adaptive.observe_evaluation(metrics)
                        self.last_eval_iteration = completed
                        print(f'EVALUATION completed_iterations={completed} metrics={metrics}', flush=True)
                        for key, value in metrics.items():
                            self.logger.writer.add_scalar(f'Eval/{key}', value, completed - 1)
                        self.logger.writer.add_scalar('Eval/protocol', EVALUATION_PROTOCOL, completed - 1)
                        if self.best_metrics is None or evaluation_rank(metrics) > evaluation_rank(self.best_metrics):
                            self.best_metrics, self.best_iteration = metrics, completed
                            self._checkpoint('best.pt')
                        # Persist the best-model bookkeeping for the next resume.
                        self._checkpoint('last.pt')
            if self.last_saved_iteration != self.current_learning_iteration:
                self._checkpoint('last.pt')
            print(f'TRAINING_FINISHED completed_iterations={self.current_learning_iteration} stopped={self.stop_requested}', flush=True)
        finally:
            if self.logger.writer is not None:
                writer = self.logger.writer
                writer.flush()
                self.logger.stop_logging_writer()
                writer.close()
                self.logger.writer = None
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
