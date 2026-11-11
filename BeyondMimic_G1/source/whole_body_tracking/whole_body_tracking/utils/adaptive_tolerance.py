"""Checkpointable, bounded tracking-width curriculum (std, not MSE units)."""
import math

DEFAULTS = dict(initial_std=.3, minimum_std=.1, ema_alpha=.02,
                max_std_drop=.005, minimum_iteration=50, completion_threshold=.95,
                coverage_threshold=.95, successful_evaluations=2,
                static_mse_ratio=1.5, static_mse_slack=.0001,
                rollout_failure_threshold=.01)


class AdaptiveTolerance:
    def __init__(self, config=None):
        self.config = {**DEFAULTS, **(config or {})}
        if set(self.config) != set(DEFAULTS) or not all(math.isfinite(v) for v in self.config.values()):
            raise ValueError('Invalid adaptive tolerance configuration')
        c = self.config
        if not (0 < c['minimum_std'] <= c['initial_std'] and 0 < c['ema_alpha'] <= 1
                and 0 < c['max_std_drop'] < 1 and 0 < c['coverage_threshold'] <= 1
                and 0 < c['completion_threshold'] <= 1 and c['successful_evaluations'] >= 1
                and c['minimum_iteration'] >= 0 and c['static_mse_ratio'] >= 1
                and c['static_mse_slack'] >= 0 and 0 <= c['rollout_failure_threshold'] <= 1):
            raise ValueError('Invalid adaptive tolerance bounds')
        self.std = c['initial_std']
        self.ema_mse = self.std**2
        self.good_evaluations = 0
        self.eval_ready = False
        self.best_static_mse = None
        self.updates = 0

    def observe_evaluation(self, metrics):
        c = self.config
        moving = metrics.get('moving_reference_frames', 0) > 0
        static = metrics.get('static_reference_frames', 0) > 0
        ready = (moving and metrics.get('completion_rate', 0) >= c['completion_threshold']
                 and metrics.get('moving_frame_coverage', 0) >= c['coverage_threshold']
                 and math.isfinite(metrics.get('moving_position_mse_m2', math.nan)))
        if static:
            value = metrics.get('static_position_mse_m2', math.nan)
            ready = (ready and math.isfinite(value)
                     and metrics.get('static_frame_coverage', 0) >= c['coverage_threshold']
                     and metrics.get('static_failures', 0) == 0
                     and (self.best_static_mse is None or value <=
                          self.best_static_mse*c['static_mse_ratio']+c['static_mse_slack']))
            if ready:
                self.best_static_mse = value if self.best_static_mse is None else min(value, self.best_static_mse)
        self.good_evaluations = self.good_evaluations+1 if ready else 0
        self.eval_ready = self.good_evaluations >= c['successful_evaluations']

    def step(self, mse, coverage, failure_fraction, iteration):
        c = self.config
        valid = (mse is not None and math.isfinite(mse) and mse >= 0
                 and math.isfinite(coverage) and coverage >= c['coverage_threshold']
                 and math.isfinite(failure_fraction) and failure_fraction <= c['rollout_failure_threshold'])
        if valid:
            self.ema_mse = (1-c['ema_alpha'])*self.ema_mse+c['ema_alpha']*mse
        if valid and self.eval_ready and iteration >= c['minimum_iteration']:
            target = max(c['minimum_std'], math.sqrt(self.ema_mse))
            self.std = max(self.std*(1-c['max_std_drop']), min(self.std, target))
        self.updates += 1
        return self.std

    def state_dict(self):
        return {k: v.copy() if isinstance(v, dict) else v for k, v in vars(self).items()}

    def load_state_dict(self, state):
        if set(state) != set(vars(self)) or state['config'] != self.config:
            raise ValueError('Adaptive controller configuration/state differs')
        if not (self.config['minimum_std'] <= state['std'] <= self.config['initial_std']
                and math.isfinite(state['ema_mse']) and state['ema_mse'] >= 0
                and state['updates'] >= 0 and state['good_evaluations'] >= 0
                and (state['best_static_mse'] is None or
                     math.isfinite(state['best_static_mse']) and state['best_static_mse'] >= 0)):
            raise ValueError('Invalid adaptive controller checkpoint')
        self.__dict__.update(state)
