"""Per-environment observation adapter after native noise, before PPO normalization.

The placeholder declares the Gym shape only. The manager adapter replaces it
using the SAME current noisy observation; it never recomputes clean past states.
"""
import torch
from isaaclab.envs import ManagerBasedRLEnv
from whole_body_tracking.utils.actor_history import TorchActorHistory,BASE_DIM


def history_placeholder(env):
    return torch.zeros((env.num_envs,372),device=env.device)


class HistoryTrackingEnv(ManagerBasedRLEnv):
    def load_managers(self):
        super().load_managers()
        self.actor_history=TorchActorHistory(self.num_envs,self.cfg.actor_history_spec['mode'],self.device)
        manager=self.observation_manager
        original=manager.compute_group
        def compute_group(group_name,update_history=False):
            if group_name!='policy':return original(group_name,update_history=update_history)
            tick=int(self._sim_step_counter//self.cfg.decimation)
            if self.actor_history.ready(tick):return self.actor_history.cached.clone()
            current=original(group_name,update_history=update_history)[:,:BASE_DIM]
            if update_history:return self.actor_history.observe(current,tick)
            # Terminal observations can be requested before command/reset updates.
            # Keep these read-only, so the final regular step commits once.
            return self.actor_history.preview(current)
        manager.compute_group=compute_group
        command=self.command_manager.get_term('motion')
        resample=command._resample_command
        def resample_and_clear(env_ids):
            resample(env_ids)
            if len(env_ids):self.actor_history.reset(env_ids)
        command._resample_command=resample_and_clear

    def _reset_idx(self,env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self,'actor_history'):self.actor_history.reset(env_ids)
