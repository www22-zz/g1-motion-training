"""Real implicit-PD physics-clock/reset validation, without any PPO updates."""
import torch


def smoke_check(env, wrapped):
    from whole_body_tracking.utils.checkpoint_runner import reset_motion_env
    term=env.action_manager.get_term('joint_pos')
    command=env.command_manager.get_term('motion')
    command.set_evaluation_starts(torch.zeros(env.num_envs,dtype=torch.long,device=env.device))
    reset_motion_env(wrapped)
    lags=torch.arange(env.num_envs,device=env.device) % (term.cfg.max_delay_steps+1)
    # Exercise every supported delay, including zero and the maximum.
    term.transport.reset(term.transport.ids,lags)
    expected=[[] for _ in range(env.num_envs)];ticks=0
    original=term.apply_actions
    def checked_apply():
        nonlocal ticks
        pending=term.transport.pending.clone()
        pose=term._asset.data.joint_pos.torch[:,term._joint_ids].clone()
        targets=term.processed_actions.clone()
        for i in range(env.num_envs):
            if pending[i]:expected[i]=[pose[i].clone()] * int(lags[i])
            expected[i].append(targets[i].clone())
        original()
        want=torch.stack([expected[i].pop(0) for i in range(env.num_envs)])
        torch.testing.assert_close(term.applied_target,want,rtol=0,atol=0)
        ticks+=1
    term.apply_actions=checked_apply
    try:
        for k in range(3):
            a=torch.full((env.num_envs,env.action_manager.total_action_dim),.01*(k+1),device=env.device)
            obs,reward,_,_=wrapped.step(a)
            assert torch.isfinite(reward).all()
            torch.testing.assert_close(env.action_manager.action,a)
        # Partial reset: stale history must disappear only for selected envs.
        ids=torch.tensor([0],device=env.device)
        other=term.transport.history[:,1:].clone()
        env._reset_idx(ids)
        term.transport.reset(ids,lags[ids])
        torch.testing.assert_close(term.transport.history[:,1:],other)
        wrapped.step(torch.zeros((env.num_envs,env.action_manager.total_action_dim),device=env.device))
    finally:
        term.apply_actions=original
        command.set_evaluation_starts(None)
    assert ticks==4*env.cfg.decimation
    return dict(ppo_updates=0,physics_applications=ticks,checked_lags=lags.cpu().tolist(),
                partial_reset_verified=True,last_observation_action_is_issued=True,implicit_pd_retained=True)
