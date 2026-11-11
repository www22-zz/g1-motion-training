"""Real history/noise/clock/reset checks; never updates PPO."""
import numpy as np
import torch
from future_reference import joint_delta_numpy
from future_root_reference import root_vertical_numpy
from future_contact_reference import contact_window_numpy


def smoke_check(env,wrapped,steps,settings,future,root,contact,history):
    from whole_body_tracking.utils.checkpoint_runner import reset_motion_env
    command=env.command_manager.get_term('motion');bank=env.actor_history
    q=command.motion.joint_pos.detach().cpu().numpy();n=len(q);idx=command.cfg.body_names.index(root['body_name'])
    h=command.motion.body_pos_w[:,idx,2].cpu().numpy();v=command.motion.body_lin_vel_w[:,idx,2].cpu().numpy()
    mask=command.contact_mask.cpu().numpy();weight=command.contact_weight.cpu().numpy()
    choices=[0,n//3,n-2,n//2]
    starts=torch.tensor([choices[i%4] for i in range(env.num_envs)],device=env.device)
    command.set_evaluation_starts(starts);obs=reset_motion_env(wrapped)
    checks=0;resamples=0;max_error=0.
    for k in range(steps+1):
        policy=obs['policy'];assert policy.shape==(env.num_envs,672) and obs['critic'].shape==(env.num_envs,426)
        assert torch.isfinite(policy).all() and torch.isfinite(obs['critic']).all()
        torch.testing.assert_close(bank.frames[:,-1],policy[:,67:160],rtol=0,atol=0)
        past=(bank.frames[:,:4] if history['mode']=='on' else policy[:,None,67:160].expand(-1,4,-1))
        torch.testing.assert_close(policy[:,300:],past.reshape(env.num_envs,-1),rtol=0,atol=0)
        frames=command.time_steps.cpu().numpy()
        expected=np.stack([np.r_[joint_delta_numpy(q,int(i),future['offsets_frames'],future['mode']=='on'),
                        root_vertical_numpy(h,v,int(i),root['offsets_frames'],root['mode']=='on'),
                        contact_window_numpy(mask,weight,int(i),contact['offsets_frames'],contact['mode']=='on')] for i in frames])
        for actual in (policy[:,160:300],obs['critic'][:,-140:]):
            err=float(np.abs(actual.cpu().numpy()-expected).max());assert err<1e-6;max_error=max(max_error,err)
        before=bank.snapshot();cached=policy.clone();rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        reread=env.observation_manager.compute()['policy']
        torch.testing.assert_close(reread,cached,rtol=0,atol=0);torch.testing.assert_close(bank.frames,before,rtol=0,atol=0)
        if rng:assert all(torch.equal(a,b) for a,b in zip(rng,torch.cuda.get_rng_state_all()))
        checks+=1
        if k==steps:break
        old_frames=command.time_steps.clone();old_history=bank.snapshot()
        actions=torch.full((env.num_envs,env.action_manager.total_action_dim),.01*(k%3),device=env.device)
        obs,reward,done,_=wrapped.step(actions);assert torch.isfinite(reward).all()
        reset=(command.time_steps!=old_frames+1)|done.bool()
        resamples+=int(reset.sum().item())
        expected_frames=torch.cat([old_history[:,1:],obs['policy'][:,None,67:160]],dim=1)
        expected_frames[reset]=obs['policy'][reset,None,67:160].expand(-1,5,-1)
        torch.testing.assert_close(bank.frames,expected_frames,rtol=0,atol=0)
        assert torch.equal(command.contact_snapshot['frame'],old_frames)
    # Read-only terminal preview must not pre-commit the next control sample.
    old_counter=env._sim_step_counter;before=bank.snapshot()
    try:
        env._sim_step_counter+=env.cfg.decimation
        env.observation_manager.compute_group('policy',update_history=False)
        torch.testing.assert_close(bank.frames,before,rtol=0,atol=0)
    finally:env._sim_step_counter=old_counter
    # Explicit partial reset, followed by new pose forward and a single commit.
    untouched=bank.snapshot()[1:].clone();ids=torch.tensor([0],device=env.device)
    env._reset_idx(ids);env.scene.write_data_to_sim();env.sim.forward()
    new=env.observation_manager.compute(update_history=True)['policy']
    torch.testing.assert_close(bank.frames[1:],untouched,rtol=0,atol=0)
    torch.testing.assert_close(bank.frames[0],new[0,None,67:160].expand(5,-1),rtol=0,atol=0)
    command.set_evaluation_starts(None)
    return dict(protocol='actor_history_smoke_v1',ppo_updates=0,steps=steps,num_envs=env.num_envs,
                observation_shapes={'policy':list(obs['policy'].shape),'critic':list(obs['critic'].shape)},
                actor_history=history,history_checks=checks,observed_resets_or_reference_jumps=resamples,
                partial_reset_verified=True,read_only_queries_preserve_history_and_noise=True,
                terminal_preview_read_only=True,maximum_reference_error=max_error,
                physics_dt=env.cfg.sim.dt,control_dt=env.step_dt)
