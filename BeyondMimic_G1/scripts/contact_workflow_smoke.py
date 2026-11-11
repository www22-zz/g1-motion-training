"""Regular-entry environment validation; no policy or PPO update is created."""
import numpy as np
import torch


def smoke_check(env, wrapped, steps, settings):
    from whole_body_tracking.utils.checkpoint_runner import reset_motion_env
    command=env.command_manager.get_term('motion')
    starts=torch.zeros(env.num_envs,dtype=torch.long,device=env.device)
    if settings['enabled']:
        with np.load(settings['labels']) as labels:
            heights=labels['sole_clearance_m']
        choices=[0,int(heights[:,0].argmax()),int(heights[:,1].argmax()),int(heights.min(1).argmax())]
        starts[:]=torch.tensor([choices[i%4] for i in range(env.num_envs)],device=env.device)
    command.set_evaluation_starts(starts)
    obs=reset_motion_env(wrapped)
    shapes={name:list(value.shape) for name,value in obs.items()}
    for _ in range(steps):
        frame=command.time_steps.clone()
        obs,reward,_,_=wrapped.step(torch.zeros((env.num_envs,env.action_manager.total_action_dim),device=env.device))
        assert torch.isfinite(reward).all()
        assert all(torch.isfinite(value).all() for value in obs.values())
        if settings['enabled']:
            sample=command.contact_snapshot
            assert torch.equal(sample['frame'],frame), 'Contact reference frame advanced before reward'
            assert torch.equal(sample['target'],command.contact_mask[frame])
            assert torch.isfinite(sample['mismatch']).all()
    command.set_evaluation_starts(None)
    return {'protocol':'regular_contact_smoke_v1','ppo_updates':0,'steps':steps,
            'num_envs':env.num_envs,'contact_supervision':settings,
            'observation_shapes':shapes,'contact_phase_checks':steps if settings['enabled'] else 0}
