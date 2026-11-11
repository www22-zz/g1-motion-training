"""Joint/root/contact observation and reward-clock checks; zero PPO updates."""
import numpy as np
import torch
from future_reference import joint_delta_numpy
from future_root_reference import root_vertical_numpy
from future_contact_reference import contact_window_numpy,OBSERVATION_NAME


def smoke_check(env,wrapped,steps,settings,future,root,contact):
    from whole_body_tracking.utils.checkpoint_runner import reset_motion_env
    command=env.command_manager.get_term('motion')
    q=command.motion.joint_pos.detach().cpu().numpy();n=len(q)
    idx=command.cfg.body_names.index(root['body_name'])
    h=command.motion.body_pos_w[:,idx,2].detach().cpu().numpy()
    v=command.motion.body_lin_vel_w[:,idx,2].detach().cpu().numpy()
    starts=torch.tensor([0,n//3,max(0,n-22),n-2],device=env.device).repeat((env.num_envs+3)//4)[:env.num_envs]
    command.set_evaluation_starts(starts);obs=reset_motion_env(wrapped);maximum=0.;checks=0
    mask=command.contact_mask.detach().cpu().numpy()
    weight=command.contact_weight.detach().cpu().numpy()
    dimension=future['dimension']+root['dimension']+contact['dimension']
    for _ in range(steps+1):
        frames=command.time_steps.detach().cpu().numpy()
        expected=np.stack([np.r_[joint_delta_numpy(q,int(i),future['offsets_frames'],future['mode']=='on'),
                    root_vertical_numpy(h,v,int(i),root['offsets_frames'],root['mode']=='on'),
                    contact_window_numpy(mask,weight,int(i),contact['offsets_frames'],contact['mode']=='on')] for i in frames])
        for name,tensor in obs.items():
            assert torch.isfinite(tensor).all()
            error=float(np.abs(tensor[:,-dimension:].detach().cpu().numpy()-expected).max())
            maximum=max(maximum,error);assert error<1e-6,(name,error)
        for name in ('policy','critic'):
            assert list(env.observation_manager.active_terms[name])[-3:]==['future_joint_pos','future_root_vertical',OBSERVATION_NAME]
        checks+=1
        if checks>steps:break
        before=command.time_steps.clone()
        obs,reward,_,_=wrapped.step(torch.zeros((env.num_envs,env.action_manager.total_action_dim),device=env.device))
        assert torch.isfinite(reward).all()
        if settings['enabled']:
            assert torch.equal(command.contact_snapshot['frame'],before)
            assert torch.equal(command.contact_snapshot['target'],command.contact_mask[before])
    command.set_evaluation_starts(None)
    return dict(protocol='contact_future_smoke_v1',ppo_updates=0,future_reference=future,future_root_reference=root,future_contact_reference=contact,
                steps=steps,num_envs=env.num_envs,observation_checks=checks,
                observation_shapes={k:list(v.shape) for k,v in obs.items()},maximum_torch_numpy_error=maximum,
                terminal_reset_frames_tested=True,contact_phase_checks=steps if settings['enabled'] else 0,
                physics_dt=env.cfg.sim.dt,control_dt=env.step_dt)
