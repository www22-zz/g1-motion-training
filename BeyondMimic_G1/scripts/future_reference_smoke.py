"""Real-environment observation/clock checks; no PPO optimization occurs."""
import numpy as np
import torch
from future_reference import joint_delta_numpy, OBSERVATION_NAME


def smoke_check(env, wrapped, steps, settings, future):
    from whole_body_tracking.utils.checkpoint_runner import reset_motion_env
    command = env.command_manager.get_term('motion')
    q = command.motion.joint_pos.detach().cpu().numpy()
    dimension = future['dimension']
    n = len(q)
    starts = torch.tensor([0, n//3, max(0,n-22), n-2], device=env.device)
    starts = starts.repeat((env.num_envs+3)//4)[:env.num_envs]
    command.set_evaluation_starts(starts)
    obs = reset_motion_env(wrapped)
    maximum_error = 0.
    checks = 0
    for _ in range(steps+1):
        frame = command.time_steps.detach().cpu().numpy().copy()
        expected = np.stack([joint_delta_numpy(q, int(i), future['offsets_frames'], future['mode']=='on') for i in frame])
        for name, tensor in obs.items():
            assert torch.isfinite(tensor).all()
            error = float(np.abs(tensor[:, -dimension:].detach().cpu().numpy()-expected).max())
            maximum_error = max(maximum_error, error)
            assert error < 1e-6, (name, error)
        assert list(env.observation_manager.active_terms['policy'])[-1] == OBSERVATION_NAME
        assert list(env.observation_manager.active_terms['critic'])[-1] == OBSERVATION_NAME
        checks += 1
        if checks > steps: break
        before = command.time_steps.clone()
        obs, reward, _, _ = wrapped.step(torch.zeros((env.num_envs,env.action_manager.total_action_dim), device=env.device))
        assert torch.isfinite(reward).all()
        if settings['enabled']:
            sample = command.contact_snapshot
            assert torch.equal(sample['frame'], before), 'Contact reward clock was changed by the future observation'
            assert torch.equal(sample['target'], command.contact_mask[before])
    command.set_evaluation_starts(None)
    return dict(protocol='future_reference_smoke_v1', ppo_updates=0, future_reference=future,
                steps=steps, num_envs=env.num_envs, observation_checks=checks,
                observation_shapes={k:list(v.shape) for k,v in obs.items()},
                maximum_torch_numpy_error=maximum_error, terminal_reset_frames_tested=True,
                contact_phase_checks=steps if settings['enabled'] else 0)
