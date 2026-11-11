"""Small real-environment PPO compatibility witness, never an expert training run."""
import copy
import math
import torch


def check_actor(runner, wrapped, train_cfg):
    from play_mujoco import PortableActor
    alg = runner.alg
    initial = {k: v.detach().clone() for k, v in alg.actor.state_dict().items()}
    obs = wrapped.get_observations()
    alg.train_mode()
    with torch.inference_mode():
        for _ in range(runner.cfg['num_steps_per_env']):
            actions = alg.act(obs)
            obs, rewards, dones, extras = wrapped.step(actions)
            alg.process_env_step(obs, rewards, dones, extras)
        alg.compute_returns(obs)
    losses = alg.update()
    assert all(math.isfinite(float(value)) for value in losses.values())
    assert all(torch.isfinite(v).all() for v in alg.actor.state_dict().values())
    state = alg.actor.state_dict()
    encoder_changed = any(not torch.equal(v, initial[k]) for k, v in state.items()
                          if k.startswith('history_encoder.'))
    projection_changed = not torch.equal(state['history_projection.weight'], initial['history_projection.weight'])
    assert encoder_changed and projection_changed, 'PPO failed to learn through the history branch'
    alg.eval_mode()
    with torch.inference_mode():
        expected = alg.actor(obs).cpu()
        config = {'class_name': 'whole_body_tracking.utils.rsl_temporal_history:TemporalHistoryModel',
                  'hidden_dims': [512, 256, 128], 'activation': 'elu', 'obs_normalization': True,
                  'encoder_spec': copy.deepcopy(alg.actor.encoder_spec)}
        portable = PortableActor({k: v.cpu() for k, v in state.items()}, config)
        actual = portable(obs['policy'].cpu())
    error = float((expected - actual).abs().max())
    assert error < 2e-4
    payload = copy.deepcopy(alg.save())
    # Restore into a fresh runner, exactly as normal resume does. Native RSL
    # normalization updates can create inference buffers in the running actor.
    from rsl_rl.runners import OnPolicyRunner
    restored = OnPolicyRunner(wrapped, copy.deepcopy(train_cfg), log_dir=None, device=runner.device)
    restored.alg.load(payload, None, strict=True)
    for group, attr in [('actor_state_dict', 'actor'), ('critic_state_dict', 'critic')]:
        for k, value in getattr(restored.alg, attr).state_dict().items():
            torch.testing.assert_close(value, payload[group][k], rtol=0, atol=0)
    assert len(restored.alg.optimizer.state) == len(payload['optimizer_state_dict']['state']) > 0
    return dict(validation_only=True, ppo_compatibility_updates=1,
                expert_training_updates=0, losses={k: float(v) for k, v in losses.items()},
                encoder_changed=encoder_changed, projection_changed=projection_changed,
                strict_optimizer_roundtrip=True, maximum_portable_action_error=error)
