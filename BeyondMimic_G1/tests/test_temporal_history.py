"""Architecture, gradient, deployment and saved-recipe invariants for run_008."""
import copy
import io
from pathlib import Path
import sys
import unittest
import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'source/whole_body_tracking'))
from temporal_history_workflow import resolve, validate_signature, actor_config
from whole_body_tracking.utils.rsl_temporal_history import TemporalHistoryModel
from temporal_history import normalize_received, MODEL_CLASS
from play_mujoco import PortableActor

torch.set_num_threads(1)


def config():
    return dict(hidden_dims=[512, 256, 128], activation='elu', obs_normalization=True,
                distribution_cfg={'class_name': 'GaussianDistribution', 'init_std': 1.0, 'std_type': 'scalar'})


def inputs(n=8):
    return TensorDict({'policy': torch.randn(n, 672)}, batch_size=[n])


def model(obs):
    return TemporalHistoryModel(obs, {'actor': ['policy']}, 'actor', 29,
                                encoder_spec=resolve(), **config())


class TemporalHistoryTests(unittest.TestCase):
    def test_initial_policy_and_rng_match_the_current_only_architecture(self):
        obs = inputs()
        torch.manual_seed(42)
        baseline = MLPModel(TensorDict({'policy': obs['policy'][:, :300]}, batch_size=[8]),
                            {'actor': ['policy']}, 'actor', 29, **config())
        after_baseline = torch.get_rng_state().clone()
        torch.manual_seed(42)
        actor = model(obs)
        self.assertTrue(torch.equal(after_baseline, torch.get_rng_state()))
        for k, v in baseline.mlp.state_dict().items():
            torch.testing.assert_close(v, actor.mlp.state_dict()[k], rtol=0, atol=0)
        current = TensorDict({'policy':obs['policy'][:, :300]}, batch_size=[8])
        torch.testing.assert_close(baseline(current), actor(obs), rtol=0, atol=0)
        torch.testing.assert_close(actor.history_projection.weight, torch.zeros(512, 32))

    def test_temporal_slots_share_current_statistics_and_normalizer_counts_once(self):
        obs = inputs()
        obs['policy'][:, 300:] = obs['policy'][:, None, 67:160].expand(-1, 4, -1).flatten(1)
        actor = model(obs)
        actor.update_normalization(obs)
        self.assertEqual(int(actor.obs_normalizer.count), 8)
        latent = actor.get_latent(obs)
        torch.testing.assert_close(latent[:, 300:].reshape(8, 4, 93),
                                   latent[:, None, 67:160].expand(-1, 4, -1))
        actor.eval()
        before = actor.obs_normalizer.count.clone()
        actor.update_normalization(obs)
        self.assertTrue(torch.equal(before, actor.obs_normalizer.count))

    def test_history_branch_receives_gradients_and_becomes_order_sensitive(self):
        obs = inputs(16); actor = model(obs)
        before = copy.deepcopy(actor.history_encoder.state_dict())
        opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
        target = torch.randn(16, 29)
        for _ in range(3):
            opt.zero_grad(); loss = (actor(obs)-target).square().mean();loss.backward();opt.step()
        self.assertTrue(any(not torch.equal(v, before[k]) for k, v in actor.history_encoder.state_dict().items()))
        swapped = obs.clone();swapped['policy'][:, 300:] = obs['policy'][:, 300:].reshape(16, 4, 93).flip(1).flatten(1)
        self.assertGreater(float((actor(obs)-actor(swapped)).abs().max().detach()), 1e-7)

    def test_native_portable_and_scripted_actor_agree_after_learning(self):
        obs = inputs(); actor = model(obs);actor.update_normalization(obs)
        with torch.no_grad(): actor.history_projection.weight.normal_(std=.02)
        actor.eval();cfg=actor_config({'class_name':'MLPModel', **config()}, resolve())
        portable=PortableActor(actor.state_dict(),cfg)
        actual=actor(obs)
        torch.testing.assert_close(actual,portable(obs['policy']),rtol=1e-6,atol=1e-6)
        scripted=torch.jit.script(actor.as_jit());stream=io.BytesIO();torch.jit.save(scripted,stream);stream.seek(0)
        loaded=torch.jit.load(stream)
        torch.testing.assert_close(actual,loaded(obs['policy']),rtol=1e-6,atol=1e-6)
        restored=model(obs);restored.load_state_dict(actor.state_dict(),strict=True)
        torch.testing.assert_close(actual,restored(obs),rtol=0,atol=0)

    def test_portable_requires_real_encoder_weights(self):
        actor=model(inputs());state=actor.state_dict();del state['history_encoder.0.weight']
        with self.assertRaises(RuntimeError):
            PortableActor(state,actor_config({'class_name':'MLPModel',**config()},resolve()))

    def test_saved_architecture_and_resume_recipe_are_strict(self):
        spec=resolve();cfg=actor_config({'class_name':'MLPModel',**config()},spec)
        signature={'actor':cfg,'actor_history':{'mode':'on'},'temporal_history_encoder':spec}
        validate_signature(signature);self.assertEqual(resolve(signature),spec)
        for bad in [{**signature,'temporal_history_encoder':None},
                    {**signature,'actor_history':{'mode':'off'}},
                    {**signature,'actor':{**cfg,'class_name':'MLPModel'}}]:
            with self.assertRaises(ValueError):validate_signature(bad)
        with self.assertRaises(ValueError):resolve({'actor_history':{'mode':'on'}})
        changed={**spec,'kernels':[1,1]}
        with self.assertRaises(ValueError):resolve({**signature,'temporal_history_encoder':changed})


if __name__=='__main__':unittest.main()
