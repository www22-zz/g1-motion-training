"""Stateless, causal history encoder shared by training and CPU playback.

The observation transport/cache stays actor_proprio_history_v1. Only the actor
architecture changes. No privileged values or future observations enter here.
"""
import torch
from torch import nn

MODEL_CLASS = 'whole_body_tracking.utils.rsl_temporal_history:TemporalHistoryModel'
INPUT_DIM = 672
CURRENT_DIM = 300
PROPRIO_START = 67
PROPRIO_STOP = 160
PROPRIO_DIM = 93
PAST_FRAMES = 4
LATENT_DIM = 32


def recipe():
    return dict(protocol='temporal_history_actor_v1', model_class=MODEL_CLASS,
                input_dimension=INPUT_DIM, current_dimension=CURRENT_DIM,
                proprio_slice=[PROPRIO_START, PROPRIO_STOP], past_frames=PAST_FRAMES,
                history_seconds=.08, sequence='oldest_past_to_current',
                channels=[93, 32, 32], kernels=[3, 3], padding='valid',
                latent_dimension=LATENT_DIM, activation='elu',
                fusion='add_to_first_current_hidden_preactivation',
                projection_initialization='zero_weight_no_bias',
                normalization='share_current_proprio_statistics_across_time',
                current_hidden_dims=[512, 256, 128], critic_dimension=426,
                auxiliary_loss=False, initialization='from_scratch')


def validate(spec):
    if not isinstance(spec, dict) or any(spec.get(k) != v for k, v in recipe().items()):
        raise ValueError('Unsupported/corrupt temporal history actor recipe')
    return spec


def make_encoder():
    # 5 received frames -> 3 -> 1. The final position sees exactly t-80..t.
    return nn.Sequential(nn.Conv1d(93, 32, 3), nn.ELU(),
                         nn.Conv1d(32, 32, 3), nn.ELU(), nn.Flatten(1))


def make_history_modules(hidden_size=512):
    # Do not shift the random initialization of the unchanged Critic/current
    # policy by allocating a new branch. The branch itself is still seeded.
    with torch.random.fork_rng(devices=[]):
        encoder = make_encoder()
        projection = nn.Linear(LATENT_DIM, hidden_size, bias=False)
        nn.init.zeros_(projection.weight)
    return encoder, projection


def normalize_received(obs, mean, std, eps=1e-2):
    current = (obs[..., :CURRENT_DIM] - mean) / (std + eps)
    past = obs[..., CURRENT_DIM:].reshape(*obs.shape[:-1], PAST_FRAMES, PROPRIO_DIM)
    past = (past - mean[..., None, PROPRIO_START:PROPRIO_STOP]) / (
        std[..., None, PROPRIO_START:PROPRIO_STOP] + eps)
    return torch.cat([current, past.flatten(-2)], dim=-1)


def temporal_forward(mlp, encoder, projection, normalized):
    current = normalized[..., :CURRENT_DIM]
    past = normalized[..., CURRENT_DIM:].reshape(-1, PAST_FRAMES, PROPRIO_DIM)
    sequence = torch.cat([past, current[:, None, PROPRIO_START:PROPRIO_STOP]], dim=1)
    z = encoder(sequence.transpose(1, 2))
    hidden = mlp[0](current) + projection(z)
    for index in range(1, len(mlp)):
        hidden = mlp[index](hidden)
    return hidden
