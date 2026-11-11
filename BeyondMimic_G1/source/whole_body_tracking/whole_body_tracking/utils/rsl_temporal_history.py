"""RSL-RL 5 actor adapter; the Critic, PPO and history transport are unchanged."""
import copy
import torch
from torch import nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.utils import unpad_trajectories
from .temporal_history import (INPUT_DIM, CURRENT_DIM, validate, make_history_modules,
                               normalize_received, temporal_forward)


class TemporalHistoryModel(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, encoder_spec,
                 hidden_dims=(512, 256, 128), activation='elu', obs_normalization=True,
                 distribution_cfg=None):
        validate(encoder_spec)
        if list(hidden_dims) != [512, 256, 128] or activation != 'elu' or not obs_normalization:
            raise ValueError('Temporal history v1 requires the original normalized ELU current MLP')
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims,
                         activation, obs_normalization, distribution_cfg)
        if self.obs_dim != INPUT_DIM or obs_set != 'actor':
            raise ValueError('Temporal actor requires the existing 672-dimensional history layout')
        self.obs_normalizer = EmpiricalNormalization(CURRENT_DIM)
        self.encoder_spec = copy.deepcopy(encoder_spec)
        self.history_encoder, self.history_projection = make_history_modules(hidden_dims[0])

    def _get_latent_dim(self):
        # Keep the current-state MLP at 300 -> 512 -> 256 -> 128 -> action.
        return CURRENT_DIM

    def get_latent(self, obs, masks=None, hidden_state=None):
        value = torch.cat([obs[name] for name in self.obs_groups], dim=-1)
        return normalize_received(value, self.obs_normalizer._mean,
                                  self.obs_normalizer._std, self.obs_normalizer.eps)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        obs = unpad_trajectories(obs, masks) if masks is not None else obs
        value = temporal_forward(self.mlp, self.history_encoder, self.history_projection,
                                 self.get_latent(obs, masks, hidden_state))
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(value)
                return self.distribution.sample()
            return self.distribution.deterministic_output(value)
        return value

    def update_normalization(self, obs):
        # Each received current frame contributes once. Do not count its four
        # cached copies or learn different scales for different temporal slots.
        value = torch.cat([obs[name] for name in self.obs_groups], dim=-1)
        self.obs_normalizer.update(value[:, :CURRENT_DIM])

    def as_jit(self):
        return _ExportTemporalModel(self)

    def as_onnx(self, verbose=False):
        return _ExportTemporalModel(self, verbose)


class _ExportTemporalModel(nn.Module):
    is_recurrent = False

    def __init__(self, model, verbose=False):
        super().__init__()
        self.verbose = verbose
        self.input_size = INPUT_DIM
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.current_first = copy.deepcopy(model.mlp[0])
        # RSL's MLP reuses the same ELU instance at several indices. children()
        # deduplicates it, so preserve the indexed sequence explicitly.
        self.current_tail = nn.Sequential(*copy.deepcopy([model.mlp[i] for i in range(1, len(model.mlp))]))
        self.history_encoder = copy.deepcopy(model.history_encoder)
        self.history_projection = copy.deepcopy(model.history_projection)
        self.deterministic_output = (model.distribution.as_deterministic_output_module()
                                     if model.distribution is not None else nn.Identity())

    def forward(self, obs):
        # Explicit fixed layout also supports torch.jit.script without dynamic
        # module indexing or Python functions accepting nn.Module arguments.
        current = self.obs_normalizer(obs[:, :300])
        past = obs[:, 300:].reshape(-1, 4, 93)
        past = (past - self.obs_normalizer._mean[:, None, 67:160]) / (
            self.obs_normalizer._std[:, None, 67:160] + self.obs_normalizer.eps)
        sequence = torch.cat([past, current[:, None, 67:160]], dim=1)
        z = self.history_encoder(sequence.transpose(1, 2))
        h = self.current_first(current) + self.history_projection(z)
        return self.deterministic_output(self.current_tail(h))

    def get_dummy_inputs(self):
        return (torch.zeros(1, INPUT_DIM),)

    @property
    def input_names(self):
        return ['obs']

    @property
    def output_names(self):
        return ['actions']

    @torch.jit.export
    def reset(self):
        pass
