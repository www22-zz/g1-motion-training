"""Versioned shared-student interface and bounded, stratified DAgger replay."""
import numpy as np
import torch

NAMES = ('standing', 'squat', 'jump', 'highkneelift', 'dancing')
STAGES = ('idle', 'playing', 'transition', 'returning')
OBS_DIM = 736
PROTOCOL = 'g1_multiteacher_dagger_v1'


def pack_observation(source, target, source_id, target_id, stage, phases, alpha,
                     elapsed, boundary_gain, boundary_offset, history, delay):
    def padded(values):
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 1 or len(values) > 300:
            raise ValueError('Expected a supported teacher observation of at most 300 dimensions')
        return np.pad(values, (0, 300-len(values)))
    ids = np.eye(len(NAMES), dtype=np.float32)
    states = np.eye(len(STAGES), dtype=np.float32)
    result = np.concatenate((padded(source), padded(target), ids[source_id], ids[target_id],
                             states[STAGES.index(stage)], phases, [alpha, elapsed, boundary_gain],
                             boundary_offset, np.asarray(history).reshape(-1), [delay])).astype(np.float32)
    if result.shape != (OBS_DIM,) or not np.isfinite(result).all():
        raise ValueError('Invalid unified observation')
    return result


class Student(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(OBS_DIM))
        self.register_buffer('std', torch.ones(OBS_DIM))
        self.mlp = torch.nn.Sequential(torch.nn.Linear(OBS_DIM, 512), torch.nn.ELU(),
                                       torch.nn.Linear(512, 256), torch.nn.ELU(),
                                       torch.nn.Linear(256, 128), torch.nn.ELU(),
                                       torch.nn.Linear(128, 29))

    def forward(self, obs):
        return self.mlp((obs-self.mean)/(self.std+1e-2))

    @torch.no_grad()
    def initialize(self, observations, standing_actor):
        """Freeze student scaling; preserve the standing actor's initial function."""
        x = torch.as_tensor(observations, dtype=torch.float32, device=self.mean.device)
        self.mean.copy_(x.mean(0))
        self.std.copy_(x.std(0, unbiased=False).clamp_min(.05))
        teacher = standing_actor
        for i in (2, 4, 6):
            self.mlp[i].load_state_dict(teacher.mlp[i].state_dict())
        scale = (self.std[:160]+.01)/(teacher.std.reshape(-1)+.01)
        shift = (self.mean[:160]-teacher.mean.reshape(-1))/(teacher.std.reshape(-1)+.01)
        self.mlp[0].weight.zero_()
        self.mlp[0].weight[:, :160].copy_(teacher.mlp[0].weight*scale)
        self.mlp[0].bias.copy_(teacher.mlp[0].bias+teacher.mlp[0].weight @ shift)


class Replay:
    """Per-skill/stage reservoirs; sampling also balances phase bins within each."""
    def __init__(self, capacity=4000, seed=42):
        if capacity < 1:
            raise ValueError('Replay capacity must be positive')
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.groups = {}
        self.seen = {}
        self._bins = {}

    def add(self, obs, action, group, phase):
        obs, action = np.asarray(obs, dtype=np.float32), np.asarray(action, dtype=np.float32)
        if obs.shape != (OBS_DIM,) or action.shape != (29,) or not np.isfinite(obs).all() or not np.isfinite(action).all():
            raise ValueError('Invalid replay sample')
        key = str(group)
        self._bins.pop(key, None)
        if key not in self.groups:
            self.groups[key] = []
            self.seen[key] = 0
        self.seen[key] += 1
        entry = (obs.copy(), action.copy(), min(9, max(0, int(float(phase)*10))))
        values = self.groups[key]
        if len(values) < self.capacity:
            values.append(entry)
        else:
            index = int(self.rng.integers(self.seen[key]))
            if index < self.capacity:
                values[index] = entry

    def sample(self, count):
        if not self.groups or count < 1:
            raise ValueError('Cannot sample empty replay')
        keys = sorted(self.groups)
        for key in keys:
            if key not in self._bins:
                bins = {}
                for j, (_, _, phase) in enumerate(self.groups[key]):
                    bins.setdefault(phase, []).append(j)
                self._bins[key] = list(bins.values())
        observations, actions = [], []
        # Choose each group with equal probability, then each populated phase bin.
        for index in self.rng.integers(len(keys), size=count):
            values = self.groups[keys[index]]
            bins = self._bins[keys[index]]
            candidates = bins[int(self.rng.integers(len(bins)))]
            item = values[candidates[int(self.rng.integers(len(candidates)))]]
            observations.append(item[0])
            actions.append(item[1])
        return np.stack(observations), np.stack(actions)

    def state(self):
        return {'capacity': self.capacity, 'rng': self.rng.bit_generator.state,
                'seen': dict(self.seen), 'groups': {
                    key: {'obs': torch.from_numpy(np.stack([v[0] for v in values])),
                          'action': torch.from_numpy(np.stack([v[1] for v in values])),
                          'phase': [v[2] for v in values]} for key, values in self.groups.items()}}

    @classmethod
    def restore(cls, value):
        result = cls(value['capacity'])
        result.rng.bit_generator.state = value['rng']
        result.seen = dict(value['seen'])
        result.groups = {key: [(x.numpy().copy(), a.numpy().copy(), p)
                              for x, a, p in zip(g['obs'], g['action'], g['phase'])]
                         for key, g in value['groups'].items()}
        return result

    def counts(self):
        return {key: {'retained': len(values), 'seen': self.seen[key]}
                for key, values in sorted(self.groups.items())}
