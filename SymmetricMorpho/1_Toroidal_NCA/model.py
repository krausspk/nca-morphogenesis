"""A four-neighbor neural cellular automaton with cyclic orientation channels."""

import torch
from torch import nn
from torch.nn import functional as F


SIZE = 24
DIRECTIONS = ((0, 0), (-1, 0), (0, -1), (1, 0), (0, 1))


def rotate_state(state, turns):
    """Rotate the lattice and advance each state's orientation index."""
    rotated = torch.rot90(state, turns, (-2, -1))
    groups = rotated.unflatten(1, (4, 4)).roll(turns, dims=1)
    return groups.flatten(1, 2)


class ToroidalNCA(nn.Module):
    def __init__(self, hidden=8, seed_competition=False):
        super().__init__()
        self.hidden = hidden
        self.seed_competition = seed_competition
        self.perception = nn.Parameter(torch.empty(hidden, 16, 5))
        self.perception_bias = nn.Parameter(torch.zeros(hidden))
        self.update = nn.Parameter(torch.empty(4, hidden))
        self.update_bias = nn.Parameter(torch.zeros(4))
        self.readout = nn.Parameter(torch.full((4,), 0.25))
        self.readout_bias = nn.Parameter(torch.tensor(-2.0))
        nn.init.kaiming_uniform_(self.perception.flatten(1), nonlinearity="relu")
        nn.init.normal_(self.update, std=0.08)

        # Rotate the canonical filter's offsets and permute its input groups.
        # The four diagonal slots point to an appended zero.
        indices = torch.full((4, 16, 3, 3), 16 * 5, dtype=torch.long)
        for turns in range(4):
            for channel in range(16):
                canonical = ((channel // 4 - turns) % 4) * 4 + channel % 4
                for slot, (row, col) in enumerate(DIRECTIONS):
                    for _ in range(turns):
                        row, col = -col, row
                    indices[turns, channel, 1 + row, 1 + col] = 5 * canonical + slot
        self.register_buffer("indices", indices, persistent=False)

    def kernels(self):
        bank = F.pad(self.perception.flatten(1), (0, 1))
        weight = bank[:, self.indices].transpose(0, 1).reshape(4 * self.hidden, 16, 3, 3)
        update = self.update.repeat(4, 1).reshape(16, self.hidden, 1, 1)
        return weight, self.perception_bias.repeat(4), update, self.update_bias.repeat(4)

    def step(self, state, kernels):
        weight, bias, update, update_bias = kernels
        if self.seed_competition:
            # Amplify the local seed's noisy imbalance once. The pulse lowers
            # the other markers below threshold, so it is naturally transient.
            groups = state.unflatten(1, (4, 4))
            marker = groups[:, :, 0]
            gate = ((marker.amin(dim=1, keepdim=True) - 1.4) / 0.2).clamp(0, 1)
            vote = (40 * marker).softmax(dim=1)
            marker = torch.lerp(marker, 0.5 + 2.0 * vote, gate)
            state = torch.cat((marker.unsqueeze(2), groups[:, :, 1:]), dim=2).flatten(1, 2)
        padded = F.pad(state, (1, 1, 1, 1), mode="circular")
        features = F.relu(F.conv2d(padded, weight, bias))
        delta = F.conv2d(features, update, update_bias, groups=4)
        return 4.0 * torch.tanh((state + 0.2 * delta) / 4.0)

    def logits(self, state):
        invariant = state.unflatten(1, (4, 4)).mean(dim=1)
        return (invariant * self.readout.view(1, 4, 1, 1)).sum(dim=1) + self.readout_bias


def initial_state(batch, device, mode, rng=None, noise=0.10):
    state = noise * torch.randn(batch, 16, SIZE, SIZE, device=device, generator=rng)
    if mode == "noise":
        return state, None
    if mode != "seed":
        raise ValueError(f"Unknown initialization: {mode}")
    position = torch.randint(SIZE * SIZE, (batch,), device=device, generator=rng)
    cells = torch.arange(SIZE * SIZE, device=device)
    marker = (position[:, None] == cells).view(batch, 1, SIZE, SIZE)
    channels = (torch.arange(16, device=device) % 4 == 0).view(1, 16, 1, 1)
    return state + 2.0 * marker * channels, position
