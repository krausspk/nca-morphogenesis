"""Full orbit of the reference glyph, indexed by rotation, row, column."""

import torch
from torch.nn import functional as F

from model import SIZE


GLYPH = (
    "11111111", "00000010", "00000010", "00000010",
    "00000010", "10000010", "10000010", "01111100",
)
INK = 21


def templates(device):
    glyph = torch.tensor([[int(c) for c in row] for row in GLYPH], device=device)
    variants = torch.stack([torch.rot90(glyph, r) for r in range(4)])
    canvas = F.pad(variants, (0, SIZE - 8, 0, SIZE - 8))
    axis = torch.arange(SIZE, device=device)
    offsets = (axis[None, :] - axis[:, None]) % SIZE
    return canvas[:, offsets[:, None, :, None], offsets[None, :, None, :]].reshape(
        4 * SIZE * SIZE, SIZE * SIZE
    ).float().contiguous()


def orbit_loss(logits, orbit, ink_weight=8.0):
    """Choose one common pose across the supervised times in each rollout."""
    logits = logits.flatten(2)
    background = F.softplus(logits)
    correction = (ink_weight * F.softplus(-logits) - background).mean(dim=1)
    scores = correction @ orbit.T
    return (background.mean(dim=(1, 2)) + scores.amin(dim=1) / orbit.shape[1]).mean()
