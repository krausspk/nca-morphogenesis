"""Seed-anchored targets. The target index is never consumed by the rule."""

import torch
from torch.nn import functional as F

from model import SIZE


GLYPH = (
  "11111111", "00000010", "00000010", "00000010",
  "00000010", "10000010", "10000010", "01111100",
)
INK = sum(row.count("1") for row in GLYPH)


def offsets(device):
  ink = torch.tensor([[int(c) for c in row] for row in GLYPH], device=device)
  row, col = (ink.nonzero() - 4).unbind(dim=1)
  turns = []
  for _ in range(4):
    turns.append(torch.stack((row, col)))
    row, col = -col, row
  return torch.stack(turns)


def targets(pos, coordinates, turns=4):
  row = (pos[:, None, None] // SIZE + coordinates[None, :turns, 0]) % SIZE
  col = (pos[:, None, None] % SIZE + coordinates[None, :turns, 1]) % SIZE
  shape = (len(pos), turns, SIZE**2)
  return torch.zeros(shape, device=pos.device).scatter_(2, row * SIZE + col, 1).reshape(
    len(pos), turns, SIZE, SIZE
  )


def loss(logits, target, ink_weight=4.0):
  # The four-pose phase minimizes over one shared orientation per trajectory.
  base = F.softplus(logits).mean(dim=1)
  ink = ink_weight * F.softplus(-logits).mean(dim=1)
  pose_loss = ((1 - target) * base[:, None] + target * ink[:, None]).mean(dim=(-2, -1))
  return pose_loss.amin(dim=1).mean()
