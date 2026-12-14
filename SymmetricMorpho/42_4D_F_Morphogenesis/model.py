"""Local four-neighbor dynamics with a separate periodic angle."""

import math

import torch
from torch import nn


SIZE = 24
STATE_DIM = 4
TAU = 2 * math.pi


class SteerableNCA(nn.Module):
  def __init__(self, variant="A"):
    super().__init__()
    if variant not in ("A","B","C"):
      raise ValueError(variant)
    self.variant = variant
    self.update = nn.Sequential(nn.Linear(4 * STATE_DIM, 64), nn.ReLU(), nn.Linear(64, STATE_DIM + 1))
    self.readout = nn.Linear(STATE_DIM, 1)
    nn.init.normal_(self.update[-1].weight, std=0.02)
    nn.init.zeros_(self.update[-1].bias)
    nn.init.constant_(self.readout.bias, -1.0)

  def step(self, h, theta, mask=None):
    east, west = h.roll(-1, 2), h.roll(1, 2)
    north, south = h.roll(1, 1), h.roll(-1, 1)
    gx, gy = 0.5 * (east - west), 0.5 * (north - south)
    laplacian = 0.25 * ((east + west) + (north + south)) - h
    c, s = theta.cos().unsqueeze(-1), theta.sin().unsqueeze(-1)
    perception = torch.cat((h, laplacian, c * gx + s * gy, c * gy - s * gx), dim=-1)
    delta = self.update(perception)
    next_h = 4 * ((h + 0.2 * delta[..., :STATE_DIM]) / 4).tanh()
    next_theta = (theta + 0.2 * delta[..., STATE_DIM].tanh()).remainder(TAU)
    if mask is not None:
      next_h = torch.where(mask.unsqueeze(-1), next_h, h)
      next_theta = torch.where(mask, next_theta, theta)
    if self.variant in ("B","C"):
      next_theta = theta
    return next_h, next_theta

  def logits(self, h):
    return self.readout(h).squeeze(-1)

  def advance(self, h, theta, stochastic=False, rng=None):
    if not stochastic:
      return self.step(h, theta)
    for _ in range(2):
      mask = torch.rand(theta.shape, device=theta.device, generator=rng) < 0.5
      h, theta = self.step(h, theta, mask)
    return h, theta


def initial(batch, device, orientation, rng=None, seeded=True, noise=0.05):
  h = noise * torch.randn(batch, SIZE, SIZE, STATE_DIM, device=device, generator=rng)
  theta = h.new_zeros(batch, SIZE, SIZE)
  if orientation == "individual":
    theta.uniform_(0, TAU, generator=rng)
  pos = torch.randint(SIZE**2, (batch,), device=device, generator=rng)
  if seeded:
    cells = torch.arange(SIZE**2, device=device)
    marker = (pos[:, None] == cells).reshape(batch, SIZE, SIZE, 1)
    channels = (torch.arange(STATE_DIM, device=device) < 4).reshape(1, 1, 1, STATE_DIM)
    h = h + 2 * marker * channels
  return h, theta, pos


def rotate(h, theta, turns):
  return h.rot90(turns, (1, 2)), (theta.rot90(turns, (1, 2)) + turns * math.pi / 2).remainder(TAU)


def angular_difference(a, b):
  difference = a - b
  return torch.atan2(difference.sin(), difference.cos())
