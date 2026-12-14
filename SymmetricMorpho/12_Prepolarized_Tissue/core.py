"""Toroidal geometry and on-device rollout of the unchanged NCA."""

import numpy as np
import torch

from model import SIZE


N = SIZE**2
POSITIONS = np.stack(np.unravel_index(np.arange(N), (SIZE, SIZE)), axis=1)
delta = np.abs(POSITIONS[:, None] - POSITIONS)
DISTANCE = np.minimum(delta, SIZE-delta).sum(2)
GRID = np.arange(N).reshape(SIZE, SIZE)
NEIGHBORS = np.stack([np.roll(GRID, -1, axis=i).ravel() for i in (0, 1)])
def move(indices, pos):
  """Move seed-relative flat indices to absolute row-major indices."""
  relative = POSITIONS[indices]
  absolute = (relative + POSITIONS[pos, None]) % SIZE
  return absolute[..., 0]*SIZE + absolute[..., 1]


class Rollout:
  def __init__(self, model, batch, device, capture):
    self.model = model
    self.h = torch.zeros(batch, SIZE, SIZE, 16, device=device)
    self.theta = self.h.new_zeros(batch, SIZE, SIZE)
    self.target = torch.zeros_like(self.theta, dtype=torch.bool)
    self.graph = None
    if capture:
      stream = torch.cuda.Stream()
      stream.wait_stream(torch.cuda.current_stream())
      with torch.cuda.stream(stream):
        self.tick()
      torch.cuda.current_stream().wait_stream(stream)
      self.graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(self.graph):
        self.tick()

  def metrics(self):
    p = self.model.logits(self.h).sigmoid()
    error = ((p >= 0.5) != self.target).sum((1,2))
    iou = (p*self.target).sum((1,2)) / (self.target.sum((1,2)) + (p*~self.target).sum((1,2))).clamp_min(1)
    return torch.stack((error, iou), dim=-1)

  def tick(self):
    h, theta = self.model.step(self.h, self.theta)
    self.h.copy_(h)
    self.theta.copy_(theta)
    self.measurement = self.metrics()

  def record(self, h, theta, target, steps, anchor_at=None):
    self.h.copy_(h)
    self.theta.copy_(theta)
    self.target.copy_(target)
    angles = h.new_empty(steps+1, len(theta), N)
    scores = h.new_empty(steps+1, len(theta), 2)
    angles[0], scores[0] = self.theta.flatten(1), self.metrics()
    anchor = (self.h.clone(), self.theta.clone()) if anchor_at == 0 else None
    for t in range(1, steps+1):
      if self.graph is None:
        self.tick()
      else:
        self.graph.replay()
      angles[t], scores[t] = self.theta.flatten(1), self.measurement
      if t == anchor_at:
        anchor = self.h.clone(), self.theta.clone()
    return angles, scores, anchor
