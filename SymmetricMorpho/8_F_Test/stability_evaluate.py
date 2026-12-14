"""Paired evaluation of form and internal dynamics."""

import numpy as np
import torch

from model import SIZE, angular_difference, initial, rotate
from targets import INK, targets


TIMES = (32, 48, 64, 96, 128, 256, 384, 512)
FRAMES = (0, 32, 48, 64, 96, 128, 256, 512)


@torch.no_grad()
def assess(model, coordinates, samples, seed, steps=512, turns=0, output=None):
  device = coordinates.device
  rng = torch.Generator(device=device).manual_seed(seed)
  data = {}
  for start in range(0, samples, 32):
    h, theta, pos = initial(min(32, samples - start), device, "fixed", rng)
    target = targets(pos, coordinates, 1)[:, 0].bool().rot90(turns, (1, 2))
    h, theta = rotate(h, theta, turns)
    errors, quality, drift, angular, coherence, frames, angles = [], [], [], [], [], [], []
    for t in range(steps + 1):
      p = model.logits(h).sigmoid()
      errors.append(torch.count_nonzero((p >= 0.5) != target, dim=(1, 2)))
      soft_overlap = (p * target).sum((1, 2))
      quality.append(soft_overlap / (INK + (p * ~target).sum((1, 2))))
      if output:
        correlation = sum((theta - theta.roll(1, axis)).cos().mean((1, 2))
                          for axis in (1, 2))
        coherence.append(correlation / 2)
        if start == 0 and t in FRAMES:
          frames.append(p[:4])
          angles.append(theta[:4])
      if t < steps:
        next_h, next_theta = model.step(h, theta)
        if output:
          drift.append((next_h - h).square().mean((1, 2, 3)).sqrt())
          angular.append(angular_difference(next_theta, theta).abs().mean((1, 2)))
        h, theta = next_h, next_theta
    part = dict(errors=torch.stack(errors, dim=1).to(torch.int16),
                soft_iou=torch.stack(quality, dim=1), original_seed_position=pos)
    if output:
      part.update(h_step_rms=torch.stack(drift, dim=1), angle_step_mean_abs=torch.stack(angular, dim=1),
                  coherence=torch.stack(coherence, dim=1))
      if frames:
        part.update(frames=torch.stack(frames, dim=1), angles=torch.stack(angles, dim=1),
                    example_target=target[:4])
    for key, array in part.items():
      data.setdefault(key, []).append(array.cpu().numpy())
  data = {key: np.concatenate(parts) for key, parts in data.items()}
  e = data["errors"]
  exact = e == 0
  first_exact = np.where(exact.any(1), exact.argmax(1), -1)
  time = np.arange(steps + 1)[None, :]
  after_formation = (first_exact[:, None] >= 0) & (time > first_exact[:, None])
  deviation = (~exact) & after_formation
  first_deviation = np.where(deviation.any(1), deviation.argmax(1), -1)
  after32 = (~exact) & (time >= 32)
  first_not_exact_since32 = np.where(after32.any(1), after32.argmax(1), -1)
  stable_from32 = (exact[:, 32:]).cumprod(axis=1).sum(1) + 31
  rows = np.flatnonzero(first_deviation >= 0)
  report = {
    "samples": samples, "seed": seed, "steps": steps, "turns": turns,
    "first_exact_median": float(np.median(first_exact[first_exact >= 0])) if exact.any() else None,
    "ever_exact": int(exact.any(1).sum()),
    "first_deviation_count": len(rows),
    "first_deviation_median": float(np.median(first_deviation[rows])) if len(rows) else None,
    "first_deviation_pixel_errors_mean": float(e[rows, first_deviation[rows]].mean())
    if len(rows) else None,
    "mean_soft_iou_all": float(data["soft_iou"].mean()),
    "times": {
      str(t): {"exact": int(exact[:, t].sum()), "stable_since_32": int((stable_from32 >= t).sum()),
               "mean_errors": float(e[:, t].mean()), "mean_soft_iou": float(data["soft_iou"][:, t].mean())}
      for t in TIMES if t <= steps
    },
  }
  if output:
    report["dynamics"] = {
      str(t): {
        "h_step_rms": float(data["h_step_rms"][:, t-1].mean()),
        "angle_step_mean_abs": float(data["angle_step_mean_abs"][:, t-1].mean()),
        "coherence": float(data["coherence"][:, t].mean()),
      } for t in TIMES if t <= steps
    }
    np.savez_compressed(output, **data, first_exact=first_exact, first_deviation=first_deviation,
                        first_not_exact_since32=first_not_exact_since32,
                        stable_from32_last_step=stable_from32,
                        frame_times=np.array([t for t in FRAMES if t <= steps]))
  return report


@torch.no_grad()
def equivariance(model, device, steps=32):
  dtype = next(model.parameters()).dtype
  rng = torch.Generator(device=device).manual_seed(33750)
  h, theta, _ = initial(4, device, "fixed", rng)
  h, theta = h.to(dtype), theta.to(dtype)
  source = []
  a, b = h, theta
  for _ in range(steps):
    a, b = model.step(a, b)
    source.append((a, b))
  results = {}
  for turns in range(4):
    for shift in ((0, 0), (5, -7), (-11, 3), (23, 23)):
      def transform(a, b):
        a, b = rotate(a, b, turns)
        return a.roll(shift, (1, 2)), b.roll(shift, (1, 2))

      a, b = transform(h, theta)
      maxima = h.new_zeros(3)
      for x, y in source:
        a, b = model.step(a, b)
        x, y = transform(x, y)
        delta = torch.stack(((a-x).abs().max(), angular_difference(b, y).abs().max(),
                             (model.logits(a)-model.logits(x)).abs().max()))
        maxima = torch.maximum(maxima, delta)
      results[f"{turns}:{shift}"] = dict(zip(("h", "theta", "logits"), maxima.tolist()))
  return results
