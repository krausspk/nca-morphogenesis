"""Held-out trajectory statistics and pose-independent noise transfer."""

import math

import numpy as np
import torch

from model import SIZE, initial, rotate
from targets import targets


FRAMES = (0, 16, 32, 48, 96, 128, 256)


@torch.no_grad()
def assess(model, coordinates, *, samples, seed, steps, mode="fixed", turns=0,
           stochastic=False, seeded=True, output=None):
  device = coordinates.device
  ink = coordinates.shape[-1]
  rng = torch.Generator(device=device).manual_seed(seed)
  mask_rng = torch.Generator(device=device).manual_seed(seed + 100000)
  free = None
  if not seeded:
    free = targets(torch.arange(SIZE**2, device=device), coordinates)
    free = free.transpose(0, 1).reshape(4 * SIZE**2, SIZE**2).T.contiguous()
  data = {}
  for start in range(0, samples, 16):
    h, theta, pos = initial(min(16, samples - start), device, mode, rng, seeded)
    target = targets(pos, coordinates, 4 if mode == "individual" else 1)
    if turns:
      h, theta = rotate(h, theta, turns)
      target = target.rot90(turns, (-2, -1))
      pos = torch.arange(SIZE**2, device=device).reshape(SIZE, SIZE).rot90(
        -turns).flatten()[pos]
    logits, angle_metrics, projections = [], [], []
    frames, angles = [], []
    for step in range(steps + 1):
      p = model.logits(h).sigmoid()
      logits.append(p)
      if output:
        c, s = theta.cos(), theta.sin()
        correlation = sum((theta - theta.roll(1, axis)).cos().mean((1, 2))
                          for axis in (1, 2)) / 2
        angle_metrics.append(torch.stack((c.mean((1, 2)), s.mean((1, 2)), correlation), dim=-1))
        mass = p.sum((1, 2)).clamp_min(1e-12)
        projections.append(torch.stack(((c * p).sum((1, 2)) / mass,
                                        (s * p).sum((1, 2)) / mass), dim=-1))
        if start == 0 and step in FRAMES:
          frames.append(p[:4])
          angles.append(theta[:4])
      if step < steps:
        h, theta = model.advance(h, theta, stochastic, mask_rng)
    probabilities = torch.stack(logits, dim=1).flatten(2)
    binary = (probabilities >= 0.5).float()
    if seeded:
      bank = target.flatten(2).transpose(1, 2)
      binary_overlap = binary @ bank
      soft_overlap = probabilities @ bank
    else:
      binary_overlap = binary @ free
      soft_overlap = probabilities @ free
    count = binary.sum(dim=2, keepdim=True)
    pixels = count + ink - 2 * binary_overlap
    best_errors, best_pose = pixels.min(dim=2)
    soft = soft_overlap / (ink + probabilities.sum(dim=2, keepdim=True) - soft_overlap)
    window_error = pixels[:, 32:49].amax(dim=1)
    window_pose = window_error.argmin(dim=1)
    fixed = pixels.gather(2, window_pose[:, None, None].expand(-1, steps + 1, 1)).squeeze(2)
    part = dict(errors=best_errors.to(torch.int16), pose=best_pose.to(torch.int16),
                fixed=fixed.to(torch.int16), soft=soft.amax(2), position=pos)
    if output:
      metrics = torch.stack(angle_metrics, dim=1)
      projections = torch.stack(projections, dim=1)
      angle = best_pose // (SIZE**2) if not seeded else best_pose + turns
      relative = torch.atan2(projections[..., 1], projections[..., 0]) - angle * math.pi / 2
      part.update(coherence=metrics[..., 2], resultant=metrics[..., :2].norm(dim=2),
                  foreground_resultant=projections.norm(dim=2), foreground_relative_cos=relative.cos(),
                  foreground_relative_sin=relative.sin())
      if frames:
        part.update(frames=torch.stack(frames, dim=1), angles=torch.stack(angles, dim=1))
    for name, array in part.items():
      data.setdefault(name, []).append(array.cpu().numpy())
  data = {name: np.concatenate(parts) for name, parts in data.items()}
  exact = data["errors"] == 0
  first = np.where(exact.any(axis=1), exact.argmax(axis=1), -1)
  data["first"] = first
  slot = exact[:, 48]
  at48 = data["pose"][slot, 48]
  angle = at48 // (SIZE**2) if not seeded else (at48 + turns) % 4
  report = {
    "samples": samples, "seed": seed, "mode": mode, "global_turns": turns,
    "stochastic": stochastic, "seeded": seeded, "steps": steps, "ever_exact": int((first >= 0).sum()),
    "median_first_exact": float(np.median(first[first >= 0])) if (first >= 0).any() else None,
    "mean_soft_iou_32_48": float(data["soft"][:, 32:49].mean()),
    "exact_rotations_48": np.bincount(angle, minlength=4).tolist(),
    "unique_seed_positions": int(len(np.unique(data["position"]))) if seeded else None,
    "exact_seed_positions_48": int(len(np.unique(data["position"][slot]))) if seeded else None,
    "times": {
      str(t): {"exact": int(exact[:, t].sum()),
               "exact_fixed_pose_since_32": int((data["fixed"][:, 32:t+1] == 0).all(1).sum()),
               "median_errors": float(np.median(data["errors"][:, t])),
               "soft_iou": float(data["soft"][:, t].mean())}
      for t in (32, 48, 64, 96, 128, 256) if t <= steps
    },
  }
  if output:
    report["angle_statistics"] = {
      str(t): {key: float(data[key][:, t].mean()) for key in ("coherence", "resultant")}
      for t in FRAMES if t <= steps
    }
    if slot.any():
      report["exact48_foreground_relative_orientation"] = {
        key: float(data[key][slot, 48].mean())
        for key in ("foreground_resultant", "foreground_relative_cos", "foreground_relative_sin")
      }
    np.savez_compressed(output, **data,
                        frame_times=np.array([t for t in FRAMES if t <= steps]))
  return report
