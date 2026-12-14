"""Replay held-out individual-angle cases and quantify spatial orientation fields."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import FRAMES
from model import SIZE, TAU, SteerableNCA, initial
from targets import offsets, targets


def largest_regions(angles):
  """Largest toroidal component linked by local angle gaps of at most 30°."""
  nodes = np.arange(SIZE**2).reshape(SIZE, SIZE)
  neighbors = np.stack([np.roll(nodes, delta, axis).ravel()
                        for axis in (0, 1) for delta in (-1, 1)], axis=1)
  angles = angles.reshape(-1, SIZE**2)
  allowed = np.cos(angles[:, :, None] - angles[:, neighbors]) >= np.cos(TAU / 12)
  largest = []
  for edges in allowed:
    pending = set(range(SIZE**2))
    size = 0
    while pending:
      stack = [pending.pop()]
      component = 1
      while stack:
        i = stack.pop()
        for j, open_edge in zip(neighbors[i], edges[i]):
          if open_edge and j in pending:
            pending.remove(j)
            stack.append(j)
            component += 1
      size = max(size, component)
    largest.append(size / SIZE**2)
  return np.asarray(largest)


@torch.no_grad()
def diagnose(model, samples, seed, steps, stochastic, reference):
  device = next(model.parameters()).device
  coordinates = offsets(device)
  rng = torch.Generator(device=device).manual_seed(seed)
  mask_rng = torch.Generator(device=device).manual_seed(seed + 100000)
  times = [t for t in FRAMES if t <= steps]
  collected = {t: [] for t in times}
  for start in range(0, samples, 16):
    h, theta, pos = initial(min(16, samples - start), device, "individual", rng)
    bank = targets(pos, coordinates).flatten(2).bool()
    for step in range(steps + 1):
      if step in collected:
        ink = (model.logits(h).sigmoid() >= 0.5).flatten(1)
        overlaps = (ink[:, None] & bank).sum(2)
        best = overlaps.argmax(1)
        row = torch.arange(len(pos), device=device)
        first = bank[row, best]
        other = bank & ~first[:, None]
        exclusive = (ink[:, None] & other).sum(2) / other.sum(2).clamp_min(1)
        top = overlaps[row, best]
        errors = ink.sum(1) + 21 - 2 * top
        np.testing.assert_array_equal(errors.cpu().numpy(), reference[start:start+len(pos), step])
        features = torch.stack((top / 21, exclusive.amax(1), errors), dim=1)
        collected[step].append((theta.cpu().numpy(), features.cpu().numpy()))
      if step < steps:
        h, theta = model.advance(h, theta, stochastic, mask_rng)
  result = {}
  edges = np.linspace(0, TAU, 13)
  for step, pairs in collected.items():
    angles = np.concatenate([a for a, _ in pairs])
    scores = np.concatenate([s for _, s in pairs])
    # Bin the tiny float32 rounding interval immediately above mathematical 2π as 0.
    counts = np.histogram(np.remainder(angles.astype(np.float64), TAU), bins=edges)[0]
    regions = largest_regions(angles)
    result[str(step)] = {
      "angle_histogram_30_degree_bins": counts.tolist(),
      "largest_coherent_component_mean_fraction": float(regions.mean()),
      "largest_coherent_component_median_fraction": float(np.median(regions)),
      "mean_best_ink_fraction": float(scores[:, 0].mean()),
      "mean_second_exclusive_ink_fraction": float(scores[:, 1].mean()),
      "count_best_at_least_half_and_other_exclusive_at_least_half": int(
        ((scores[:, 0] >= 0.5) & (scores[:, 1] >= 0.5)).sum()
      ),
    }
  return result


def main(run, device):
  settings = json.loads((run / "config.json").read_text())
  specs = (
    ("individual_transfer", "control", False),
    ("individual_sync_test", "individual_sync", False),
    ("individual_stochastic_test", "individual_stochastic", True),
  )
  report = {}
  for name, checkpoint, stochastic in specs:
    path = run / f"{name}.npz"
    if not path.is_file():
      continue
    model = SteerableNCA().to(device)
    model.load_state_dict(torch.load(run / checkpoint / "best.pt", map_location=device,
                                     weights_only=True))
    with np.load(path) as source:
      report[name] = diagnose(model, settings["test_samples"], 22741, settings["test_steps"],
                              stochastic, source["errors"])
    print(f"{name}: diagnostische Wiederholung stimmt mit gespeicherten Pixelfehlern überein",
          flush=True)
  (run / "individual_orientation_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", type=Path)
  parser.add_argument("--device", default="cuda")
  args = parser.parse_args()
  torch.set_num_threads(2)
  main(args.run, args.device)
