"""Inference-only, paired interventions on the archived Phase B checkpoint."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from model import SIZE, SteerableNCA, angular_difference, initial
from targets import offsets, targets


ANCHOR = 64
SOURCE_SHA = "9f1a45a1cd764ba993639db087adc08d2e87638f5cc95f50d4dec6bcbeb5844f"
SEED = 44740
PERMUTATION_SEEDS = (44741, 44742, 44743)
CONDITIONS = ("A", "B", "C1", "C2", "D1", "D2", "D3")
METRICS = ("errors", "soft_iou", "h_rms", "angle_abs", "coherence")
TIMES = (32, 48, 64, 65, 72, 96, 128, 256, 512, 1024, 2048, 4096)
FRAMES = (65, 72, 96, 128, 512, 4096)
LAGS = (*range(4, 129, 4), 192, 256, 384, 512)
PROBES = ((0, 0), (0, 4), (4, 4), (12, 12))


def save_json(path, data):
  temporary = path.with_suffix(".tmp")
  temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
  temporary.replace(path)


class Rollout:
  """Reuse a fixed-size state buffer and optionally replay a CUDA graph."""
  def __init__(self, model, batch, device, frozen, capture):
    self.model = model
    self.frozen = frozen
    self.h = torch.zeros(batch, SIZE, SIZE, 16, device=device)
    self.theta = torch.zeros(batch, SIZE, SIZE, device=device)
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

  def set_state(self, h, theta, target):
    self.h.copy_(h)
    self.theta.copy_(theta)
    self.target.copy_(target)

  def measure(self, h, theta, h_rms, angle_abs):
    p = self.model.logits(h).sigmoid()
    errors = ((p >= 0.5) != self.target).sum((1, 2))
    iou = (p * self.target).sum((1, 2)) / (21 + (p * ~self.target).sum((1, 2)))
    cohesion = sum((theta - theta.roll(1, axis)).cos().mean((1, 2)) for axis in (1, 2)) / 2
    return p, torch.stack((errors, iou, h_rms, angle_abs, cohesion), dim=1)

  def snapshot(self):
    zeros = self.theta.new_zeros(len(self.theta))
    return self.measure(self.h, self.theta, zeros, zeros)

  def tick(self):
    h, proposed = self.model.step(self.h, self.theta)
    theta = self.theta if self.frozen else proposed
    h_rms = (h - self.h).square().mean((1, 2, 3)).sqrt()
    angle_abs = (self.theta.new_zeros(len(theta)) if self.frozen
                 else angular_difference(theta, self.theta).abs().mean((1, 2)))
    self.p, self.metrics = self.measure(h, theta, h_rms, angle_abs)
    self.h.copy_(h)
    if not self.frozen:
      self.theta.copy_(theta)

  def advance(self):
    if self.graph is None:
      self.tick()
    else:
      self.graph.replay()
    return self.metrics


@torch.no_grad()
def verify_capture(model, device):
  rng = torch.Generator(device=device).manual_seed(44710)
  h, theta, pos = initial(2, device, "fixed", rng)
  target = targets(pos, offsets(device), 1)[:, 0].bool()
  for frozen in (False, True):
    a = Rollout(model, 2, device, frozen, False)
    b = Rollout(model, 2, device, frozen, True)
    for item in (a, b):
      item.set_state(h, theta, target)
    for _ in range(4):
      torch.testing.assert_close(a.advance(), b.advance())
    torch.testing.assert_close(a.h, b.h)
    torch.testing.assert_close(a.theta, b.theta)
  print("CUDA graph agrees with eager execution for dynamic and frozen angles", flush=True)


@torch.no_grad()
def make_anchors(args, model, coordinates):
  rng = torch.Generator(device=args.device).manual_seed(SEED)
  data = {"h": [], "theta": [], "pos": [], "prefix": []}
  for start in range(0, args.samples, args.batch):
    n = min(args.samples-start, args.batch)
    h, theta, pos = initial(n, args.device, "fixed", rng)
    target = targets(pos, coordinates, 1)[:, 0].bool()
    run = Rollout(model, n, args.device, False, args.capture)
    run.set_state(h, theta, target)
    prefix = h.new_empty(n, ANCHOR+1, len(METRICS))
    prefix[:, 0] = run.snapshot()[1]
    for t in range(1, ANCHOR+1):
      prefix[:, t] = run.advance()
    for name, array in (("h", run.h), ("theta", run.theta), ("pos", pos), ("prefix", prefix)):
      data[name].append(array.cpu().numpy())
  data = {name: np.concatenate(parts) for name, parts in data.items()}
  data["eligible"] = data["prefix"][:, ANCHOR, 0] == 0
  np.savez_compressed(args.output / "anchor_64.npz", **data)
  print(f"At step 64: {data['eligible'].sum()}/{args.samples} exact Js", flush=True)


class Recurrences:
  """Bounded lag buffers for the first eight control runs."""
  def __init__(self, args, pos):
    self.n = min(8, len(pos))
    self.first_time = 1024
    self.sample_every = 4
    n_lags = max(LAGS) // self.sample_every + 1
    self.h = torch.zeros(n_lags, self.n, SIZE, SIZE, 16, device=args.device)
    self.theta = self.h.new_zeros(n_lags, self.n, SIZE, SIZE)
    self.lags = torch.tensor(LAGS, device=args.device)
    self.samples = self.h.new_empty(max(0, args.steps - ANCHOR + 1), self.n, len(PROBES))
    local = torch.tensor(PROBES, device=args.device)
    self.row = (pos[:self.n, None] // SIZE + local[:, 0]) % SIZE
    self.col = (pos[:self.n, None] % SIZE + local[:, 1]) % SIZE
    self.batch = torch.arange(self.n, device=args.device)[:, None]
    self.values = []

  def record(self, t, run):
    self.samples[t-ANCHOR] = run.theta[self.batch, self.row, self.col]
    if t < self.first_time or t % self.sample_every:
      return
    slot = t // self.sample_every
    h, theta = run.h[:self.n], run.theta[:self.n]
    if t >= self.first_time + max(LAGS):
      indices = (slot - self.lags // self.sample_every) % len(self.h)
      distance = (h - self.h[indices]).square().mean((2, 3, 4)).sqrt()
      similarity = (theta - self.theta[indices]).cos().mean((2, 3))
      self.values.append(torch.stack((distance, similarity), dim=-1))
    self.h[slot % len(self.h)].copy_(h)
    self.theta[slot % len(self.theta)].copy_(theta)

  def save(self, path, steps):
    trace = self.samples.cpu().numpy()
    trace_time = np.arange(ANCHOR, steps+1)
    selected = trace[trace_time >= self.first_time].astype(np.float64)
    corr = np.empty((0, self.n, len(PROBES)))
    if len(selected):
      # Complex unit vectors give a periodicity diagnostic without unwrapping.
      phase = np.exp(1j * selected)
      power = np.abs(np.fft.fft(phase, n=2*len(phase), axis=0))**2
      max_lag = min(max(LAGS), len(phase)-1)
      counts = (len(phase) - np.arange(max_lag+1))[:, None, None]
      corr = np.fft.ifft(power, axis=0).real[:max_lag+1] / counts
    recurrences = (torch.stack(self.values).cpu().numpy() if self.values
                   else np.empty((0, len(LAGS), self.n, 2)))
    np.savez_compressed(path, traces=trace, trace_times=trace_time, probe_offsets=np.array(PROBES),
                        lags=np.array(LAGS), distances_and_angle_cosine=recurrences,
                        reference_times=np.arange(self.first_time+max(LAGS), steps+1, self.sample_every),
                        circular_autocorrelation=corr)


@torch.no_grad()
def continue_condition(args, model, coordinates, anchors, condition, permutation):
  eligible = anchors["eligible"]
  ids = np.arange(len(eligible)) if condition == "A" else np.flatnonzero(eligible)
  if len(ids) == 0:
    return None
  batches, shocks, frames, angles = [], [], [], []
  frame_times = [ANCHOR, ANCHOR]
  recurrences = None
  for start in range(0, len(ids), args.batch):
    selected = ids[start:start+args.batch]
    h, theta, pos = (torch.as_tensor(anchors[key][selected], device=args.device)
                     for key in ("h", "theta", "pos"))
    target = targets(pos, coordinates, 1)[:, 0].bool()
    if condition in ("C1", "C2"):
      new_theta = torch.zeros_like(theta)
    elif permutation is not None:
      indices = torch.as_tensor(permutation[selected], device=args.device, dtype=torch.long)
      flat = theta.flatten(1)
      permuted = flat.gather(1, indices)
      if not torch.equal(flat.sort(1).values, permuted.sort(1).values):
        raise AssertionError("Permutation changed the angle distribution")
      new_theta = permuted.reshape_as(theta)
    else:
      new_theta = theta
    shocks.append(angular_difference(new_theta, theta).abs().mean((1, 2)).cpu().numpy())
    run = Rollout(model, len(h), args.device, condition in ("B", "C2"), args.capture)
    run.set_state(h, new_theta, target)
    series = h.new_empty(len(h), args.steps+1, len(METRICS))
    series[:, :ANCHOR+1] = torch.as_tensor(anchors["prefix"][selected], device=args.device)
    p, metrics = run.snapshot()
    if not torch.equal(metrics[:, 0], series[:, ANCHOR, 0]):
      raise AssertionError("The intervention changed the immediate visible form")
    series[:, ANCHOR, 4] = metrics[:, 4]
    # Even if some controls are ineligible, use the first eligible example in every figure.
    wanted = int(np.flatnonzero(eligible)[0]) if eligible.any() else 0
    matches = np.flatnonzero(selected == wanted)
    example = int(matches[0]) if len(matches) else None
    if example is not None:
      frames.extend([p[example].cpu().numpy()] * 2)
      angles.extend([theta[example].cpu().numpy(), new_theta[example].cpu().numpy()])
    if condition == "A" and start == 0:
      recurrences = Recurrences(args, pos)
      recurrences.record(ANCHOR, run)
    for t in range(ANCHOR+1, args.steps+1):
      series[:, t] = run.advance()
      if recurrences is not None and start == 0:
        recurrences.record(t, run)
      if example is not None and (t in FRAMES or t == args.steps):
        frame_times.append(t)
        frames.append(run.p[example].cpu().numpy())
        angles.append(run.theta[example].cpu().numpy())
    batches.append(series.cpu().numpy())
  if recurrences is not None:
    recurrences.save(args.output / "control_recurrences.npz", args.steps)
  series = np.concatenate(batches)
  payload = {name: series[..., i].copy() for i, name in enumerate(METRICS)}
  payload["errors"] = payload["errors"].astype(np.int16)
  payload.update(ids=ids, anchor_angle_shock=np.concatenate(shocks), frame_times=np.array(frame_times),
                 frames=np.stack(frames), angles=np.stack(angles), example_source=wanted)
  np.savez_compressed(args.output / f"{condition}.npz", **payload)
  return payload


def summarize(payload, steps, keep):
  errors = payload["errors"][keep]
  exact = errors == 0
  n = len(errors)
  first = np.where(exact.any(1), exact.argmax(1), -1)
  time = np.arange(steps+1)[None, :]
  failure = (~exact) & (first[:, None] >= 0) & (time > first[:, None])
  first_failure = np.where(failure.any(1), failure.argmax(1), -1)
  post_error = (~exact) & (time > ANCHOR)
  first_post = np.where(post_error.any(1), post_error.argmax(1), -1)
  recovered = (exact & post_error.cumsum(1).astype(bool) & (time > ANCHOR)).any(1)
  sustained = (first[:, None] >= 0) & (time >= first[:, None]) & (
    (first_failure[:, None] < 0) | (time < first_failure[:, None]))
  post_stable = exact[:, ANCHOR:] & np.logical_and.accumulate(exact[:, ANCHOR:], axis=1)
  rows = np.flatnonzero(first_post >= 0)
  formation = first[first >= 0]
  summary = {
    "n": n, "ever_exact": int((first >= 0).sum()),
    "first_exact_median": float(np.median(formation)) if len(formation) else None,
    "end_exact_since_formation": int(sustained[:, -1].sum()),
    "end_exact_since_anchor": int(post_stable[:, -1].sum()),
    "post_first_failures": len(rows),
    "first_post_failure_delay_min": int((first_post[rows]-ANCHOR).min()) if len(rows) else None,
    "first_post_failure_delay_median": float(np.median(first_post[rows]-ANCHOR)) if len(rows) else None,
    "first_post_failure_delay_max": int((first_post[rows]-ANCHOR).max()) if len(rows) else None,
    "first_post_failure_mean_errors": float(errors[rows, first_post[rows]].mean()) if len(rows) else None,
    "recovered_after_post_error": int(recovered.sum()),
    "exact_at_end_after_post_error": int((exact[:, -1] & (first_post >= 0)).sum()),
    "mean_soft_iou_post_anchor": float(payload["soft_iou"][keep, ANCHOR+1:].mean()),
    "mean_final_errors": float(errors[:, -1].mean()),
    "mean_anchor_angle_shock": float(payload["anchor_angle_shock"][keep].mean()),
    "times": {},
  }
  for t in sorted({*TIMES, steps}):
    if t > steps:
      continue
    summary["times"][str(t)] = {
      "exact": int(exact[:, t].sum()),
      "sustained_since_formation": int(sustained[:, t].sum()),
      "sustained_since_anchor": int(post_stable[:, t-ANCHOR].sum()) if t >= ANCHOR else None,
      **{name: float(payload[name][keep, t].mean()) for name in METRICS},
    }
  return summary, first_failure, first_post


@torch.no_grad()
def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path)
  parser.add_argument("--device", default="cuda")
  parser.add_argument("--samples", type=int, default=256)
  parser.add_argument("--steps", type=int, default=4096)
  parser.add_argument("--batch", type=int, default=32)
  parser.add_argument("--capture", action="store_true")
  args = parser.parse_args()
  if args.steps <= ANCHOR or min(args.samples, args.batch) < 1:
    parser.error("positive counts and a horizon past the intervention are required")
  if args.capture and args.device != "cuda":
    parser.error("capture requires CUDA")
  torch.set_num_threads(2)
  source = Path(__file__).with_name("phase_b.pt")
  if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA:
    raise RuntimeError("Checkpoint differs from the archived Phase B")
  model = SteerableNCA().to(args.device).eval().requires_grad_(False)
  model.load_state_dict(torch.load(source, map_location=args.device, weights_only=True))
  coordinates = offsets(args.device)
  if args.capture:
    verify_capture(model, args.device)
  args.output.mkdir(parents=True, exist_ok=False)
  save_json(args.output / "config.json", {
    **vars(args), "output": str(args.output), "checkpoint_sha256": SOURCE_SHA,
    "anchor": ANCHOR, "seed": SEED, "permutation_seeds": PERMUTATION_SEEDS,
    "conditions": CONDITIONS, "torch": str(torch.__version__),
  })
  started = time.monotonic()
  make_anchors(args, model, coordinates)
  with np.load(args.output / "anchor_64.npz") as source_data:
    anchors = dict(source_data)
  permutations = {}
  for idx, seed in enumerate(PERMUTATION_SEEDS, 1):
    rng = np.random.default_rng(seed)
    permutations[f"D{idx}"] = np.stack([rng.permutation(SIZE**2)
                                         for _ in range(args.samples)]).astype(np.int16)
  np.savez_compressed(args.output / "permutations.npz", **permutations)
  results = {"eligible": int(anchors["eligible"].sum()), "n_source": args.samples, "conditions": {}}
  recovery = {}
  for condition in CONDITIONS:
    payload = continue_condition(args, model, coordinates, anchors, condition, permutations.get(condition))
    if payload is None:
      break
    keep = anchors["eligible"][payload["ids"]]
    if condition == "A":
      results["A_all"], _, _ = summarize(payload, args.steps, np.ones(len(keep), dtype=bool))
    if keep.any():
      report, first_failure, first_post = summarize(payload, args.steps, keep)
      results["conditions"][condition] = report
      recovery[condition] = np.stack((first_failure, first_post))
      print(f"{condition}: {report['end_exact_since_anchor']}/{report['n']} remained exact; "
            f"{report['recovered_after_post_error']} recovered at least once; "
            f"{time.monotonic()-started:.1f}s", flush=True)
    save_json(args.output / "results.json", results)
  np.savez_compressed(args.output / "event_times.npz", **recovery)
  (args.output / "completed").touch()


if __name__ == "__main__":
  main()
