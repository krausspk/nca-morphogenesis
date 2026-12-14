"""Fine-tune the archived model on longer seeded and mature-state rollouts."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from stability_evaluate import assess, equivariance
from model import SIZE, SteerableNCA, initial
from targets import offsets, targets


A_PLAN = ((64, 400, 0.0002), (96, 500, 0.0002), (128, 900, 0.00012))
B_PLAN = (128, 1500, 0.0001)
SEED_TIMES = (32, 40, 48, 56, 64, 80, 96, 112, 128)
POOL_TIMES = (1, 8, 16, 32, 48, 64, 96, 128)
AGES = (48, 64, 96, 128, 192, 256)
VALIDATION_SEED = 85830
TEST_SEED = 85840
CAPACITY = 256


def write_json(path, value):
  temp = path.with_suffix(".tmp")
  temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
  temp.replace(path)


def criterion(summary):
  times = summary["times"]
  if times["48"]["stable_since_32"] < 0.9 * summary["samples"]:
    return None
  return tuple(times[str(t)]["stable_since_32"] for t in (512, 256, 128, 96)) + (
    summary["mean_soft_iou_all"],
  )


class Pool:
  """A rolling set of complete, pixel-exact states from separate training starts."""
  def __init__(self, coordinates):
    self.coordinates = coordinates
    device = coordinates.device
    self.h = torch.zeros(CAPACITY, SIZE, SIZE, 16, device=device)
    self.theta = torch.zeros(CAPACITY, SIZE, SIZE, device=device)
    self.pos = torch.zeros(CAPACITY, dtype=torch.long, device=device)
    self.valid = torch.zeros((), device=device)
    self.size = 0
    self.rng = torch.Generator(device=device).manual_seed(85822)

  @torch.no_grad()
  def refresh(self, model):
    device = self.coordinates.device
    h, theta, pos = initial(64, device, "fixed", self.rng)
    target = targets(pos, self.coordinates, 1)[:, 0].bool()
    wanted = torch.randint(len(AGES), (len(pos),), device=device, generator=self.rng)
    accepted_h, accepted_theta = torch.zeros_like(h), torch.zeros_like(theta)
    accepted_age = torch.zeros_like(pos)
    for t in range(1, AGES[-1] + 1):
      h, theta = model.step(h, theta)
      if t in AGES:
        exact = ((model.logits(h).sigmoid() >= 0.5) == target).all((1, 2))
        retain = exact & (wanted >= AGES.index(t))
        accepted_h[retain], accepted_theta[retain], accepted_age[retain] = h[retain], theta[retain], t
    keep = accepted_age > 0
    n = int(keep.sum())
    for bank, incoming in ((self.h, accepted_h), (self.theta, accepted_theta), (self.pos, pos)):
      combined = torch.cat((bank[:self.size], incoming[keep]))[-CAPACITY:]
      bank[:len(combined)].copy_(combined)
    self.size = min(CAPACITY, self.size + n)
    self.valid.fill_(self.size)
    return {"added": n, "pool_size": self.size,
            "added_ages": {str(t): int((accepted_age == t).sum()) for t in AGES}}

  def sample(self, n):
    ids = (torch.rand(n, device=self.pos.device) * self.valid).long()
    return self.h[ids], self.theta[ids], self.pos[ids]


class Trainer:
  def __init__(self, model, coordinates, batch, horizon, lr, capture, pool=None):
    self.model, self.coordinates, self.batch = model, coordinates, batch
    self.horizon, self.pool = horizon, pool
    self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, capturable=capture, foreach=False)
    self.graph = None
    if capture:
      weights = {key: value.clone() for key, value in model.state_dict().items()}
      rng = torch.cuda.get_rng_state()
      stream = torch.cuda.Stream()
      stream.wait_stream(torch.cuda.current_stream())
      with torch.cuda.stream(stream):
        for _ in range(3):
          self.body()
      torch.cuda.current_stream().wait_stream(stream)
      model.load_state_dict(weights)
      for state in self.optimizer.state.values():
        for value in state.values():
          value.zero_()
      torch.cuda.set_rng_state(rng)
      self.optimizer.zero_grad(set_to_none=True)
      self.graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(self.graph):
        self.body()

  def body(self):
    self.optimizer.zero_grad(set_to_none=True)
    n_seed = self.batch if self.pool is None else self.batch // 2
    h, theta, pos = initial(n_seed, self.coordinates.device, "fixed")
    if self.pool is not None:
      old_h, old_theta, old_pos = self.pool.sample(self.batch - n_seed)
      h, theta, pos = torch.cat((h, old_h)), torch.cat((theta, old_theta)), torch.cat((pos, old_pos))
    target = targets(pos, self.coordinates, 1)[:, 0]
    weight = 1 + 3 * target
    fresh, mature = [], []
    for t in range(1, self.horizon + 1):
      h, theta = self.model.step(h, theta)
      if t in SEED_TIMES or (self.pool is not None and t in POOL_TIMES):
        logits = self.model.logits(h)
        error = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).mean((1, 2))
        if t in SEED_TIMES:
          fresh.append(error[:n_seed])
        if self.pool is not None and t in POOL_TIMES:
          mature.append(error[n_seed:])

    def penalize(values):
      errors = torch.stack(values, dim=1)
      return errors.mean() + 0.5 * errors.amax(dim=1).mean()

    objective = penalize(fresh)
    if self.pool is not None:
      objective = (objective + penalize(mature)) / 2
    self.loss = objective.detach()
    objective.backward()
    self.norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
    self.optimizer.step()

  def __call__(self):
    if self.graph is None:
      self.body()
    else:
      self.graph.replay()


def phase(args, coordinates, model, plan, directory, pool=None, stop_at_512=False):
  directory.mkdir()
  best = None
  best_key = None
  started = time.monotonic()
  total = 0
  with (directory / "validation.jsonl").open("w", encoding="utf-8") as history, \
       (directory / "pool.jsonl").open("w", encoding="utf-8") as pool_log:
    def validate(stage, t, trainer):
      nonlocal best, best_key
      result = assess(model, coordinates, args.validation, VALIDATION_SEED)
      loss = float(trainer.loss) if trainer else None
      norm = float(trainer.norm) if trainer else None
      if trainer and not all(map(math.isfinite, (loss, norm))):
        raise FloatingPointError(f"{directory.name} update {total}: nonfinite loss or gradient")
      result.update(update=total, horizon=stage, stage_update=t, loss=loss, grad_norm=norm,
                    seconds=round(time.monotonic() - started, 2))
      history.write(json.dumps(result) + "\n")
      history.flush()
      key = criterion(result)
      if key is not None and (best_key is None or key > best_key):
        best, best_key = result, key
        torch.save(model.state_dict(), directory / "best.pt")
        write_json(directory / "best.json", result)
      times = result["times"]
      stable = [times[str(step)]["stable_since_32"] for step in (48, 128, 256, 512)]
      print(f"{directory.name} {total} (T={stage}): stable 48/128/256/512={stable}, "
            f"IoU={result['mean_soft_iou_all']:.4f}, {result['seconds']}s", flush=True)

    def refresh():
      result = pool.refresh(model)
      if pool.size < args.batch:
        raise RuntimeError("Too few exact states to start the mature-state training")
      pool_log.write(json.dumps({"update": total, **result}) + "\n")
      pool_log.flush()

    validate(plan[0][0], 0, None)
    if pool is not None:
      refresh()
    for horizon, updates, lr in plan:
      trainer = Trainer(model, coordinates, args.batch, horizon, lr, args.capture, pool)
      for t in range(1, updates + 1):
        trainer()
        total += 1
        if total % args.validate_every == 0 or t == updates:
          validate(horizon, t, trainer)
          if stop_at_512 and best and best["times"]["512"]["stable_since_32"] == args.validation:
            break
        if pool is not None and total % 100 == 0 and t < updates:
          refresh()
      del trainer
      if stop_at_512 and best and best["times"]["512"]["stable_since_32"] == args.validation:
        break
    torch.save(model.state_dict(), directory / "last.pt")
  if best is None:
    raise RuntimeError(f"{directory.name}: no checkpoint preserves the early window")
  model.load_state_dict(torch.load(directory / "best.pt", weights_only=True))
  return best


def verify_capture(model, coordinates, batch):
  torch.manual_seed(85801)
  other = SteerableNCA().to(coordinates.device)
  other.load_state_dict(model.state_dict())
  a = Trainer(model, coordinates, batch, 48, 0.0002, False)
  b = Trainer(other, coordinates, batch, 48, 0.0002, True)
  rng = torch.cuda.get_rng_state()
  for _ in range(2):
    a()
  torch.cuda.set_rng_state(rng)
  for _ in range(2):
    b()
  torch.testing.assert_close(a.loss, b.loss, atol=1e-6, rtol=1e-5)
  for x, y in zip(model.parameters(), other.parameters()):
    torch.testing.assert_close(x, y, atol=3e-6, rtol=3e-5)
  print("CUDA graph and eager agree after two optimizer updates", flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path)
  parser.add_argument("--device", default="cuda")
  parser.add_argument("--source", type=Path, default=Path(__file__).parent / "runs/formation_v1/control/best.pt")
  parser.add_argument("--capture", action="store_true")
  parser.add_argument("--validation", type=int, default=64)
  parser.add_argument("--test-samples", type=int, default=256)
  parser.add_argument("--validate-every", type=int, default=100)
  parser.add_argument("--batch", type=int, default=8)
  parser.add_argument("--smoke", action="store_true", help="Run one update per phase to verify the pipeline")
  args = parser.parse_args()
  if args.batch < 2 or args.batch % 2 or min(args.validation, args.validate_every, args.test_samples) < 1:
    parser.error("positive sample counts and an even batch of at least two are required")
  if args.capture and args.device != "cuda":
    parser.error("CUDA capture requires --device cuda")
  torch.set_num_threads(2)
  source_hash = hashlib.sha256(args.source.read_bytes()).hexdigest()
  coordinates = offsets(args.device)
  model = SteerableNCA().to(args.device)
  original = torch.load(args.source, map_location=args.device, weights_only=True)
  model.load_state_dict(original)
  if args.capture:
    verify_capture(model, coordinates, 2)
    model.load_state_dict(original)
  args.output.mkdir(parents=True, exist_ok=False)
  plan_a = ((64, 1, 0.0002),) if args.smoke else A_PLAN
  plan_b = ((64, 1, 0.0001),) if args.smoke else (B_PLAN,)
  write_json(args.output / "config.json", {
    **vars(args), "output": str(args.output), "source": args.source.name, "source_sha256": source_hash,
    "phase_a": plan_a, "phase_b": plan_b, "seed_times": SEED_TIMES, "pool_times": POOL_TIMES,
    "pool_ages": AGES, "phase_seeds": [85820, 85821], "pool_seed": 85822,
    "validation_seed": VALIDATION_SEED, "test_seed": TEST_SEED, "threshold": 0.9,
    "torch": str(torch.__version__),
  })
  torch.manual_seed(85820)
  a = phase(args, coordinates, model, plan_a, args.output / "phase_a")
  selected = "phase_a"
  phases = {"phase_a": a}
  if a["times"]["512"]["stable_since_32"] < 0.9 * args.validation:
    torch.manual_seed(85821)
    b = phase(args, coordinates, model, plan_b, args.output / "phase_b", Pool(coordinates))
    phases["phase_b"] = b
    if criterion(b) > criterion(a):
      selected = "phase_b"
  write_json(args.output / "selection.json", {"selected": selected, "validation": phases})

  checkpoints = {"control": original}
  checkpoints.update({name: torch.load(args.output / name / "best.pt", weights_only=True)
                      for name in phases})
  results = {}
  for name, weights in checkpoints.items():
    directory = args.output / name
    directory.mkdir(exist_ok=True)
    model.load_state_dict(weights)
    write_json(directory / "equivariance_float32.json", equivariance(model, args.device))
    write_json(directory / "equivariance_float64.json", equivariance(model.double(), args.device))
    model.float()
    results[name] = []
    for turns in range(4):
      result = assess(model, coordinates, args.test_samples, TEST_SEED, turns=turns,
                      output=directory / f"test_{turns*90}.npz")
      results[name].append(result)
      stable = [result["times"][str(t)]["stable_since_32"] for t in (48, 128, 256, 512)]
      print(f"{name} {turns*90}°: stable 48/128/256/512={stable}/{args.test_samples}", flush=True)
    write_json(directory / "test.json", results[name])
  write_json(args.output / "results.json", {"selected": selected, "models": results})
  (args.output / "completed").touch()


if __name__ == "__main__":
  main()
