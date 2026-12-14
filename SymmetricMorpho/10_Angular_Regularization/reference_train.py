"""Reproducible sequence of seeded controls and conditional follow-up assays."""

import argparse
import json
import math
from pathlib import Path
import time

import torch

from evaluate import assess
from model import SteerableNCA, initial
from targets import loss, offsets, targets
from verify import equivariance


SUPERVISION = (32, 36, 40, 44, 48)


def write_report(path, report):
  temporary = path.with_suffix(".tmp")
  temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  temporary.replace(path)


class Trainer:
  def __init__(self, model, coordinates, batch, mode, lr, capture, stochastic):
    self.model, self.coordinates, self.batch = model, coordinates, batch
    self.mode, self.stochastic = mode, stochastic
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
    h, theta, pos = initial(self.batch, self.coordinates.device, self.mode)
    target = targets(pos, self.coordinates, 4 if self.mode == "individual" else 1)
    snapshots = []
    for step in range(1, SUPERVISION[-1] + 1):
      h, theta = self.model.advance(h, theta, self.stochastic)
      if step in SUPERVISION:
        snapshots.append(self.model.logits(h))
    objective = loss(torch.stack(snapshots, dim=1), target)
    self.last_loss = objective.detach()
    objective.backward()
    self.last_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
    self.optimizer.step()

  def __call__(self):
    if self.graph is None:
      self.body()
    else:
      self.graph.replay()


def verify_capture(device):
  torch.manual_seed(85701)
  coordinates = offsets(device)
  model = SteerableNCA().to(device)
  other = SteerableNCA().to(device)
  other.load_state_dict(model.state_dict())
  a = Trainer(model, coordinates, 2, "fixed", 0.001, False, False)
  b = Trainer(other, coordinates, 2, "fixed", 0.001, True, False)
  rng = torch.cuda.get_rng_state()
  for _ in range(3):
    a()
  torch.cuda.set_rng_state(rng)
  for _ in range(3):
    b()
  torch.testing.assert_close(a.last_loss, b.last_loss, atol=1e-6, rtol=1e-5)
  for x, y in zip(model.parameters(), other.parameters()):
    torch.testing.assert_close(x, y, atol=3e-6, rtol=3e-5)
  print("CUDA graph and eager agree after three synchronous training updates", flush=True)


def phase(args, name, coordinates, mode, updates, initial_weights=None, stochastic=False):
  directory = args.output / name
  directory.mkdir()
  fixed = mode == "fixed"
  torch.manual_seed(85720 if fixed else 85721)
  model = SteerableNCA().to(args.device)
  if initial_weights is not None:
    model.load_state_dict(initial_weights)
  lr = 0.001 if fixed else 0.0006
  trainer = Trainer(model, coordinates, args.batch, mode, lr, args.capture, stochastic)
  best = (-1, -1.0)
  start = time.monotonic()
  with (directory / "validation.jsonl").open("w", encoding="utf-8") as history:
    for update in range(updates + 1):
      if update:
        trainer()
      if update % args.validate_every and update != updates:
        continue
      result = assess(model, coordinates, samples=args.validation, seed=85730 if fixed else 85731,
                      steps=48, mode=mode, stochastic=stochastic)
      objective, norm = (float(trainer.last_loss), float(trainer.last_norm)) if update else (None, None)
      if update and not all(map(math.isfinite, (objective, norm))):
        raise FloatingPointError(f"{name} update {update}: nonfinite loss or gradient")
      result.update(update=update, loss=objective, grad_norm=norm,
                    seconds=round(time.monotonic() - start, 2))
      history.write(json.dumps(result) + "\n")
      history.flush()
      exact = result["times"]["48"]["exact_fixed_pose_since_32"]
      key = exact, result["mean_soft_iou_32_48"]
      if key > best:
        best = key
        torch.save(model.state_dict(), directory / "best.pt")
        write_report(directory / "best.json", result)
      print(f"{name} {update}/{updates}: stable={exact}/{args.validation}, "
            f"exact48={result['times']['48']['exact']}, IoU={key[1]:.4f}, {result['seconds']}s", flush=True)
  torch.save(model.state_dict(), directory / "last.pt")
  model.load_state_dict(torch.load(directory / "best.pt", weights_only=True))
  write_report(directory / "equivariance_float32.json", equivariance(model))
  write_report(directory / "equivariance_float64.json", equivariance(model.double()))
  return model.float()


def held_out(args, name, model, coordinates, *, seed, **kwargs):
  report = assess(model, coordinates, samples=args.test_samples, seed=seed, steps=args.test_steps,
                  output=args.output / f"{name}.npz", **kwargs)
  write_report(args.output / f"{name}.json", report)
  n = report["times"]["48"]["exact_fixed_pose_since_32"]
  print(f"{name}: stable {n}/{args.test_samples}, ever exact {report['ever_exact']}/{args.test_samples}",
        flush=True)
  return report


def reliable(report):
  return report["times"]["48"]["exact_fixed_pose_since_32"] >= 0.9 * report["samples"]


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("output", type=Path)
  parser.add_argument("--device", default="cuda")
  parser.add_argument("--capture", action="store_true")
  parser.add_argument("--control-updates", type=int, default=6000)
  parser.add_argument("--validate-every", type=int, default=200)
  parser.add_argument("--validation", type=int, default=64)
  parser.add_argument("--batch", type=int, default=8)
  args = parser.parse_args()
  torch.set_num_threads(2)
  if args.capture:
    verify_capture(args.device)
  args.output.mkdir(parents=True, exist_ok=False)
  coordinates = offsets(args.device)
  write_report(args.output/"config.json", {
    **vars(args), "output":str(args.output), "torch":str(torch.__version__),
    "train_seed":85720, "validation_seed":85730, "learning_rate":0.001,
    "supervision":SUPERVISION, "ink_weight":4.0,
  })
  phase(args,"control",coordinates,"fixed",args.control_updates)
  (args.output/"completed").touch()


if __name__=="__main__":
  main()
