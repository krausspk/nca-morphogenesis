"""Numerical checks for the geometry, local stencil, and training loss."""

import argparse
import json
from pathlib import Path

import torch

from model import SIZE, SteerableNCA, angular_difference, initial, rotate
from targets import INK, loss, offsets, targets


@torch.no_grad()
def equivariance(model, steps=32, stochastic=False):
  device = next(model.parameters()).device
  dtype = next(model.parameters()).dtype
  rng = torch.Generator(device=device).manual_seed(22710)
  states = [initial(2, device, mode, rng) for mode in ("fixed", "individual")]
  h = torch.cat([item[0] for item in states]).to(dtype)
  theta = torch.cat([item[1] for item in states]).to(dtype)
  reference = []
  x, a = h, theta
  masks = []
  for _ in range(steps):
    schedule = [torch.rand(theta.shape, device=device, generator=rng) < 0.5
                for _ in range(2)] if stochastic else [None]
    masks.append(schedule)
    for mask in schedule:
      x, a = model.step(x, a, mask)
    reference.append((x, a))
  result = {}
  for turns in range(4):
    for shift in ((0, 0), (5, -7), (-11, 3), (23, 23)):
      def transform(x, a):
        y, b = rotate(x, a, turns)
        return y.roll(shift, (1, 2)), b.roll(shift, (1, 2))

      x, a = transform(h, theta)
      maxima = torch.zeros(3, device=device, dtype=dtype)
      for expected, schedule in zip(reference, masks):
        for mask in schedule:
          transformed = None if mask is None else mask.rot90(turns, (1, 2)).roll(shift, (1, 2))
          x, a = model.step(x, a, transformed)
        y, b = transform(*expected)
        errors = torch.stack(((x - y).abs().max(), angular_difference(a, b).abs().max(),
                              (model.logits(x) - model.logits(y)).abs().max()))
        maxima = torch.maximum(maxima, errors)
      result[f"{turns}:{shift}"] = dict(zip(("h", "theta", "logits"), maxima.tolist()))
  return result


def verify(device):
  torch.manual_seed(22700)
  model = SteerableNCA().to(device).double()
  result = equivariance(model)
  assert max(max(item.values()) for item in result.values()) < 1e-10, result
  h, theta, pos = initial(2, device, "individual")
  h, theta = h.double(), theta.double()
  h.requires_grad_()
  theta.requires_grad_()
  assert torch.autograd.gradcheck(
    lambda x, a: tuple(v[:, :2, :2] for v in model.step(x, a)),
    (h[:, :4, :4].contiguous(), theta[:, :4, :4].contiguous()),
    fast_mode=True,
  )
  centered = torch.zeros_like(h)
  seeded = centered.clone()
  seeded[:, 0, 0, :4] = 2
  x, _ = model.step(centered, theta)
  y, _ = model.step(seeded, theta)
  affected = (x - y).abs().amax((0, 3)) > 1e-10
  assert set(map(tuple, affected.nonzero().tolist())) == {
    (0, 0), (0, 1), (0, SIZE-1), (1, 0), (SIZE-1, 0)
  }
  coordinates = offsets(device)
  target = targets(pos, coordinates)
  assert (target.sum((-2, -1)) == INK).all()
  assert torch.unique(target[0].flatten(1), dim=0).shape[0] == 4
  for turns in range(4):
    moved = torch.arange(SIZE**2, device=device).reshape(SIZE, SIZE).rot90(-turns).flatten()[pos]
    torch.testing.assert_close(targets(moved, coordinates)[:, turns],
                               target[:, 0].rot90(turns, (-2, -1)))
  logits = torch.randn(2, 3, SIZE, SIZE, device=device, dtype=torch.float64, requires_grad=True)
  assert torch.autograd.gradcheck(lambda z: loss(z, target), (logits,), fast_mode=True)
  expected = torch.stack([
    torch.nn.functional.binary_cross_entropy_with_logits(
      logits, pose[:, None].expand_as(logits).to(logits.dtype), pos_weight=logits.new_tensor(4.0),
      reduction="none"
    ).mean((1, 2, 3)) for pose in target.unbind(dim=1)
  ]).amin(dim=0).mean()
  torch.testing.assert_close(loss(logits, target), expected)
  for _ in range(256):
    with torch.no_grad():
      h, theta = model.step(h, theta)
  assert torch.isfinite(h).all() and torch.isfinite(theta).all()
  return result


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--checkpoint", type=Path)
  parser.add_argument("--output", type=Path)
  parser.add_argument("--stochastic", action="store_true")
  args = parser.parse_args()
  torch.set_num_threads(2)
  if args.checkpoint:
    model = SteerableNCA().to(args.device).double()
    model.load_state_dict(torch.load(args.checkpoint, map_location=args.device, weights_only=True))
    result = equivariance(model, stochastic=args.stochastic)
  else:
    result = verify(args.device)
  encoded = json.dumps(result, indent=2) + "\n"
  if args.output:
    args.output.write_text(encoded)
  print(f"{args.device}: {len(result)} transformations; maximum error "
        f"{max(max(item.values()) for item in result.values()):.3g}")
