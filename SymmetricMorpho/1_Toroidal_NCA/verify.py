"""Check orbit construction, training objective, and local dynamics."""

import argparse

import torch
from torch.nn import functional as F

from evaluate import equivariance
from model import SIZE, ToroidalNCA, initial_state, rotate_state
from targets import INK, orbit_loss, templates
from train import Trainer


def verify(device, seed_competition):
    torch.manual_seed(186110)
    orbit = templates(device)
    assert tuple(orbit.shape) == (4 * SIZE**2, SIZE**2)
    assert torch.unique(orbit, dim=0).shape == orbit.shape
    assert (orbit.sum(dim=1) == INK).all()
    variants = orbit.reshape(4, SIZE, SIZE, SIZE, SIZE)
    base = variants[0, 0, 0]
    for turn in range(4):
        rotated = torch.rot90(base, turn)
        # Rotation here is of the full lattice, so the top-left origin moves.
        offset = ((0, 0), (SIZE - 8, 0), (SIZE - 8, SIZE - 8), (0, SIZE - 8))[turn]
        assert torch.equal(variants[turn, offset[0], offset[1]], rotated)
    assert torch.equal(variants[0, 22, 23], base.roll((22, 23), (0, 1)))

    logits = torch.randn(2, 3, SIZE, SIZE, device=device, requires_grad=True)
    actual = orbit_loss(logits, orbit)
    masks = orbit[None, None].expand(2, 3, -1, -1)
    broadcast_logits = logits.flatten(2).unsqueeze(2).expand_as(masks)
    expected = F.binary_cross_entropy_with_logits(
        broadcast_logits, masks, pos_weight=logits.new_tensor(8.0), reduction="none"
    ).mean(dim=(1, 3)).amin(dim=1).mean()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0],
                               torch.autograd.grad(expected, logits)[0])
    moved = logits.rot90(1, (-2, -1)).roll((9, -3), (-2, -1))
    torch.testing.assert_close(orbit_loss(moved, orbit), actual)

    model = ToroidalNCA(seed_competition=seed_competition).to(device)
    report = equivariance(model)
    assert max(max(errors.values()) for errors in report.values()) < 1e-5
    seed, position = initial_state(1, device, "seed", noise=0)
    row, col = divmod(int(position.item()), SIZE)
    centered = seed.roll((-row, -col), (-2, -1))
    torch.testing.assert_close(rotate_state(centered, 1).roll((1, 0), (-2, -1)), centered)
    with torch.no_grad():
        kernels = model.kernels()
        difference = (model.step(centered, kernels) - model.step(torch.zeros_like(seed), kernels))
        mask = torch.zeros(SIZE, SIZE, device=device, dtype=torch.bool)
        mask[0, [0, 1, -1]] = True
        mask[[1, -1], 0] = True
        outside = difference[..., ~mask]
        torch.testing.assert_close(outside, torch.zeros_like(outside), atol=1e-6, rtol=0)
        assert difference[..., 0, -1].abs().max() > 1e-4
        assert difference[..., -1, 0].abs().max() > 1e-4
    print(f"{device}: orbit, loss and gradient, initialization, locality and equivariance pass")


def verify_capture(seed_competition):
    device = "cuda"
    torch.manual_seed(186120)
    orbit = templates(device)
    eager = ToroidalNCA(seed_competition=seed_competition).to(device)
    captured = ToroidalNCA(seed_competition=seed_competition).to(device)
    captured.load_state_dict(eager.state_dict())
    plain = Trainer(eager, orbit, "seed", 2, 0.001, False)
    graph = Trainer(captured, orbit, "seed", 2, 0.001, True)
    initial_rng = torch.cuda.get_rng_state()
    for _ in range(3):
        plain()
    torch.cuda.set_rng_state(initial_rng)
    for _ in range(3):
        graph()
    torch.testing.assert_close(plain.loss, graph.loss, atol=1e-6, rtol=1e-5)
    for a, b in zip(eager.parameters(), captured.parameters()):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-5)
    print("CUDA graph and eager training agree after three updates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed-competition", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    verify(args.device, args.seed_competition)
    if args.device == "cuda":
        verify_capture(args.seed_competition)
