"""Train the seeded model, test transfer, and optionally adapt to noise."""

import argparse
import json
import math
from pathlib import Path
import time

import torch

from evaluate import assess, equivariance
from model import ToroidalNCA, initial_state
from targets import orbit_loss, templates


def write_report(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class Trainer:
    def __init__(self, model, orbit, mode, batch, lr, capture, supervision=(32, 40, 48)):
        self.model, self.orbit, self.mode, self.batch = model, orbit, mode, batch
        self.supervision = supervision
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, capturable=capture)
        self.graph = None
        if capture:
            weights = {key: value.clone() for key, value in model.state_dict().items()}
            random_state = torch.cuda.get_rng_state()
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
            torch.cuda.set_rng_state(random_state)
            self.optimizer.zero_grad(set_to_none=True)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.body()

    def body(self):
        self.optimizer.zero_grad(set_to_none=True)
        state, _ = initial_state(self.batch, self.orbit.device, self.mode)
        kernels = self.model.kernels()
        snapshots = []
        for step in range(1, self.supervision[-1] + 1):
            state = self.model.step(state, kernels)
            if step in self.supervision:
                snapshots.append(self.model.logits(state))
        loss = orbit_loss(torch.stack(snapshots, dim=1), self.orbit)
        self.loss = loss.detach()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

    def __call__(self):
        if self.graph is None:
            self.body()
        else:
            self.graph.replay()


def phase(args, orbit, directory, mode, updates, initial=None):
    directory.mkdir()
    train_seed, val_seed = (186310, 186410) if mode == "seed" else (186320, 186420)
    if mode == "seed" and args.initialize:
        train_seed = 186311
    if mode == "seed" and args.seed_competition:
        train_seed = 186312
    torch.manual_seed(train_seed)
    model = ToroidalNCA(seed_competition=args.seed_competition).to(orbit.device)
    if initial is not None:
        model.load_state_dict(initial)
    trainer = Trainer(model, orbit, mode, args.batch, args.lr, args.capture, args.supervision)
    start = time.monotonic()
    best = None
    best_key = (-1, -1.0)
    with (directory / "validation.jsonl").open("w", encoding="utf-8") as history:
        for update in range(updates + 1):
            if update:
                trainer()
            if update % args.validate_every and update != updates:
                continue
            summary = assess(model, orbit, mode, args.validation_samples, val_seed, 48)
            loss = float(trainer.loss) if update else None
            if loss is not None and not math.isfinite(loss):
                raise FloatingPointError(f"{mode} update {update}: nonfinite loss")
            summary.update(update=update, last_loss=loss, elapsed_seconds=time.monotonic() - start)
            history.write(json.dumps(summary) + "\n")
            history.flush()
            key = summary["exact_fixed_pose_32_48"], summary["window_mean_soft_iou"]
            if key > best_key:
                best_key, best = key, summary
                torch.save(model.state_dict(), directory / "best.pt")
                write_report(directory / "best.json", best)
            print(f"{mode} {update}/{updates} | exact={key[0]}/{args.validation_samples} "
                  f"| exact48={summary['snapshots']['48']['exact']} | IoU={key[1]:.4f} "
                  f"| {summary['elapsed_seconds']:.1f}s", flush=True)
    torch.save(model.state_dict(), directory / "last.pt")
    model.load_state_dict(torch.load(directory / "best.pt", weights_only=True))
    return model, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--noise-updates", type=int, default=2000)
    parser.add_argument("--initialize", type=Path, help="Start seeded training from a saved state dict")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--validate-every", type=int, default=200)
    parser.add_argument("--validation-samples", type=int, default=64)
    parser.add_argument("--test-samples", type=int, default=256)
    parser.add_argument("--test-steps", type=int, default=256)
    parser.add_argument("--test-seed", type=int, default=186510)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--seed-competition", action="store_true")
    parser.add_argument("--supervision", type=int, nargs="+", default=(32, 40, 48))
    args = parser.parse_args()
    if min(args.updates, args.batch, args.validate_every, args.validation_samples, args.test_samples) < 1:
        parser.error("training and sample counts must be positive")
    if args.test_steps < 48 or args.noise_updates < 0 or args.lr <= 0:
        parser.error("require test steps >= 48, noise updates >= 0 and positive learning rate")
    if args.capture and args.device != "cuda":
        parser.error("capture requires --device cuda")
    if sorted(set(args.supervision)) != list(args.supervision) or args.supervision[0] < 1:
        parser.error("supervision steps must be positive and strictly increasing")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    orbit = templates(args.device)
    initial = None
    if args.initialize:
        initial = torch.load(args.initialize, map_location=args.device, weights_only=True)
    write_report(args.output / "config.json", {
        **vars(args), "output": str(args.output),
        "initialize": str(args.initialize) if args.initialize else None,
        "torch": str(torch.__version__),
        "train_seeds": [186312 if args.seed_competition else 186311 if initial else 186310, 186320],
        "orientation_groups": 4, "channels_per_group": 4, "hidden_per_group": 8,
        "noise_std": 0.10, "seed_amplitude": 2.0, "ink_weight": 8.0,
    })
    model, best = phase(args, orbit, args.output / "seed", "seed", args.updates, initial)
    check = equivariance(model)
    write_report(args.output / "equivariance_seed.json", check)
    seeded = assess(model, orbit, "seed", args.test_samples, args.test_seed, args.test_steps,
                    args.output / "seed_test.npz")
    write_report(args.output / "seed_test.json", seeded)
    seed_ready = best["exact_fixed_pose_32_48"] / args.validation_samples >= 0.9
    report = {"seed_ready": seed_ready, "seed_validation": best, "seed_test": seeded}
    # Decide whether to adapt on validation. Reuse the paired test seed
    # for an independent comparison of transfer and adaptation.
    noise_test_seed = args.test_seed + 10
    val = assess(model, orbit, "noise", args.validation_samples, 186420, 48)
    transfer = assess(model, orbit, "noise", args.test_samples, noise_test_seed, args.test_steps,
                      args.output / "noise_transfer.npz")
    write_report(args.output / "noise_transfer.json", transfer)
    report.update(noise_transfer=transfer, noise_validation=val)
    write_report(args.output / "results.json", report)
    if seed_ready and val["exact_fixed_pose_32_48"] / args.validation_samples < 0.9 and args.noise_updates:
        adapted, adapted_best = phase(args, orbit, args.output / "noise", "noise",
                                      args.noise_updates, model.state_dict())
        write_report(args.output / "equivariance_noise.json", equivariance(adapted))
        test = assess(adapted, orbit, "noise", args.test_samples, noise_test_seed, args.test_steps,
                      args.output / "noise_adapted.npz")
        report.update(noise_adapted=test, noise_adapted_validation=adapted_best)
    write_report(args.output / "results.json", report)
    (args.output / "completed").touch()


if __name__ == "__main__":
    main()
