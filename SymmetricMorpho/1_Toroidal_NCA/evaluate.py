"""Independent geometric checks and held-out trajectory evaluation."""

from pathlib import Path

import numpy as np
import torch

from model import SIZE, initial_state, rotate_state
from targets import INK


@torch.no_grad()
def equivariance(model, steps=32):
    device = model.perception.device
    rng = torch.Generator(device=device).manual_seed(186201)
    seeded, _ = initial_state(2, device, "seed", rng)
    noise, _ = initial_state(2, device, "noise", rng)
    state = torch.cat((seeded, noise)).to(model.perception.dtype)
    kernels = model.kernels()
    errors = {}
    for turns in range(4):
        for shift in ((0, 0), (5, -7)):
            if not turns and shift == (0, 0):
                continue

            def transform(x):
                return rotate_state(x, turns).roll(shift, (-2, -1))

            a, b = state, transform(state)
            state_error = readout_error = 0.0
            for _ in range(steps):
                a, b = model.step(a, kernels), model.step(b, kernels)
                state_error = max(state_error, float((b - transform(a)).abs().max()))
                expected = torch.rot90(model.logits(a), turns, (-2, -1)).roll(shift, (-2, -1))
                readout_error = max(readout_error, float((model.logits(b) - expected).abs().max()))
            errors[f"{turns}:{shift}"] = {"state": state_error, "logits": readout_error}
    return errors


@torch.no_grad()
def assess(model, orbit, mode, samples, seed, steps, output=None, batch=16):
    device = orbit.device
    rng = torch.Generator(device=device).manual_seed(seed)
    kernels = model.kernels()
    all_errors, all_poses, all_quality = [], [], []
    window_errors, window_quality = [], []
    all_visible, all_seeds = [], []
    for start in range(0, samples, batch):
        state, positions = initial_state(min(batch, samples - start), device, mode, rng)
        visible = [model.logits(state).sigmoid()]
        for _ in range(steps):
            state = model.step(state, kernels)
            visible.append(model.logits(state).sigmoid())
        probabilities = torch.stack(visible, dim=1).flatten(2)
        binary = (probabilities >= 0.5).float()
        binary_overlap = binary @ orbit.T
        overlap = probabilities @ orbit.T
        # Prefer higher soft overlap among poses with the same pixel error.
        pose = (binary_overlap + 0.49 / INK * overlap).argmax(dim=-1)
        ink_count = binary.sum(dim=-1)
        soft_count = probabilities.sum(dim=-1, keepdim=True)
        best_overlap = overlap.amax(dim=-1)
        soft_iou = best_overlap / (INK + soft_count.squeeze(-1) - best_overlap)
        errors = ink_count + INK - 2 * binary_overlap.amax(dim=-1)
        # Use one common pose for the entire 32–48 stability window.
        stable_pose = binary_overlap[:, 32:49].sum(dim=1).argmax(dim=-1)
        stable_index = stable_pose[:, None, None].expand(-1, steps + 1, 1)
        stable_binary = binary_overlap.gather(2, stable_index).squeeze(2)
        stable_soft = overlap.gather(2, stable_index).squeeze(2)
        stable_error = ink_count + INK - 2 * stable_binary
        stable_iou = stable_soft / (INK + soft_count.squeeze(-1) - stable_soft)
        all_errors.append(errors.cpu().numpy().astype(np.int16))
        all_poses.append(pose.cpu().numpy().astype(np.int16))
        all_quality.append(soft_iou.cpu().numpy())
        window_errors.append(stable_error.cpu().numpy().astype(np.int16))
        window_quality.append(stable_iou.cpu().numpy())
        if output:
            all_visible.append(probabilities.cpu().numpy().astype(np.float16))
            if positions is not None:
                all_seeds.append(positions.cpu().numpy())
    errors = np.concatenate(all_errors)
    poses = np.concatenate(all_poses)
    quality = np.concatenate(all_quality)
    fixed_errors = np.concatenate(window_errors)
    fixed_quality = np.concatenate(window_quality)
    exact = errors == 0
    first = np.where(exact.any(axis=1), exact.argmax(axis=1), -1)
    exact_window = (fixed_errors[:, 32:49] == 0).all(axis=1)
    def distribution(pose):
        rotations = np.bincount(pose // (SIZE * SIZE), minlength=4)
        positions = np.bincount(pose % (SIZE * SIZE), minlength=SIZE * SIZE)
        return {
            "rotation_counts": rotations.tolist(),
            "position_counts": {
                f"{i // SIZE},{i % SIZE}": int(n) for i, n in enumerate(positions) if n
            },
        }

    formed = np.flatnonzero(first >= 0)
    same_pose_run = int((fixed_errors[:, 32:] == 0).all(axis=1).sum())
    report = {
        "mode": mode, "samples": samples, "seed": seed, "steps": steps,
        "ever_exact": int((first >= 0).sum()),
        "median_first_exact": float(np.median(first[first >= 0])) if (first >= 0).any() else None,
        "exact_fixed_pose_32_48": int(exact_window.sum()),
        "exact_fixed_pose_32_end": same_pose_run,
        "window_mean_min_fixed_soft_iou": float(fixed_quality[:, 32:49].min(axis=1).mean()),
        "window_mean_soft_iou": float(quality[:, 32:49].mean()),
        "snapshots": {
            str(t): {"exact": int(exact[:, t].sum()), "within_two": int((errors[:, t] <= 2).sum()),
                     "mean_soft_iou": float(quality[:, t].mean())}
            for t in (24, 32, 40, 48, 64, 96, 128, 256) if t <= steps
        },
        "exact_pose_at_first_formation": distribution(poses[formed, first[formed]]),
        "exact_pose_at_48": distribution(poses[exact[:, 48], 48]),
        "exact_pose_at_end": distribution(poses[exact[:, -1], -1]),
    }
    if output:
        visible = np.concatenate(all_visible).reshape(samples, steps + 1, SIZE, SIZE)
        np.savez_compressed(
            Path(output), visible=visible, pixel_errors=errors, best_binary_pose=poses,
            first_exact=first, best_soft_iou=quality, fixed_pose_errors=fixed_errors,
            fixed_pose_soft_iou=fixed_quality,
            seed_position=np.concatenate(all_seeds) if all_seeds else np.full(samples, -1),
        )
    return report
