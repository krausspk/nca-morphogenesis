"""Plot formation and persistence from a run's held-out trajectories."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CASES = (
    ("seed_test", "Samenzelle"),
    ("noise_transfer", "Rauschen · vor Anpassung"),
    ("noise_adapted", "Rauschen · nach Anpassung"),
)


def plot_run(run):
    cases = [(run / f"{stem}.npz", label) for stem, label in CASES
             if (run / f"{stem}.npz").is_file()]
    if not cases:
        raise FileNotFoundError("No held-out NPZ trajectories in the run directory")
    colors = ("#087e88", "#b74437", "#6e4b9e")
    figure, (exact_ax, quality_ax) = plt.subplots(2, 1, figsize=(8.4, 5.8), sharex=True)
    times = (0, 16, 24, 32, 40, 48, 96, 256)
    frames, frame_axes = plt.subplots(len(cases), len(times), squeeze=False,
                                     figsize=(11.5, 1.6 * len(cases) + 0.6))
    for row, ((path, label), color) in enumerate(zip(cases, colors)):
        with np.load(path) as data:
            exact = data["pixel_errors"] == 0
            quality = data["best_soft_iou"]
            visible = data["visible"][0].astype(np.float32)
        exact_ax.plot(exact.mean(axis=0), color=color, label=label, linewidth=1.7)
        quality_ax.plot(quality.mean(axis=0), color=color, linewidth=1.7)
        for col, time in enumerate(times):
            axis = frame_axes[row, col]
            axis.set_xticks([])
            axis.set_yticks([])
            if time >= len(visible):
                axis.set_axis_off()
                continue
            axis.imshow(visible[time], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            if row == 0:
                axis.set_title(str(time))
        frame_axes[row, 0].set_ylabel(label.replace(" · ", "\n"), rotation=0,
                                     ha="right", va="center", labelpad=10)

    for axis, label in zip((exact_ax, quality_ax), ("Anteil exakter J", "Mittlere Soft-IoU")):
        axis.set_ylabel(label)
        axis.set_ylim(-0.025, 1.025)
        axis.axvspan(32, 48, color="#718096", alpha=0.13)
        axis.grid(axis="y", alpha=0.2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    exact_ax.legend(loc="upper right", frameon=False)
    quality_ax.set_xlabel("Automatenschritt")
    figure.tight_layout()
    frames.suptitle("Erste Testtrajektorie je Bedingung · Automatenschritte")
    frames.tight_layout()
    figure.savefig(run / "test_curves.png", dpi=170)
    frames.savefig(run / "test_snapshots.png", dpi=170)
    plt.close(figure)
    plt.close(frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    plot_run(parser.parse_args().run)
