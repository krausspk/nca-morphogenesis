"""Paired trajectory and stability figures for the held-out tests."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {"control": "Kontrolle", "phase_a": "Phase A", "phase_b": "Phase B"}
COLORS = {"control": "#596679", "phase_a": "#026f80", "phase_b": "#aa4e31"}


def plot(run):
  report = json.loads((run / "results.json").read_text())
  names = list(report["models"])
  figure, axes = plt.subplots(3, 2, figsize=(10.3, 8.4), sharex=True)
  snapshots, cells = plt.subplots(len(names), 8, figsize=(11.7, 1.5 * len(names) + 0.8),
                                  squeeze=False, constrained_layout=True)
  for row, name in enumerate(names):
    with np.load(run / name / "test_0.npz") as data:
      exact = data["errors"] == 0
      median = np.median(data["errors"], axis=0)
      series = (
        (median, 0, "Median der Pixelfehler"),
        (data["soft_iou"].mean(0), 0, "Mittlere Soft-IoU"),
        (exact.mean(0), 0, "Anteil exakter J"),
        (data["coherence"].mean(0), 0, "Orientierungskohärenz"),
        (data["h_step_rms"].mean(0), 1, "16D-Schrittänderung (RMS)"),
        (data["angle_step_mean_abs"].mean(0), 1, "Winkelschritt (rad, absolut)"),
      )
      for axis, (values, start, label) in zip(axes.flat, series):
        if start == 1:
          axis.set_yscale("symlog", linthresh=1e-6)
        axis.plot(np.arange(start, start+len(values)), values, label=LABELS[name], color=COLORS[name])
        axis.set_ylabel(label)
      tail = np.arange(32, exact.shape[1])
      survival = (data["stable_from32_last_step"][:, None] >= tail).mean(0)
      axes[1, 0].plot(tail, survival, color=COLORS[name], linestyle="--", linewidth=0.95)
      steps = data["frame_times"]
      canvas = data["frames"][0]
      height, width = canvas.shape[-2:]
      seed_row, seed_col = divmod(int(data["original_seed_position"][0]), width)
      shift = height // 2 - seed_row, width // 2 - seed_col
      for col, (t, image) in enumerate(zip(steps, canvas)):
        axis = cells[row, col]
        axis.imshow(np.roll(image, shift, (0, 1)), cmap="gray_r", vmin=0, vmax=1,
                    interpolation="nearest")
        if row == 0:
          axis.set_title(str(t))
      cells[row, 0].set_ylabel(LABELS[name], rotation=0, ha="right", va="center")
  for axis in axes.flat:
    axis.axvspan(32, 48, color="#718096", alpha=0.13)
    axis.grid(axis="y", alpha=0.19)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
  for axis in axes[-1]:
    axis.set_xlabel("Automatenschritt")
  for axis in cells.flat:
    axis.set_xticks([])
    axis.set_yticks([])
  axes[0, 1].legend(frameon=False)
  axes[1, 0].set_title("Gestrichelt: durchgehend exakt ab Schritt 32", fontsize=9)
  figure.tight_layout()
  snapshots.suptitle("Erste gepaarte Testtrajektorie bei 0° · Seed zentriert")
  figure.savefig(run / "test_curves.png", dpi=170)
  snapshots.savefig(run / "paired_trajectory.png", dpi=170)
  plt.close(figure)
  plt.close(snapshots)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", type=Path)
  plot(parser.parse_args().run)
