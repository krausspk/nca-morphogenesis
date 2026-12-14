"""Scientific figures from saved trajectories."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


CONDITIONS = {
  "global_0": "Global 0°",
  "global_90": "Global 90°",
  "global_180": "Global 180°",
  "global_270": "Global 270°",
  "individual_transfer": "Individuell · Transfer",
  "individual_sync_test": "Individuell · synchron",
  "individual_stochastic_test": "Individuell · stochastisch",
  "noise_transfer": "Ohne Samenzelle",
}


def plot(run):
  measures, panels = plt.subplots(2, 2, figsize=(10.4, 6.6), sharex=True)
  metrics = (
    ("errors", "Anteil pixelgenauer J"),
    ("soft", "Mittlere Soft-IoU"),
    ("coherence", "Winkelkorrelation\nbenachbarter Zellen"),
    ("resultant", "Globaler Resultantenbetrag"),
  )
  names = [name for name in CONDITIONS if (run / f"{name}.npz").is_file()]
  if not names:
    raise FileNotFoundError(f"Keine Testdaten in {run}")
  grid, axes = plt.subplots(len(names), 7, figsize=(12.4, len(names) * 1.56 + 0.8),
                            squeeze=False, constrained_layout=True)
  normalizer = Normalize(0, 2 * np.pi)
  color_map = plt.get_cmap("twilight")
  coord = np.arange(1, 24, 2)
  x, y = np.meshgrid(coord, coord)
  curves = {}
  for row, name in enumerate(names):
    with np.load(run / f"{name}.npz") as values:
      if name == "noise_transfer":
        shift = (0, 0)
      else:
        seed_row, seed_col = divmod(int(values["position"][0]), 24)
        shift = (12 - seed_row, 12 - seed_col)
      group = ("Global · vier Drehungen"
               if name.startswith("global_") and "global_270" in names else CONDITIONS[name])
      samples = [(values[key] if key != "errors" else values[key] == 0).mean(axis=0)
                 for key, _ in metrics]
      curves.setdefault(group, []).append(samples)
      for col, time in enumerate(values["frame_times"]):
        axis = axes[row, col]
        visible = np.roll(values["frames"][0, col], shift, (0, 1))
        angle_grid = np.roll(values["angles"][0, col], shift, (0, 1))
        theta = angle_grid[np.ix_(coord, coord)]
        axis.imshow(visible, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        axis.quiver(x, y, np.cos(theta), -np.sin(theta), color=color_map(normalizer(theta)).reshape(-1, 4),
                    angles="xy", scale_units="xy", scale=0.62, pivot="mid", width=0.009)
        if row == 0:
          axis.set_title(str(time))
      for axis in axes[row, len(values["frame_times"]):]:
        axis.axis("off")
    for axis in axes[row]:
      axis.set_xticks([])
      axis.set_yticks([])
    axes[row, 0].set_ylabel(CONDITIONS[name].replace(" · ", "\n"), rotation=0,
                            ha="right", va="center", fontsize=8)
  for index, (axis, (_, label)) in enumerate(zip(panels.flat, metrics)):
    for group, series in curves.items():
      axis.plot(np.asarray(series)[:, index].mean(axis=0), label=group, linewidth=1.45)
    axis.set_ylabel(label)
    axis.axvspan(32, 48, color="#718096", alpha=0.12)
    axis.grid(axis="y", alpha=0.22)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
  for axis in panels[1]:
    axis.set_xlabel("Automatenschritt")
  panels[0, 1].legend(frameon=False, fontsize=8, loc="best")
  measures.tight_layout()
  grid.suptitle("Sichtbares Muster und Winkel · erste Testtrajektorie je Bedingung, Seed zentriert",
                fontsize=13)
  bar = grid.colorbar(plt.cm.ScalarMappable(norm=normalizer, cmap=color_map), ax=axes,
                      ticks=np.arange(5) * np.pi / 2, fraction=0.024, pad=0.02)
  bar.ax.set_yticklabels(("0°", "90°", "180°", "270°", "360°"))
  measures.savefig(run / "test_curves.png", dpi=170)
  grid.savefig(run / "orientation_fields.png", dpi=170)
  plt.close(measures)
  plt.close(grid)
  diagnostic_path = run / "individual_orientation_diagnostics.json"
  if diagnostic_path.is_file():
    plot_angle_distribution(run, json.loads(diagnostic_path.read_text()))


def plot_angle_distribution(run, diagnostics):
  if not diagnostics:
    return
  matrices = []
  for name, frames in diagnostics.items():
    counts = np.asarray([entry["angle_histogram_30_degree_bins"] for entry in frames.values()])
    matrices.append((name, list(frames), 100 * counts / counts.sum(axis=1, keepdims=True)))
  low = min(matrix.min() for _, _, matrix in matrices)
  high = max(matrix.max() for _, _, matrix in matrices)
  fig, axes = plt.subplots(1, len(matrices), figsize=(4.1 * len(matrices), 4.4), squeeze=False,
                           constrained_layout=True)
  for axis, (name, steps, matrix) in zip(axes.flat, matrices):
    image = axis.imshow(matrix, aspect="auto", cmap="viridis", vmin=low, vmax=high)
    axis.set_title(CONDITIONS[name])
    axis.set_yticks(range(len(steps)))
    axis.set_yticklabels(steps)
    axis.set_xticks([0, 3, 6, 9])
    axis.set_xticklabels(["0–30°", "90–120°", "180–210°", "270–300°"], rotation=30)
  axes[0, 0].set_ylabel("Automatenschritt")
  fig.colorbar(image, ax=axes, label="Anteil der Zellwinkel (%)", fraction=0.031, pad=0.05)
  fig.savefig(run / "angle_distributions.png", dpi=170)
  plt.close(fig)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", type=Path)
  plot(parser.parse_args().run)
