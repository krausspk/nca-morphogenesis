"""Figures for paired shape survival, angle fields, and recurrence diagnostics."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from experiment import ANCHOR, CONDITIONS


LABEL = {"A": "A · Kontrolle", "B": "B · eingefroren", "C1": "C1 · Nullreset",
         "C2": "C2 · Null fixiert", "D": "D · permutiert", "D1": "D · Permutation 1"}
COLORS = {"A": "#243d75", "B": "#ad4d29", "C1": "#1f8374", "C2": "#885685", "D": "#827312"}
STYLES = {"A": "-", "B": "-", "C1": "-.", "C2": ":", "D": "--"}


def save(figure, path):
  figure.savefig(path, dpi=170)
  plt.close(figure)


def tidy(axis):
  axis.grid(axis="y", alpha=0.18)
  axis.spines["top"].set_visible(False)
  axis.spines["right"].set_visible(False)


def survival_plot(run, data, eligible):
  fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.8), sharey="row")
  for group in ("A", "B", "C1", "C2", "D"):
    members = [key for key in data if key == group or (group == "D" and key.startswith("D"))]
    if not members:
      continue
    exact = np.concatenate([data[key]["errors"][eligible[data[key]["ids"]], ANCHOR:] == 0
                            for key in members])
    survival = np.logical_and.accumulate(exact, axis=1).mean(0)
    time = np.arange(ANCHOR, ANCHOR + exact.shape[1])
    for ax in axes[0]:
      ax.step(time, survival, where="post", color=COLORS[group], linestyle=STYLES[group],
              label=LABEL[group], linewidth=1.7)
    for ax in axes[1]:
      ax.plot(time, exact.mean(0), color=COLORS[group], linestyle=STYLES[group], linewidth=1.4)
  horizon = int(time[-1])
  for column, end in enumerate((horizon, min(ANCHOR + 128, horizon))):
    for ax in axes[:, column]:
      ax.set_xlim(ANCHOR, end)
      ax.set_ylim(-0.035, 1.035)
      tidy(ax)
    axes[1, column].set_xlabel("Automatenschritt")
  axes[0, 0].set_title("Voller Testhorizont")
  axes[0, 1].set_title("Erste 128 Schritte nach Eingriff")
  axes[0, 0].set_ylabel("Seit Schritt 64 exakt")
  axes[1, 0].set_ylabel("Am jeweiligen Schritt exakt")
  axes[0, 0].legend(frameon=False, fontsize=8, loc="center right")
  fig.tight_layout()
  save(fig, run / "survival.png")


def example_plot(run, data, pos):
  keys = [key for key in ("A", "B", "C1", "C2", "D1") if key in data]
  cols = len(data["A"]["frame_times"])
  fig, axes = plt.subplots(len(keys), cols, figsize=(13.1, 1.55*len(keys)+0.7),
                           squeeze=False, constrained_layout=True)
  coord = np.arange(1, 24, 2)
  x, y = np.meshgrid(coord, coord)
  norm = Normalize(0, 2*np.pi)
  cmap = plt.get_cmap("twilight")
  row, col = divmod(int(pos), 24)
  displacement = (12-row, 12-col)
  for index, key in enumerate(keys):
    source = data[key]
    for j, t in enumerate(source["frame_times"]):
      ax = axes[index, j]
      visible = np.roll(source["frames"][j], displacement, (0, 1))
      theta = np.roll(source["angles"][j], displacement, (0, 1))[np.ix_(coord, coord)]
      ax.imshow(visible, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
      ax.quiver(x, y, np.cos(theta), -np.sin(theta), color=cmap(norm(theta)).reshape(-1, 4),
                angles="xy", scale_units="xy", scale=0.72, pivot="mid", width=0.009)
      ax.set_xticks([])
      ax.set_yticks([])
      if index == 0:
        ax.set_title(("64⁻", "64⁺")[j] if j < 2 else str(t), fontsize=10)
    axes[index, 0].set_ylabel(LABEL[key].replace(" · ", "\n"), rotation=0,
                              ha="right", va="center", fontsize=9)
  bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                      ticks=np.arange(5)*np.pi/2, fraction=0.024, pad=0.02)
  bar.ax.set_yticklabels(("0°", "90°", "180°", "270°", "360°"))
  fig.suptitle("Gepaarter Teststart · sichtbares Muster und Zellwinkel", fontsize=13)
  save(fig, run / "paired_orientation_fields.png")


def dynamics_plot(run, data, recurrences, eligible):
  fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.4))
  metrics = (("angle_abs", "Absoluter Winkelschritt (rad)"),
             ("h_rms", "16D-Schrittänderung (RMS)"),
             ("coherence", "Orientierungskohärenz"))
  for group in ("A", "B", "C1", "C2", "D"):
    members = [key for key in data if key == group or (group == "D" and key.startswith("D"))]
    if not members:
      continue
    for ax, (key, label) in zip(axes[0], metrics):
      values = np.concatenate([data[member][key][eligible[data[member]["ids"]]]
                               for member in members]).mean(0)
      ax.plot(np.arange(ANCHOR+1, len(values)), values[ANCHOR+1:], color=COLORS[group],
              linestyle=STYLES[group], label=LABEL[group])
      ax.set(xlabel="Automatenschritt", ylabel=label)
  axes[0, 0].legend(frameon=False, fontsize=7)
  tv = recurrences["trace_times"]
  tail = tv >= max(ANCHOR, tv[-1]-256)
  for k, (row, col) in enumerate(recurrences["probe_offsets"]):
    axes[1, 0].plot(tv[tail], np.cos(recurrences["traces"][tail, 0, k]),
                    label=f"({row}, {col})", linewidth=1)
  axes[1, 0].set(xlabel="Automatenschritt", ylabel="Kosinus des Zellwinkels",
                 title="Kontrolle · erster Start")
  axes[1, 0].legend(frameon=False, fontsize=7, ncol=2)
  distances = recurrences["distances_and_angle_cosine"]
  if len(distances):
    lag = recurrences["lags"]
    means = distances.mean(axis=(0, 2))
    axes[1, 1].plot(lag, means[:, 0], color=COLORS["A"])
    axes[1, 2].plot(lag, means[:, 1], color=COLORS["A"], label="Winkelfeld")
  corr = recurrences["circular_autocorrelation"]
  if len(corr):
    axes[1, 2].plot(corr.mean((1, 2)), color="#a45f27", alpha=0.8, label="Einzelzellproben")
    axes[1, 2].legend(frameon=False, fontsize=7)
  axes[1, 1].set(xlabel="Zeitverzögerung (Schritte)", ylabel="16D-Zustandsabstand (RMS)",
                 title="Kontrolle · Zustandsabstand")
  axes[1, 2].set(xlabel="Zeitverzögerung (Schritte)", ylabel="Mittlerer Kosinus der Winkeldifferenz",
                 title="Kontrolle · zirkuläre Autokorrelation")
  for ax in axes.flat:
    tidy(ax)
  fig.tight_layout()
  save(fig, run / "internal_dynamics.png")


def main(run):
  data = {}
  for cond in CONDITIONS:
    path = run / f"{cond}.npz"
    if path.is_file():
      with np.load(path) as source:
        data[cond] = dict(source)
  with np.load(run / "anchor_64.npz") as anchor:
    eligible = anchor["eligible"]
    if eligible.any():
      survival_plot(run, data, eligible)
    example_plot(run, data, anchor["pos"][data["A"]["example_source"]])
  with np.load(run / "control_recurrences.npz") as recurrence:
    dynamics_plot(run, data, recurrence, eligible if eligible.any() else np.ones_like(eligible))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", type=Path)
  main(parser.parse_args().run)
