"""Audit the saved paired runs and summarize gradient and radial-error scales."""

import argparse
import json
from pathlib import Path

import numpy as np

from core import geometry, move


def inspect(run):
  config = json.loads((run/"config.json").read_text())
  results = json.loads((run/"results.json").read_text())
  n = config["samples"]
  length = config["follow"]+1
  with np.load(run/"control.npz") as control, np.load(run/"anchors.npz") as anchors:
    assert control["errors"].shape == (n,config["steps"]+1)
    np.testing.assert_array_equal(control["pos"], anchors["pos"])
    np.testing.assert_array_equal(control["eligible"], anchors["eligible"])
    eligible = np.flatnonzero(anchors["eligible"])
    h, position = anchors["h"], anchors["pos"]
    assert np.isfinite(h).all() and np.isfinite(anchors["theta"]).all()
  grad_x = (np.roll(h,-1,2)-np.roll(h,1,2))/2
  grad_y = (np.roll(h,-1,1)-np.roll(h,1,1))/2
  gradient = np.sqrt((grad_x**2+grad_y**2).mean(3)).reshape(n,-1)
  distance,_,_,_,_ = geometry()
  diagnostics = {}
  with np.load(run/"relative_patches.npz") as patches:
    for tag,summary in results["conditions"].items():
      group, placement, _ = tag.split("_")
      relative = patches[group][:,int(placement)-1]
      with np.load(run/f"{tag}.npz") as entry:
        idx = entry["indices"]
        np.testing.assert_array_equal(entry["ids"],eligible)
        np.testing.assert_array_equal(idx,move(relative[eligible],position[eligible]))
        assert idx.shape==(len(eligible),4) and entry["errors"].shape==(len(eligible),length)
        assert all(np.isfinite(entry[key]).all() for key in entry.files)
        assert np.count_nonzero((entry["errors"]==0).all(1)) == summary["uninterrupted_exact"]
        assert np.count_nonzero(entry["errors"][:,-1]==0) == summary["exact_end"]
        values = entry["values"]
        failure = entry["first_error"]
        observed = failure[failure>=0]
        covered = entry["radial_count"]>0
        exterior = covered & (np.arange(len(covered))>0)
        radial = entry["radial"]
        diagnostics[tag] = {
          "anchor_gradient_rms_mean": float(gradient[eligible[:,None],idx].mean()),
          "distances_to_j_min_max": [int(distance[relative].min()),int(distance[relative].max())],
          "failure_delay_range": [int(observed.min()),int(observed.max())] if len(observed) else None,
          "outside_max_population_mean_phase_error": float(radial[:,exterior].max()),
          "late_shell_mean_phase_error": radial[-64:,covered].mean(0).tolist(),
          "late_global_offset_max_abs": float(np.abs(values[:,-64:,3]).max()),
        }
  (run/"diagnostics.json").write_text(json.dumps(diagnostics,indent=2)+"\n",encoding="utf-8")
  print(f"Verified {len(diagnostics)} matched conditions for {len(eligible)} eligible starts.")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run",type=Path)
  inspect(parser.parse_args().run)
