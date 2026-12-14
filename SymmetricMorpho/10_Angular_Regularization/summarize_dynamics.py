"""Add resolved-spectrum and channel/PC-coupling summaries to archived runs."""

import json
from pathlib import Path

import numpy as np

from train import write_report


REGIONS = ("Figur","Rand","Umgebung","Fern")


def summarize(root=Path("runs")):
  for path in sorted(root.rglob("dynamics.npz")):
    run = path.parent
    test = run/"test.json"
    if not test.exists():
      continue
    report = json.loads(test.read_text())
    with np.load(path) as f:
      regions = f["regions"]
      spectral = f["spectral"].astype(np.float32)
      coupling = f["coupling"].astype(np.float32)
      for i,name in enumerate(REGIONS):
        pick = regions==i
        selected = spectral[:,pick]
        valid = selected[...,8]>0
        freq = selected[...,1]
        frequencies = freq[valid]
        item = report["regions"][name]
        item["h_resolved_signal_fraction"] = float(valid.mean())
        item["h_resolved_period_quantiles"] = np.quantile(1/frequencies,[.1,.5,.9]).tolist() if len(frequencies) else []
        item["h_pooled_peak_cycles_in_window"] = (4096-1024)/item["h_peak_period"] if item["h_peak_period"] else None
        corr = coupling[:,pick]
        active = corr[...,1]>0
        counts = active.sum((0,1))
        values = (np.abs(corr[...,0])*active).sum((0,1))
        means = np.divide(values,counts,where=counts>0,out=np.zeros_like(values))
        item["h_angle_mean_absolute_correlations"] = means.tolist()
        item["h_angle_valid_counts"] = counts.tolist()
    write_report(test,report)
  print("Resolved spectral support and all-channel/PC angle correlations summarized.",flush=True)


if __name__=="__main__":
  summarize()
