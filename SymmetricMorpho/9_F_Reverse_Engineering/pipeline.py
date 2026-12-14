"""Run the full-position F sweep after the pilot, then the targeted assays."""

import json
from pathlib import Path
import subprocess
import sys


def call(*args):
  subprocess.run([sys.executable,"-Bu",*args],check=True)


def main():
  pilot = json.loads(Path("runs/pilot/horizon_comparison.json").read_text())
  extra = any(r["loss_short"]!=r["loss_long"] or r["recovery_short"]!=r["recovery_long"]
              or r["end_exact_short"]!=r["end_exact_long"] for r in pilot.values())
  horizon = 1024 if extra else 512
  print("Pilot-selected horizon:",horizon,flush=True)
  call("sweep.py","runs/sweep","--capture","--fused","--samples","32","--follow",str(horizon))
  call("sweep_analysis.py","runs/sweep")
  call("intervene.py","runs/sweep","runs/interventions","--capture")
  call("analyze.py","runs/observation","--task6","runs/sweep")


if __name__=="__main__":
  main()
