"""Run only the three 1500-update F pilots after the performance gate."""

import json
from pathlib import Path

import torch

from train import run, write_json


if __name__=="__main__":
  torch.set_num_threads(2)
  phase0 = json.loads(Path("phase0.json").read_text())
  if not phase0["smoke"]["proceed"]:
    raise RuntimeError("Phase 0 speed gate failed. Inspect measured performance before continuing.")
  for variant in ("A","B","C"):
    run(variant,0,1500,"pilot")
    torch.cuda.empty_cache()
  write_json(Path("phase1_complete.json"),dict(training_updates=4500,variants=["A","B","C"],replicas=1,
    next_step="Review pilot progress and measured cost before deciding on phase 2."))
