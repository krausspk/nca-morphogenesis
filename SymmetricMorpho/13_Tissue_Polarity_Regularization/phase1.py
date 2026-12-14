"""Run exactly the reviewed 400-update four-arm comparison, then stop."""

import json
from pathlib import Path

import torch

from train import ARMS,run,write_json


if __name__=="__main__":
  torch.set_num_threads(2)
  audit = json.loads(Path("audit.json").read_text())
  if not audit["smoke"]["proceed"]:
    raise RuntimeError("GPU performance gate not passed")
  for arm in ARMS:
    run(arm,400)
    torch.cuda.empty_cache()
  write_json(Path("phase1_complete.json"),dict(arms=ARMS,updates_per_arm=400,total_updates=1600,
    next_step="Test all four independently selected checkpoints on 64 new starts through t=128."))
