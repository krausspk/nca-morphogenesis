"""Test all four selected candidates to 128 and measure compact early/late dynamics."""

from pathlib import Path
import json

import torch

from train import ARMS,write_json
from evaluate import evaluate
from dynamics import analyze


if __name__=="__main__":
  torch.set_num_threads(2)
  if not Path("phase1_complete.json").exists():
    raise RuntimeError("Review and finish all four 400-update arms first")
  results = {}
  for arm in ARMS:
    run = Path("runs")/arm
    results[arm] = evaluate(run,128,64)
    torch.cuda.empty_cache()
  for arm in ARMS:
    run = Path("runs")/arm
    analyze(run,0,48)
    torch.cuda.empty_cache()
    analyze(run,256,512)
    torch.cuda.empty_cache()
  write_json(Path("phase2_complete.json"),dict(
    tests={arm:dict(continuous=r["continuous_formed48"],formed48=r["formed48"],samples=r["samples"])
           for arm,r in results.items()},
    next_step="Review stability, background movement and training trends before any optional extension or large tests."))
