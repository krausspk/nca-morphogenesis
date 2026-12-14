"""Execute one explicitly reviewed F training stage, then stop."""

import argparse
import json
from pathlib import Path

import torch

from train import run, write_json


if __name__=="__main__":
  torch.set_num_threads(2)
  p = argparse.ArgumentParser()
  p.add_argument("--end",choices=(4000,6000),type=int,default=4000)
  a = p.parse_args()
  decision = Path("phase1_decision.json" if a.end==4000 else "phase2_decision.json")
  verdict = json.loads(decision.read_text())
  if not verdict["continue"]:
    raise RuntimeError(f"No continuation authorized by {decision}")
  for replica in range(verdict.get("replicas",2)):
    for variant in ("A","B","C"):
      run(variant,replica,a.end,"comparison")
      torch.cuda.empty_cache()
  write_json(Path(f"training_{a.end}_complete.json"),dict(end=a.end,
             replicas=verdict.get("replicas",2),decision=decision.name,
             next_step="Inspect validation progress and compute before selecting another stage."))
