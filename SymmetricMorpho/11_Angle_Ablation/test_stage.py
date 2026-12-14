"""Run exactly one reviewed test horizon, with explicit eligibility gates."""

import argparse
import hashlib
from pathlib import Path

import torch

from assess import evaluate, checkpoint, TEST_SEED, LONG_SEED
from train import write_json


def gate128(report):
  return report["ever_formed"]>=1 or (report["end_mean_errors"]<=3 and report["end_mean_soft_iou"]>=.9)


def gate512(report):
  return report["continuous_formed48"]>=32


if __name__=="__main__":
  import json
  torch.set_num_threads(2)
  parser = argparse.ArgumentParser()
  parser.add_argument("--end",choices=(128,512,4096),type=int,required=True)
  a = parser.parse_args()
  output = {}
  if not Path("training_4000_complete.json").exists():
    raise RuntimeError("Complete the reviewed 4000-update comparison before final testing")
  for run in sorted(Path("runs").glob("F_*_r*")):
    digest = hashlib.sha256(checkpoint(run).read_bytes()).hexdigest()
    if a.end==128:
      eligible,why = True,"First test horizon for each selected checkpoint."
      seed,samples,previous = TEST_SEED,64,None
    else:
      source = 128 if a.end==512 else 512
      path = run/f"test_{source}.json"
      before = json.loads(path.read_text()) if path.exists() else None
      if before is None:
        eligible,why = False,f"No eligible completed t={source} test."
      elif before["checkpoint_sha256"]!=digest:
        raise ValueError("Checkpoint changed since previous horizon")
      elif a.end==512:
        eligible = gate128(before)
        why = "At least one exact formation by 128, or ≤3 final pixel errors with Soft-IoU ≥0.9."
      else:
        eligible = gate512(before)
        why = "At least 32/64 starts formed by 48 and continuously exact through 512."
      seed = TEST_SEED if a.end==512 else LONG_SEED
      samples = 64 if a.end==512 else 128
      previous = 128 if a.end==512 else None
    record = dict(eligible=eligible,criterion=why,checkpoint_sha256=digest)
    if eligible:
      record["test"] = evaluate(run,a.end,samples,seed,previous)
      torch.cuda.empty_cache()
    output[run.name] = record
  write_json(Path(f"testing_{a.end}.json"),output)
