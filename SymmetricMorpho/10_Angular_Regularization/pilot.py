"""Run the full preregistered F global training grid."""

from pathlib import Path
import traceback

import torch

from train import DOSES, TRAIN_SEEDS, audit, run


def directory(glyph,scope,dose,replica):
  return Path("runs")/f"{glyph}_{scope}_{dose:g}_r{replica+1}"


def train_group(glyph,scope,dose):
  for replica in range(len(TRAIN_SEEDS)):
    path = directory(glyph,scope,dose,replica)
    if (path/"training_complete").exists():
      continue
    if path.exists():
      raise RuntimeError(f"Existing incomplete run requires inspection: {path}")
    try:
      run(path,glyph,dose,scope,replica)
    except FloatingPointError:
      (path/"training_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
      raise
    torch.cuda.empty_cache()


if __name__=="__main__":
  torch.set_num_threads(2)
  audit()
  for dose in DOSES:
    train_group("F","global",dose)
  (Path("runs")/"pilot_training_complete").touch()
