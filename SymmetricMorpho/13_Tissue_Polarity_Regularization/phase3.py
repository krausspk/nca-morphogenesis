"""Archive the complete 400-update comparison and continue all four arms once."""

import hashlib
import json
from pathlib import Path
import shutil

import torch

from train import ARMS,run,write_json


def archive400():
  for arm in ARMS:
    path = Path("runs")/arm
    dest = path/"budget_400"
    if dest.exists():
      assert (dest/"archived.json").exists()
      continue
    dest.mkdir()
    copied = {}
    for p in path.iterdir():
      include = p.is_file() and (p.suffix in (".json",".npz") or p.name=="best.pt")
      if not include or p.name=="hashes.json":
        continue
      shutil.copy2(p,dest/p.name)
      digest = hashlib.sha256(p.read_bytes()).hexdigest()
      assert hashlib.sha256((dest/p.name).read_bytes()).hexdigest()==digest
      copied[p.name] = digest
    write_json(dest/"archived.json",dict(files=copied,reason="Preserve phase 1/2 before the only optional extension."))
    for p in path.glob("test_*.json"):
      assert (dest/p.name).exists()
      p.unlink()
    for p in path.glob("test_*.npz"):
      assert (dest/p.name).exists()
      p.unlink()
  shutil.copy2("phase2_complete.json","phase2_budget400_complete.json")


if __name__=="__main__":
  torch.set_num_threads(2)
  decision = json.loads(Path("phase3_decision.json").read_text())
  if not decision["continue"]:
    raise RuntimeError("Optional stage not chosen")
  archive400()
  for arm in ARMS:
    run(arm,800)
    torch.cuda.empty_cache()
  write_json(Path("phase3_complete.json"),dict(arms=ARMS,total_updates=3200,updates_per_arm=800))
