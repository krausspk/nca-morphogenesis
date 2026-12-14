"""Verify completeness, pairing and checkpoint/data agreement after the run."""

import hashlib
import json
from pathlib import Path

import numpy as np

from longitudinal import TIMES, event_summary
from pilot import directory
from train import DOSES, TEST_SEED, TRAIN_SEEDS


def read(p):
  return json.loads(p.read_text(encoding="utf-8"))


def verify():
  root = Path("runs")
  assert (root/"experiment_complete").exists(), "Experiment still incomplete"
  data = read(root/"dose_selection.json")
  selected = data["selected"]
  assert len(set(selected))==2 and all(x>0 for x in selected)
  assert set(DOSES)<=set(map(float,data["pilot"]))
  expected = set()
  for glyph,scope,doses in (("F","global",map(float,data["pilot"])),("F","local",selected),
                            ("J","global",[0.,*selected]),("J","local",selected)):
    expected.update(directory(glyph,scope,d,r).as_posix() for d in doses for r in range(len(TRAIN_SEEDS)))
  manifest = read(root/"manifest.json")
  assert set(manifest["base"])==expected
  initial = {}
  inputs = {}
  checkpoint_paths = set(manifest["base"]) | set(manifest["analysis"])
  for p in sorted(checkpoint_paths):
    path = Path(p)
    assert (path/"training_complete").exists()
    cfg = read(path/"config.json")
    sha = read(path/"hashes.json")
    for key,digest in sha.items():
      assert hashlib.sha256((path/key).read_bytes()).hexdigest()==digest, p
    result = read(path/"test.json")
    assert result["samples"]==256 and result["test_seed"]==TEST_SEED
    assert result["steps"]==4096 and result["n_dynamics"]==16
    assert result["checkpoint_sha256"]==sha["best.pt"]
    with np.load(path/"test.npz") as raw:
      errors,iou,positions = (raw[k] for k in ("errors","soft_iou","pos"))
      assert errors.shape==iou.shape==(256,4097)
      assert np.isfinite(iou).all() and errors.min()>=0
      np.testing.assert_array_equal(inputs.setdefault(TEST_SEED,positions),positions)
      for t in TIMES:
        summary,events = event_summary(errors,iou,t)
        for name,value in summary.items():
          actual = result["metrics"][str(t)][name]
          if name=="mean_soft_iou":
            assert np.isclose(value,actual,rtol=0,atol=1e-7), (p,t,name)
          else:
            assert value==actual, (p,t,name)
      for k,event in zip(("first","first_error","first_recovery"),events):
        np.testing.assert_array_equal(raw[k],event)
    if p in expected:
      assert cfg["updates"]==6000
      steps = [json.loads(line)["update"] for line in (path/"validation.jsonl").read_text().splitlines()]
      assert steps==list(range(0,6001,200)), p
      key = cfg["glyph"],cfg["replica"]
      weight = (path/"initial.sha256").read_text().strip()
      assert initial.setdefault(key,weight)==weight, p
    with np.load(path/"dynamics.npz") as raw:
      assert raw["angle_rms"].shape==(16,576) and raw["cell_pr"].shape==(16,576)
      assert raw["activity"].shape==(16,576,11)
      assert np.isfinite(raw["angle_rms"]).all() and np.isfinite(raw["activity"]).all()
  assert len(set(initial.values()))==len(initial)==6
  causal = set(read(root/"causal_selection.json")["runs"])
  if (root/"causal_base_selection.json").exists():
    causal.update(read(root/"causal_base_selection.json")["runs"])
  for p in causal:
    path = Path(p)
    report = read(path/"causal.json")
    with np.load(path/"causal.npz") as raw:
      assert raw["metrics"].shape==(513,6,32,2)
      assert raw["response"].shape==(513,6,32,4,3)
      assert np.isfinite(raw["response"]).all()
      assert (raw["response"][:,0]==0).all()
      assert (raw["response"][0,...,[0,2]]==0).all()
    assert len(report["branches"])==6
    if (path/"freeze_long.json").exists():
      extra = read(path/"freeze_long.json")
      with np.load(path/"freeze_long.npz") as raw:
        assert raw["scores"].shape==(3585,2,32,2)
        assert raw["response"].shape==(10,32,3)
        np.testing.assert_array_equal(raw["probe_steps"],extra["probes"])
  print(f"Verified {len(expected)} baseline runs, {len(checkpoint_paths)} checkpoints and {len(causal)} causal assays.")


if __name__=="__main__":
  verify()
