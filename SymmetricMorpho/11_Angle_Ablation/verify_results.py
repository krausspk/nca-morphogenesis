"""Verify pairing, checkpoint hashes, resumability and the sparse test gates."""

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from assess import events
from model import SteerableNCA
from test_stage import gate128, gate512


def read(p):
  return json.loads(p.read_text(encoding="utf-8"))


def verify():
  root = Path(__file__).resolve().parent
  complete = read(root/"completion.json")
  assert complete["F_complete"]
  assert read(root/"phase0.json")["smoke"]["proceed"]
  original = root.parent/"8_F_Test"
  for a,b in (("reference_model.py","model.py"),("targets.py","targets.py")):
    assert (root/a).read_bytes()==(original/b).read_bytes()
  groups = {}
  unused = {}
  test_count = 0
  snapshots = 0
  max_steps = complete["final_updates"]
  runs = sorted((root/"runs").glob("F_*_r*"))
  for run in runs:
    cfg = read(run/"config.json")
    state = torch.load(run/"resume.pt",map_location="cpu",weights_only=False)
    model = SteerableNCA(cfg["variant"])
    model.load_state_dict(state["model"])
    assert state["update"]==max_steps
    history = json.loads(json.dumps(state["history"]))
    assert history==read(run/"history.json")
    assert len(state["optimizer"]["state"])==6
    for optimizer in state["optimizer"]["state"].values():
      assert int(optimizer["step"])==max_steps
    pair = cfg["replica"]
    initial,hrng = state["initial_sha256"],state["data_rng"]
    if pair in groups:
      assert groups[pair][0]==initial
      assert torch.equal(groups[pair][1],hrng)
    groups[pair] = initial,hrng
    if cfg["variant"]!="A":
      indices = state["optimizer"]["param_groups"][0]["params"]
      for idx in indices[2:4]:
        item = state["optimizer"]["state"][idx]
        assert torch.count_nonzero(item["exp_avg"][-1])==0
        assert torch.count_nonzero(item["exp_avg_sq"][-1])==0
      row = torch.cat((model.update[-1].weight[-1],model.update[-1].bias[-1:]))
      if pair in unused:
        assert torch.equal(row,unused[pair])
      unused[pair] = row
    if pair==0:
      at1500 = torch.load(run/"state_1500.pt",map_location="cpu",weights_only=False)
      assert at1500["update"]==1500
    for name,sha in read(run/"hashes.json").items():
      assert hashlib.sha256((run/name).read_bytes()).hexdigest()==sha,(run,name)
      snapshots += 1
    best = read(run/"best_comparison.json")
    candidates = [row for row in history if row["stage"]=="comparison"]
    assert best==max(candidates,key=lambda row:(row["continuous32_48"],row["mean_iou32_48"]))
    for t in (128,512,4096):
      path = run/f"test_{t}.json"
      gate = read(root/f"testing_{t}.json")[run.name]
      if not gate["eligible"]:
        assert not path.exists()
        continue
      report = read(path)
      with np.load(run/f"test_{t}.npz") as raw:
        expected,ev = events(raw["errors"],raw["soft_iou"])
        assert raw["errors"].shape==(report["samples"],t+1)
        assert (raw["errors"]>=0).all() and np.isfinite(raw["soft_iou"]).all()
        assert raw["soft_iou"].min()>=0 and raw["soft_iou"].max()<=1.000001
        for k,v in expected.items():
          got = report[k]
          if isinstance(v,float):
            assert np.isclose(got,v,atol=1e-6,rtol=0),(run,t,k)
          else:
            assert got==v,(run,t,k)
        for k,v in ev.items():
          np.testing.assert_array_equal(raw[k],v)
        if t==512:
          assert gate128(read(run/"test_128.json"))
          with np.load(run/"test_128.npz") as previous:
            np.testing.assert_array_equal(previous["errors"],raw["errors"][:,:129])
            np.testing.assert_array_equal(previous["soft_iou"],raw["soft_iou"][:,:129])
        if t==4096:
          assert gate512(read(run/"test_512.json"))
          assert report["samples"]==128
        if cfg["variant"]!="A":
          assert report["max_fixed_angle_error"]==0
          examples = raw["example_theta"]
          assert np.array_equal(examples,np.broadcast_to(examples[:1],examples.shape))
          if cfg["variant"]=="B":
            assert np.count_nonzero(raw["theta"])==0
      assert report["checkpoint_sha256"]==hashlib.sha256((run/report["checkpoint"]).read_bytes()).hexdigest()
      test_count += 1
    for path in run.glob("dynamics_*.npz"):
      with np.load(path) as raw:
        assert raw["h_rms"].shape==(4,576)
        assert np.isfinite(raw["h_rms"]).all()
        if cfg["variant"]!="A":
          assert np.count_nonzero(raw["angle_rms"])==0
  assert len(groups)==complete["replicas"]
  assert len(set(g[0] for g in groups.values()))==len(groups)
  for path in (root/"runs").rglob("*.npz"):
    with zipfile.ZipFile(path) as raw:
      assert raw.testzip() is None,path
  print(f"Verified {len(runs)} training runs, {snapshots} checkpoint hashes and {test_count} gated tests.",flush=True)


if __name__=="__main__":
  verify()
