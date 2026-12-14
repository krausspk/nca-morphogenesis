"""Verify unchanged architecture, saved training states and prescribed-pose tests."""

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from evaluate import summarize
from model import TAU, SteerableNCA
from protocol import prescribed, canonical_indices
from targets import offsets


def read(path):
  return json.loads(path.read_text(encoding="utf-8"))


def verify():
  root = Path(__file__).resolve().parent
  assert read(root/"completion.json")["F_complete"]
  for name in ("model.py","targets.py"):
    assert (root/name).read_bytes()==(root.parent/"8_F_Test"/name).read_bytes(),name
  audit = read(root/"audit.json")
  assert all(audit[k] for k in ("zero_initialization_bitwise","single_prescribed_pose_loss_bitwise",
                               "graph_eager_bitwise","resume_bitwise","separate_pose_rng_verified"))
  assert audit["smoke"]["proceed"]
  decisions = read(root/"testing_decisions.json")
  checkpoint_count,test_count = 0,0
  initial_hashes = []
  for run in sorted((root/"runs").glob("F_r*")):
    config = read(run/"config.json")
    saved = torch.load(run/"resume.pt",map_location="cpu",weights_only=False)
    assert saved["update"]==4000
    assert sum(saved["pose_counts"])==8*saved["update"]
    assert min(saved["pose_counts"])>.2*sum(saved["pose_counts"])
    history = json.loads(json.dumps(saved["history"]))
    assert history==read(run/"history.json")
    assert all(int(s["step"])==4000 for s in saved["optimizer"]["state"].values())
    initial_hashes.append(saved["initial_sha256"])
    for row in history:
      assert sum(q["samples"] for q in row["per_pose"].values())==row["samples"]==64
      assert all(q["samples"]==16 for q in row["per_pose"].values())
      assert row["continuous32_48"]==sum(q["continuous32_48"] for q in row["per_pose"].values())
      assert sum(row["pose_counts"])==8*row["update"]
    assert read(run/"best.json")==max(history,key=lambda q:(q["continuous32_48"],q["mean_iou32_48"]))
    checkpoint = torch.load(run/"best.pt",map_location="cpu",weights_only=True)
    model = SteerableNCA()
    model.load_state_dict(checkpoint)
    assert sum(p.numel() for p in model.parameters())==5282
    for filename,digest in read(run/"hashes.json").items():
      assert hashlib.sha256((run/filename).read_bytes()).hexdigest()==digest,(run,filename)
      checkpoint_count += 1
    at1500 = torch.load(run/"state_1500.pt",map_location="cpu",weights_only=False)
    assert at1500["update"]==1500 and sum(at1500["pose_counts"])==12000
    for t in (128,512,4096):
      report_path = run/f"test_{t}.json"
      permitted = decisions[run.name][f"test_{t}"]
      assert report_path.exists()==permitted,(run,t)
      if not permitted:
        continue
      result = read(report_path)
      assert result["checkpoint_sha256"]==hashlib.sha256((run/"best.pt").read_bytes()).hexdigest()
      with np.load(run/f"test_{t}.npz") as raw:
        expected,events = summarize(raw["errors"],raw["soft_iou"],raw["pose"],raw["pose_errors"])
        assert raw["errors"].shape==(result["samples"],t+1)
        np.testing.assert_array_equal(np.bincount(raw["pose"],minlength=4),
                                      np.repeat(result["samples"]//4,4))
        for key,value in expected.items():
          if isinstance(value,float):
            assert np.isclose(result[key],value,atol=1e-8,rtol=0),(run,t,key)
          else:
            assert result[key]==value,(run,t,key)
        for key,value in events.items():
          np.testing.assert_array_equal(raw[key],value)
        theta = raw["initial_theta"]
        expected_theta = (torch.from_numpy(raw["pose"])[:,None,None]*TAU/4).expand(-1,24,24).numpy()
        np.testing.assert_array_equal(theta,expected_theta)
        mask = prescribed(torch.from_numpy(raw["pos"]),torch.from_numpy(raw["pose"]),offsets("cpu")).numpy().astype(bool)
        logits = model.logits(torch.from_numpy(raw["h"])).detach().numpy()
        mismatch = ((logits>=0)!=mask).sum((1,2))
        np.testing.assert_array_equal(mismatch,raw["errors"][:,-1])
        if t==512:
          old = read(run/"test_128.json")
          assert old["continuous_formed48"]>=.5*old["samples"]
          with np.load(run/"test_128.npz") as before:
            np.testing.assert_array_equal(raw["errors"][:,:129],before["errors"])
            np.testing.assert_array_equal(raw["soft_iou"][:,:129],before["soft_iou"])
        if t==4096:
          old = read(run/"test_512.json")
          assert old["continuous_formed48"]>=.75*old["samples"]
          assert result["samples"]==128
      test_count += 1
    for path in run.glob("dynamics_*.npz"):
      d = read(path.with_suffix(".json"))
      with np.load(path) as raw:
        assert raw["channel_rms"].shape==(4,576,16)
        assert raw["channel_step"].shape==(4,576,16)
        assert np.isfinite(raw["h_rms"]).all()
        assert raw["coupling"].shape[0:2]==(4,576)
        assert set(raw["pose"])=={0,1,2,3}
        idx = canonical_indices(raw["pos"],raw["pose"])
        for n in range(4):
          p = torch.tensor([int(raw["pos"][n])])
          k = torch.tensor([int(raw["pose"][n])])
          goal = prescribed(p,k,offsets("cpu")).numpy().flatten()[idx[n]]
          np.testing.assert_array_equal(goal,raw["regions"]==0)
      assert d["checkpoint_sha256"]==hashlib.sha256((run/"best.pt").read_bytes()).hexdigest()
  assert len(initial_hashes)==2 and len(set(initial_hashes))==2
  for path in (root/"runs").rglob("*.npz"):
    with zipfile.ZipFile(path) as raw:
      assert raw.testzip() is None,path
  print(f"Verified 2 independent training runs, {checkpoint_count} checkpoint hashes and {test_count} prescribed-pose tests.",flush=True)


if __name__=="__main__":
  verify()
