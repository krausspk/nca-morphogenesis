"""Verify delivered empirical results, checkpoint provenance and paired cohorts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import summarize
from model import SteerableNCA


ROOT = Path(__file__).resolve().parent
ARMS = ("K","M","A","MA")
SHA = "ac67e37f662868b4f3e924b3d1d9b5b651b1fbd5896f07a788b6f05f456b6510"


def read(p):
  return json.loads(p.read_text(encoding="utf-8-sig"))


def digest(p):
  return hashlib.sha256(p.read_bytes()).hexdigest()


def weights_digest(weights):
  return hashlib.sha256(b"".join(v.numpy().tobytes() for v in weights.values())).hexdigest()


def main():
  torch.set_num_threads(2)
  checks = {}
  baseline = ROOT.parent/"12_Prepolarized_Tissue"
  assert digest(ROOT/"source.pt")==SHA
  if baseline.exists():
    assert digest(baseline/"runs"/"F_r2"/"best.pt")==SHA
    for name in ("model.py","targets.py","protocol.py","core.py","measure.py","validation.py"):
      assert (ROOT/name).read_bytes()==(baseline/name).read_bytes(),name
    assert (ROOT/"baseline_train.py").read_bytes()==(baseline/"train.py").read_bytes()
    checks['source_and_unchanged_files'] = True
  source = torch.load(ROOT/"source.pt",map_location="cpu",weights_only=True)
  model = SteerableNCA()
  model.load_state_dict(source)
  assert sum(p.numel() for p in model.parameters())==5282
  source_weights = weights_digest(source)
  initial = [read(ROOT/"runs"/a/"initial.json") for a in ARMS]
  assert all(r==initial[0] for r in initial)
  assert initial[0]["weights_sha256"]==source_weights and initial[0]["optimizer_step"]==0
  checks['byteidentical_initial_weights_and_new_adam'] = True
  states = {stage:[] for stage in (400,800)}
  for arm in ARMS:
    run = ROOT/"runs"/arm
    cfg = read(run/"config.json")
    assert (cfg["lr"],cfg["batch"],cfg["data_seed"],cfg["pose_seed"],cfg["validation_samples"])==(.0001,8,135720,2135720,32)
    assert cfg["lambda_m"]==(.01 if arm in ("M","MA") else 0)
    assert cfg["lambda_a"]==(.01 if arm in ("A","MA") else 0)
    for stage in (400,800):
      state = torch.load(run/f"state_{stage}.pt",map_location="cpu",weights_only=False)
      assert state["update"]==stage and sum(state["pose_counts"])==stage*8
      assert all(int(item["step"])==stage for item in state["optimizer"]["state"].values())
      last = torch.load(run/f"last_{stage}.pt",map_location="cpu",weights_only=True)
      assert weights_digest(last)==weights_digest(state["model"])
      states[stage].append(state)
    h = read(run/"history.json")
    assert [r["update"] for r in h]==list(range(0,801,100))
    assert h[0]["source_candidate"] and all(not r["source_candidate"] for r in h[1:])
    for path,limit in ((run/"budget_400",400),(run,800)):
      best = read(path/"best.json")
      expected = max((r for r in h if r["update"]<=limit),key=lambda r:(r["continuous32_48"],r["mean_iou32_48"]))
      assert best==expected and best["update"]>0
    for name,sha in read(run/"hashes.json").items():
      assert digest(run/name)==sha,(arm,name)
    archive = read(run/"budget_400"/"archived.json")["files"]
    for name,sha in archive.items():
      assert digest(run/"budget_400"/name)==sha,(arm,name)
  for stage,rows in states.items():
    for state in rows[1:]:
      for key in ("data_rng","angle_rng"):
        assert torch.equal(state[key],rows[0][key]),(stage,key)
      assert state["pose_counts"]==rows[0]["pose_counts"]
  checks['fair_400_and_800_actual_updates_optimizer_rng_hashes'] = True
  checked_tests = 0
  for arm in ARMS:
    for budget,path in ((400,ROOT/"runs"/arm/"budget_400"),(800,ROOT/"runs"/arm)):
      for p in path.glob("*_*.json"):
        if not p.name.startswith(("test_","selection_")):
          continue
        r = read(p)
        assert r["checkpoint_sha256"]==digest(path/"best.pt")
        with np.load(p.with_suffix(".npz")) as raw:
          arrays = dict(raw)
        assert all(np.isfinite(v).all() for v in arrays.values())
        assert arrays["errors"].shape==(r["samples"],r["steps"]+1)
        assert np.array_equal(np.bincount(arrays["pose"],minlength=4),np.full(4,r["samples"]//4))
        specific = arrays["pose_errors"][np.arange(r["samples"]),:,arrays["pose"]]
        assert np.array_equal(specific,arrays["errors"])
        rebuilt,events = summarize(arrays["errors"],arrays["soft_iou"],arrays["pose"],arrays["pose_errors"])
        for key,value in rebuilt.items():
          assert r[key]==value,(p,key)
        for key,value in events.items():
          assert np.array_equal(arrays[key],value),(p,key)
        if r["continuation_from"]:
          with np.load(path/f"test_{r['continuation_from']}.npz") as prior:
            for key in ("initial_h","initial_theta","pos","pose"):
              assert np.array_equal(arrays[key],prior[key])
            for key in ("errors","soft_iou","pose_errors"):
              assert np.array_equal(arrays[key][:,:prior[key].shape[1]],prior[key])
        if arm!="K" and p.name.startswith("test_"):
          control = ROOT/"runs"/"K"
          if budget==400:
            control /= "budget_400"
          with np.load(control/p.with_suffix(".npz").name) as other:
            for key in ("initial_h","initial_theta","pos","pose"):
              assert np.array_equal(arrays[key],other[key]),(p,key)
        checked_tests += 1
      for p in path.glob("dynamics_*.json"):
        r = read(p)
        assert r["checkpoint_sha256"]==digest(path/"best.pt")
        with np.load(p.with_suffix(".npz")) as raw:
          assert np.array_equal(np.bincount(raw["regions"]),[20,39,244,273])
          assert int((raw["errors"][:,r["start"]:r["end"]+1]==0).all(1).sum())==r["morphology_exact_through_window"]
          assert raw["channel_rms"].shape==(4,576,16)
          for key in ("angle_rms","anchor_cost","h_rms","h_step","channel_rms"):
            assert np.isfinite(raw[key]).all()
          if budget==800:
            assert np.isfinite(raw["neighbor_cos"]).all()
  checks['recomputed_strict_metrics_paired_inputs_and_continuation'] = checked_tests
  audit = read(ROOT/"audit.json")
  for key in ("periodicity","modulo","normalized_means","anchor_gradient_zero_inside_F",
              "penalty_gradients_nonzero","K_reference_bitwise","resume_bitwise"):
    assert audit[key]
  assert audit['smoke']['proceed']
  selected = read(ROOT/"long_selection.json")["arms"]
  assert selected==["K","M","MA"] and len([a for a in selected if a!="K"])<=2
  for arm in selected:
    assert read(ROOT/"runs"/arm/"test_512.json")["continuous_formed48"]>=48
  assert not (ROOT/"runs"/"A"/"test_4096.json").exists()
  assert read(ROOT/"runs"/"M"/"test_4096.json")["continuous_formed48"]==128
  checks['audit_staged_long_gate_and_full_budget'] = True
  result = dict(passed=True,checks=checks,source_sha256=SHA,tests=checked_tests,
    library_versions=dict(torch=str(torch.__version__),numpy=np.__version__))
  (ROOT/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
  print(json.dumps(result,indent=2))


if __name__=="__main__":
  main()
