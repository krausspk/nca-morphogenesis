"""Stepwise held-out evaluation with resumable 128→512 trajectories."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from core import Rollout
from model import SteerableNCA, angular_difference
from targets import offsets, targets
from train import ANGLE_OFFSET, draw, write_json


TEST_SEED = 115740
LONG_SEED = 115741


def checkpoint(run):
  stage = "comparison" if (run/"best_comparison.pt").exists() else "pilot"
  return run/f"best_{stage}.pt"


def events(errors,iou):
  exact = errors==0
  n,frames = exact.shape
  exists = exact.any(1)
  first = np.where(exists,exact.argmax(1),-1)
  after = np.arange(frames)[None]>first[:,None]
  fail = (~exact)&after&exists[:,None]
  first_fail = np.where(fail.any(1),fail.argmax(1),-1)
  recovered = exact & (np.arange(frames)[None]>first_fail[:,None]) & (first_fail[:,None]>=0)
  recovery = np.where(recovered.any(1),recovered.argmax(1),-1)
  formed48 = exact[:,:min(49,frames)].any(1)
  first48 = np.where(formed48,exact[:,:min(49,frames)].argmax(1),-1)
  continuous = exists & ~fail.any(1)
  formed_at48 = formed48.sum()
  quality_window = iou[:,min(48,frames-1):]
  errors48 = errors[:,min(48,frames-1)]
  report = dict(samples=n,steps=frames-1,formed48=int(formed_at48),
    first48_median=float(np.median(first48[formed48])) if formed48.any() else None,
    ever_formed=int(exists.sum()),continuous=int(continuous.sum()),
    continuous_formed48=int((continuous&formed48).sum()),
    denominator_formed48=int(formed_at48),
    end_exact=int(exact[:,-1].sum()),exact48=int(exact[:,min(48,frames-1)].sum()),
    end_mean_errors=float(errors[:,-1].mean()),end_max_errors=int(errors[:,-1].max()),
    mean_errors48=float(errors48.mean()),
    mean_soft_iou=float(iou.mean()),mean_min_soft_iou=float(iou.min(1).mean()),
    mean_soft_iou_after48=float(quality_window.mean()),
    mean_min_soft_iou_after48=float(quality_window.min(1).mean()),
    min_end_soft_iou=float(iou[:,-1].min()),
    end_mean_soft_iou=float(iou[:,-1].mean()),formed_then_failed=int(fail.any(1).sum()),
    recovered=int((recovery>=0).sum()),
    first_failure_median=float(np.median(first_fail[first_fail>=0])) if fail.any() else None)
  return report,dict(first_exact=first,first_exact_by48=first48,first_failure=first_fail,
                     first_recovery=recovery,continuous=continuous)


def refresh_metrics():
  for run in sorted(Path("runs").glob("F_*_r*")):
    for path in run.glob("test_*.npz"):
      report_file = path.with_suffix(".json")
      if not report_file.exists():
        continue
      report = json.loads(report_file.read_text())
      with np.load(path) as raw:
        summary,_ = events(raw["errors"],raw["soft_iou"])
      report.update(summary)
      write_json(report_file,report)


class Observer(Rollout):
  def __init__(self,model,batch,device,capture):
    self.theta0 = torch.zeros(batch,24,24,device=device)
    self.max_static_error = torch.zeros((),device=device)
    super().__init__(model,batch,device,capture)

  def tick(self):
    super().tick()
    if self.model.variant!="A":
      self.max_static_error.copy_(torch.maximum(self.max_static_error,(self.theta-self.theta0).abs().max()))


@torch.inference_mode()
def evaluate(run,end=128,samples=64,seed=TEST_SEED,continue_from=None):
  cfg = json.loads((run/"config.json").read_text())
  weights = checkpoint(run)
  digest = hashlib.sha256(weights.read_bytes()).hexdigest()
  out = run/f"test_{end}"
  if out.with_suffix(".json").exists():
    old = json.loads(out.with_suffix(".json").read_text())
    if old["checkpoint_sha256"]!=digest or old["samples"]!=samples or old["seed"]!=seed:
      raise ValueError("Existing test belongs to a different checkpoint or cohort")
    return old
  model = SteerableNCA(cfg["variant"]).cuda().eval().requires_grad_(False)
  model.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True))
  coords = offsets("cuda")
  rng = torch.Generator(device="cuda").manual_seed(seed)
  angle_rng = torch.Generator(device="cuda").manual_seed(seed+ANGLE_OFFSET)
  archive = dict(np.load(run/f"test_{continue_from}.npz")) if continue_from else None
  if archive is not None:
    prior = json.loads((run/f"test_{continue_from}.json").read_text())
    if prior["checkpoint_sha256"]!=digest or prior["samples"]!=samples or prior["seed"]!=seed:
      raise ValueError("Continuation checkpoint/cohort mismatch")
  start = continue_from or 0
  if end<=start:
    raise ValueError("End must exceed continuation horizon")
  errors,ious,positions,final_h,final_theta = [],[],[],[],[]
  frames_p,frames_a = [],[]
  maximum = 0.
  for begin in range(0,samples,8):
    n = min(8,samples-begin)
    if archive is None:
      h,a,pos = draw(n,"cuda",cfg["variant"],rng,angle_rng)
    else:
      h,a,pos = [torch.as_tensor(archive[k][begin:begin+n],device="cuda") for k in ("h","theta","pos")]
    target = targets(pos,coords,1)[:,0].bool()
    observer = Observer(model,n,"cuda",True)
    observer.h.copy_(h)
    observer.theta.copy_(a)
    observer.theta0.copy_(a)
    observer.max_static_error.zero_()
    observer.target.copy_(target)
    metrics = h.new_empty(end-start+1,n,2)
    metrics[0] = observer.metrics()
    for t in range(start+1,end+1):
      observer.graph.replay()
      metrics[t-start] = observer.measurement
      if begin==0 and t in (48,128,512,1024,4096):
        frames_p.append(model.logits(observer.h[:2]).sigmoid().cpu().numpy())
        frames_a.append(observer.theta[:2].cpu().numpy())
    maximum = max(maximum,float(observer.max_static_error))
    e,q = metrics.permute(2,1,0).cpu().numpy()
    if archive:
      e = np.concatenate((archive["errors"][begin:begin+n,:-1],e),axis=1)
      q = np.concatenate((archive["soft_iou"][begin:begin+n,:-1],q),axis=1)
    errors.append(e.astype(np.int16))
    ious.append(q)
    positions.append(pos.cpu().numpy())
    final_h.append(observer.h.cpu().numpy().copy())
    final_theta.append(observer.theta.cpu().numpy().copy())
  e,q = np.concatenate(errors),np.concatenate(ious)
  report, event_data = events(e,q)
  report.update(seed=seed,angle_seed=seed+ANGLE_OFFSET,checkpoint_sha256=digest,
                checkpoint=weights.name,variant=cfg["variant"],max_fixed_angle_error=maximum,
                continuation_from=continue_from)
  if cfg["variant"]!="A":
    assert maximum==0
  if archive is not None:
    frames_p = [*archive["example_p"],*frames_p]
    frames_a = [*archive["example_theta"],*frames_a]
  np.savez_compressed(out.with_suffix(".npz"),errors=e,soft_iou=q,**event_data,
    h=np.concatenate(final_h),theta=np.concatenate(final_theta),pos=np.concatenate(positions),
    example_p=np.array(frames_p),example_theta=np.array(frames_a))
  write_json(out.with_suffix(".json"),report)
  print(run.name,f"t={end}",report,flush=True)
  return report


if __name__=="__main__":
  torch.set_num_threads(2)
  p = argparse.ArgumentParser()
  p.add_argument("run",type=Path)
  p.add_argument("--end",type=int,default=128)
  p.add_argument("--samples",type=int,default=64)
  p.add_argument("--seed",type=int,default=TEST_SEED)
  p.add_argument("--continue-from",type=int)
  a = p.parse_args()
  evaluate(a.run,a.end,a.samples,a.seed,a.continue_from)
