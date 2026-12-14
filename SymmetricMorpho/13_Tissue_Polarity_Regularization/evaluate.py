"""Prescribed-pose test metrics, with gated continuation of the same organisms."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from core import Rollout
from model import SteerableNCA
from protocol import POSE_OFFSET, draw, prescribed
from targets import offsets, targets
from train import write_json


TEST_SEED = 135740
LONG_SEED = 135741


def metrics(e,q):
  q = q.astype(np.float64)
  correct = e==0
  n,length = correct.shape
  timeline = np.arange(length)[None]
  formed = correct.any(1)
  early = correct[:,:min(49,length)].any(1)
  first = np.where(formed,correct.argmax(1),-1)
  fail = (~correct)&(timeline>first[:,None])&formed[:,None]
  fail_time = np.where(fail.any(1),fail.argmax(1),-1)
  recovered = correct&(timeline>fail_time[:,None])&(fail_time[:,None]>=0)
  recovery = np.where(recovered.any(1),recovered.argmax(1),-1)
  continuous = formed&~fail.any(1)
  report = dict(samples=n,formed48=int(early.sum()),ever_formed=int(formed.sum()),
    first_exact_median=float(np.median(first[formed])) if formed.any() else None,
    first48_median=float(np.median(first[early])) if early.any() else None,
    exact48=int(correct[:,min(48,length-1)].sum()),end_exact=int(correct[:,-1].sum()),
    continuous=int(continuous.sum()),continuous_formed48=int((continuous&early).sum()),
    denominator_formed48=int(early.sum()),formed_then_failed=int(fail.any(1).sum()),
    first_failure_median=float(np.median(fail_time[fail_time>=0])) if fail.any() else None,
    recovered=int((recovery>=0).sum()),mean_errors48=float(e[:,min(48,length-1)].mean()),
    end_mean_errors=float(e[:,-1].mean()),end_max_errors=int(e[:,-1].max()),
    mean_iou=float(q.mean()),mean_min_iou=float(q.min(1).mean()),
    end_mean_iou=float(q[:,-1].mean()),end_min_iou=float(q[:,-1].min()),
    mean_min_iou_after48=float(q[:,min(48,length-1):].min(1).mean()))
  return report,dict(first_exact=first,first_failure=fail_time,first_recovery=recovery,
                     formed48=early,continuous=continuous)


def summarize(e,q,pose,alt):
  overall,event = metrics(e,q)
  by_pose = {}
  confusion = np.zeros((4,5),dtype=int)
  for k in range(4):
    take = pose==k
    r,_ = metrics(e[take],q[take])
    r["wrong_pose_exact48"] = int(((alt[take,min(48,e.shape[1]-1)].min(1)==0)&(e[take,min(48,e.shape[1]-1)]>0)).sum())
    r["wrong_pose_exact_end"] = int(((alt[take,-1].min(1)==0)&(e[take,-1]>0)).sum())
    by_pose[str(k*90)] = r
    guessed = alt[take,-1].argmin(1)
    guessed = np.where(alt[take,-1].min(1)==0,guessed,4)
    confusion[k] = np.bincount(guessed,minlength=5)
  overall.update(per_pose=by_pose,confusion_end=confusion.tolist(),
    confusion_columns=["0","90","180","270","no exact F"],
    wrong_pose_exact48=sum(r["wrong_pose_exact48"] for r in by_pose.values()),
    wrong_pose_exact_end=sum(r["wrong_pose_exact_end"] for r in by_pose.values()))
  return overall,event


class Observer(Rollout):
  def __init__(self,model,batch,device,capture):
    self.bank = torch.zeros(batch,4,24,24,device=device,dtype=torch.bool)
    self.pose_errors = torch.empty(batch,4,device=device,dtype=torch.int64)
    super().__init__(model,batch,device,capture)

  def metrics(self):
    p = self.model.logits(self.h).sigmoid()
    error = ((p>=.5)!=self.target).sum((1,2))
    iou = (p*self.target).sum((1,2))/(self.target.sum((1,2))+(p*~self.target).sum((1,2))).clamp_min(1)
    self.pose_errors.copy_(((p[:,None]>=.5)!=self.bank).sum((2,3)))
    return torch.stack((error,iou),dim=-1)


@torch.inference_mode()
def evaluate(run,end=128,samples=64,seed=TEST_SEED,continue_from=None,prefix="test"):
  started = time.perf_counter()
  checkpoint = run/"best.pt"
  digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
  output = run/f"{prefix}_{end}"
  if output.with_suffix(".json").exists():
    report = json.loads(output.with_suffix(".json").read_text())
    assert report["checkpoint_sha256"]==digest and report["samples"]==samples and report["seed"]==seed
    return report
  if samples%8:
    raise ValueError("Use multiples of eight, balanced across four poses.")
  model = SteerableNCA().cuda().eval().requires_grad_(False)
  model.load_state_dict(torch.load(checkpoint,map_location="cuda",weights_only=True))
  coords = offsets("cuda")
  rng = torch.Generator(device="cuda").manual_seed(seed)
  pose_rng = torch.Generator(device="cuda").manual_seed(seed+POSE_OFFSET)
  saved = None
  if continue_from:
    with np.load(run/f"{prefix}_{continue_from}.npz") as raw:
      saved = dict(raw)
    prior = json.loads((run/f"{prefix}_{continue_from}.json").read_text())
    assert prior["checkpoint_sha256"]==digest and prior["samples"]==samples and prior["seed"]==seed
  begin_time = continue_from or 0
  if end<=begin_time:
    raise ValueError(end)
  pieces = {}
  frame_p,frame_theta,frame_times = [],[],[]
  for begin in range(0,samples,8):
    if saved is None:
      h,a,pos,pose = draw(8,"cuda",rng,pose_rng,balanced=True)
      initial_h,initial_a = h.clone(),a.clone()
    else:
      h,a,pos,pose = [torch.as_tensor(saved[k][begin:begin+8],device="cuda")
                      for k in ("h","theta","pos","pose")]
      initial_h,initial_a = [torch.as_tensor(saved[k][begin:begin+8],device="cuda")
                             for k in ("initial_h","initial_theta")]
    goal = prescribed(pos,pose,coords).bool()
    bank = targets(pos,coords,4).bool()
    worker = Observer(model,8,"cuda",True)
    worker.h.copy_(h)
    worker.theta.copy_(a)
    worker.target.copy_(goal)
    worker.bank.copy_(bank)
    scores = h.new_empty(end-begin_time+1,8,2)
    diagnostic = torch.empty(end-begin_time+1,8,4,device="cuda",dtype=torch.int16)
    for t in range(begin_time,end+1):
      if t>begin_time:
        worker.graph.replay()
      current = worker.metrics() if t==begin_time else worker.measurement
      scores[t-begin_time] = current
      diagnostic[t-begin_time] = worker.pose_errors
      if begin==0 and t in (0,16,32,48,64,128,256,512,1024,4096):
        # First four examples represent the four prescribed orientations.
        frame_p.append(model.logits(worker.h[:4]).sigmoid().cpu().numpy())
        frame_theta.append(worker.theta[:4].cpu().numpy())
        frame_times.append(t)
    e,q = scores.permute(2,1,0).cpu().numpy()
    alt = diagnostic.transpose(0,1).cpu().numpy()
    if saved is not None:
      e = np.concatenate((saved["errors"][begin:begin+8,:-1],e),axis=1)
      q = np.concatenate((saved["soft_iou"][begin:begin+8,:-1],q),axis=1)
      alt = np.concatenate((saved["pose_errors"][begin:begin+8,:-1],alt),axis=1)
    fields = dict(errors=e.astype(np.int16),soft_iou=q,pose_errors=alt,
                  h=worker.h.cpu().numpy().copy(),theta=worker.theta.cpu().numpy().copy(),
                  pos=pos.cpu().numpy(),pose=pose.cpu().numpy(),
                  initial_h=initial_h.cpu().numpy(),initial_theta=initial_a.cpu().numpy())
    for key,value in fields.items():
      pieces.setdefault(key,[]).append(value)
  data = {k:np.concatenate(v) for k,v in pieces.items()}
  report,events = summarize(data["errors"],data["soft_iou"],data["pose"],data["pose_errors"])
  report.update(seed=seed,pose_seed=seed+POSE_OFFSET,steps=end,checkpoint_sha256=digest,
                unique_seed_positions=int(len(np.unique(data["pos"]))),continuation_from=continue_from,
                elapsed_seconds=time.perf_counter()-started)
  if saved is not None:
    take = saved["frame_times"]<begin_time
    frame_p = [*saved["frames_p"][take],*frame_p]
    frame_theta = [*saved["frames_theta"][take],*frame_theta]
    frame_times = [*saved["frame_times"][take].tolist(),*frame_times]
  np.savez_compressed(output.with_suffix(".npz"),**data,**events,frames_p=frame_p,
                      frames_theta=frame_theta,frame_times=frame_times)
  write_json(output.with_suffix(".json"),report)
  print(run.name,f"t={end}: formed48={report['formed48']}/{samples}, "
        f"continuous={report['continuous_formed48']}/{samples}, "
        f"per_phi={[r['continuous_formed48'] for r in report['per_pose'].values()]}",flush=True)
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
