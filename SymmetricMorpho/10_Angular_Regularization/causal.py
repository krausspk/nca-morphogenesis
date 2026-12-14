"""Paired freeze and pulse controls, without retraining."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from core import N, Rollout, move
from longitudinal import REGIONS, event_summary, geometry
from model import SteerableNCA, TAU, angular_difference, initial
from targets import targets
from train import coordinates_for, write_report


SEED = 105745
BRANCHES = ("control","freeze","figure_90","figure_180","rim_90","rim_180")
SAMPLES = 32
HORIZON = 512


class Branches(Rollout):
  def tick(self):
    h,a = self.model.step(self.h,self.theta)
    self.h.copy_(h)
    self.theta[:SAMPLES].copy_(a[:SAMPLES])
    self.theta[SAMPLES*2:].copy_(a[SAMPLES*2:])
    self.measurement = self.metrics()


@torch.inference_mode()
def assay(run):
  config = json.loads((run/"config.json").read_text())
  device = "cuda"
  model = SteerableNCA().to(device).eval().requires_grad_(False)
  model.load_state_dict(torch.load(run/"best.pt",map_location=device,weights_only=True))
  coords = coordinates_for(config["glyph"],device)
  rng = torch.Generator(device=device).manual_seed(SEED)
  h,a,pos = initial(SAMPLES,device,"fixed",rng)
  wanted = targets(pos,coords,1)[:,0].bool()
  _,region = geometry(coords,device)
  with np.load(run/"dynamics.npz") as raw:
    grad = raw["gradient"].mean(0)
  sites = [int(np.where(region==i,grad,-1).argmax()) for i in (0,1)]
  # Recreate all branches from the same t=512 states.
  warm = Rollout(model,SAMPLES,device,True)
  warm.record(h,a,wanted,512)
  branch = Branches(model,SAMPLES*len(BRANCHES),device,True)
  aa = branch.theta.reshape(len(BRANCHES),SAMPLES,N)
  branch.h.copy_(warm.h.repeat(len(BRANCHES),1,1,1))
  branch.theta.copy_(warm.theta.repeat(len(BRANCHES),1,1))
  branch.target.copy_(wanted.repeat(len(BRANCHES),1,1))
  idx = torch.as_tensor(move(np.broadcast_to(sites,(SAMPLES,2)),pos.cpu().numpy()),device=device)
  subjects = torch.arange(SAMPLES,device=device)
  score0 = branch.metrics().clone()
  logits0 = model.logits(branch.h)
  for i in range(4):
    cell = idx[:,i//2]
    aa[i+2,subjects,cell] = (aa[i+2,subjects,cell]+(1+i%2)*math.pi/2).remainder(TAU)
  torch.testing.assert_close(score0,branch.metrics(),atol=0,rtol=0)
  torch.testing.assert_close(logits0,model.logits(branch.h),atol=0,rtol=0)
  metrics = h.new_empty(HORIZON+1,len(BRANCHES),SAMPLES,2)
  change = h.new_empty(HORIZON+1,len(BRANCHES),SAMPLES,4,3)
  aligned = move(np.broadcast_to(np.arange(N),(SAMPLES,N)),pos.cpu().numpy())
  groups = torch.zeros(SAMPLES,N,device=device,dtype=torch.long)
  groups.scatter_(1,torch.as_tensor(aligned,device=device),torch.as_tensor(region,device=device).expand_as(groups))
  counts = torch.stack([(groups==r).sum(-1) for r in range(len(REGIONS))],dim=-1)
  for t in range(HORIZON+1):
    if t:
      branch.graph.replay()
    metrics[t] = (branch.measurement if t else score0).reshape(len(BRANCHES),SAMPLES,2)
    states = branch.h.reshape(len(BRANCHES),SAMPLES,N,16)
    logits = model.logits(states)
    dh = (states-states[:1]).square().mean(-1)
    da = angular_difference(aa,aa[:1]).abs()
    dl = (logits-logits[:1]).abs()
    for k,value in enumerate((dh,da,dl)):
      pooled = h.new_zeros(len(BRANCHES),SAMPLES,4).scatter_add_(2,groups.expand_as(value),value)/counts
      change[t,...,k] = pooled.sqrt() if k==0 else pooled
  data, response = metrics.cpu().numpy(),change.cpu().numpy()
  out = {}
  for j,name in enumerate(BRANCHES):
    exact_anchor = data[0,j,:,0]==0
    if exact_anchor.any():
      summary,_ = event_summary(data[:,j,exact_anchor,0].T,data[:,j,exact_anchor,1].T,HORIZON)
    else:
      summary = None
    out[name] = dict(eligible=int(exact_anchor.sum()),summary=summary)
  np.savez_compressed(run/"causal.npz",metrics=data,response=response,positions=pos.cpu().numpy(),
                      relative_sites=sites,branches=BRANCHES,region=region)
  report = dict(branches=out,sites=sites,seed=SEED,horizon=HORIZON,samples=SAMPLES,
    response_times=[0,1,8,32,128,256,512],response_means=response[[0,1,8,32,128,256,512]].mean(2).tolist())
  write_report(run/"causal.json",report)
  print(f"Causal controls: {run.name}",flush=True)


if __name__=="__main__":
  import sys
  torch.set_num_threads(2)
  assay(Path(sys.argv[1]))
