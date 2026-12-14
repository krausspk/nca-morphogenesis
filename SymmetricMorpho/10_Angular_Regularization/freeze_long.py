"""Follow paired control and t=512 freeze through the final test horizon."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from causal import SAMPLES, SEED
from core import Rollout
from longitudinal import event_summary
from model import SteerableNCA, angular_difference, initial
from targets import targets
from train import coordinates_for, write_report


ANCHOR = 512
END = 4096
PROBES = (0,1,8,32,128,256,512,1024,2048,END-ANCHOR)


class FreezePair(Rollout):
  def tick(self):
    h,theta = self.model.step(self.h,self.theta)
    self.h.copy_(h)
    self.theta[:SAMPLES].copy_(theta[:SAMPLES])
    self.measurement = self.metrics()


@torch.inference_mode()
def assay(path):
  cfg = json.loads((path/"config.json").read_text())
  model = SteerableNCA().cuda().eval().requires_grad_(False)
  model.load_state_dict(torch.load(path/"best.pt",weights_only=True))
  rng = torch.Generator(device="cuda").manual_seed(SEED)
  h,a,pos = initial(SAMPLES,"cuda","fixed",rng)
  coords = coordinates_for(cfg["glyph"],"cuda")
  target = targets(pos,coords,1)[:,0].bool()
  pre = Rollout(model,SAMPLES,"cuda",True)
  pre.record(h,a,target,ANCHOR)
  pair = FreezePair(model,2*SAMPLES,"cuda",True)
  pair.h.copy_(pre.h.repeat(2,1,1,1))
  pair.theta.copy_(pre.theta.repeat(2,1,1))
  pair.target.copy_(target.repeat(2,1,1))
  score = h.new_empty(END-ANCHOR+1,2,SAMPLES,2)
  active = []
  for t in range(len(score)):
    if t:
      pair.graph.replay()
    score[t] = (pair.measurement if t else pair.metrics()).reshape(2,SAMPLES,2)
    if t in PROBES:
      h0,h1 = pair.h.chunk(2)
      a0,a1 = pair.theta.chunk(2)
      dh = (h0-h1).square().mean((1,2,3)).sqrt()
      da = angular_difference(a0,a1).abs().mean((1,2))
      dl = (model.logits(h0)-model.logits(h1)).abs().mean((1,2))
      active.append(torch.stack((dh,da,dl),dim=1).cpu().numpy())
  values = score.cpu().numpy()
  active = np.stack(active)
  use = values[0,0,:,0]==0
  report = {"anchor":ANCHOR,"end":END,"seed":SEED,"eligible":int(use.sum()),
            "probes":PROBES,"response_means":active.mean(1).tolist()}
  for i,label in enumerate(("control","freeze")):
    d = values[:,i,:,:][:,use]
    report[label] = event_summary(d[...,0].T,d[...,1].T,len(values)-1)[0] if use.any() else None
  np.savez_compressed(path/"freeze_long.npz",scores=values,response=active,positions=pos.cpu().numpy(),
                      probe_steps=PROBES)
  write_report(path/"freeze_long.json",report)
  print(path.name,report["eligible"],report["control"],report["freeze"],flush=True)


if __name__=="__main__":
  p = argparse.ArgumentParser()
  p.add_argument("runs",nargs="+",type=Path)
  a = p.parse_args()
  torch.set_num_threads(2)
  for run in a.runs:
    assay(run)
