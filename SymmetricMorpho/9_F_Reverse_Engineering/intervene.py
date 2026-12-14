"""Paired patch and readout-nullspace pulses on the archived F anchors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from core import DISTANCE, N, SQUARES, geometry, move
from model import SIZE, TAU
from sweep import PROBES, Sweep, load_model, write_json
from sweep_analysis import load
from targets import offsets, targets


RNG = 95744


def choose(rate,d):
  near = SQUARES[(d[SQUARES].min(1)==1)&((d[SQUARES]==1).sum(1)>=2)]
  far = SQUARES[d[SQUARES].min(1)>=8]
  rank = rate[near].sum(1)
  high = near[rank.argmax()]
  robust = near[~np.isin(near,high).any(1)]
  return {"sensitive":high,"robust":robust[rate[robust].sum(1).argmin()],
          "far":far[d[far].min(1).argmax()]}


@torch.inference_mode()
def example(path,model,h,a,target,indices,pulse,hidden,follow):
  h = h.repeat(2,1,1,1)
  a = a.repeat(2,1,1)
  if hidden is None:
    a[1].view(-1)[indices] = (a[1].view(-1)[indices]+pulse).remainder(TAU)
  else:
    h[1].view(N,16)[indices[0]] += hidden
  h_list,angles,logits = [],[],[]
  for t in range(follow+1):
    h_list.append(h.cpu().numpy())
    angles.append(a.cpu().numpy())
    logits.append(model.logits(h).cpu().numpy())
    if t<follow:
      h,a = model.step(h,a)
  np.savez_compressed(path,h=h_list,theta=angles,logits=logits,target=target.cpu().numpy(),
                      indices=indices,pulse=pulse,hidden=hidden is not None)


@torch.inference_mode()
def run(root,output,device,capture):
  torch.set_num_threads(2)
  cfg = json.loads((root/"config.json").read_text())
  follow = cfg["follow"]
  output.mkdir(exist_ok=False,parents=True)
  model = load_model(device)
  from stencil import EquivalentStep
  step = EquivalentStep(model) if device=="cuda" else None
  with np.load(root/"anchors.npz") as raw:
    anchor = dict(raw)
  with np.load(root/"maps.npz") as raw:
    rates = raw["loss_probability"]
  age = [t for t in PROBES if t<=follow]
  ids = np.flatnonzero(anchor["eligible"])
  pos = anchor["pos"][ids]
  h,a = [torch.as_tensor(anchor[k][ids],device=device) for k in ("h","theta")]
  target = targets(torch.as_tensor(pos,device=device),offsets(device),1)[:,0].bool()
  control_h,control_a = [torch.as_tensor(anchor[k][ids],device=device) for k in ("control_h","control_theta")]
  cov = torch.as_tensor(anchor["cov"][ids],device=device,dtype=torch.float64)
  w = model.readout.weight[0].double()
  u = w/w.norm()
  P = torch.eye(16,device=device,dtype=torch.float64)-u[:,None]*u[None]
  distance,_,_,_,_ = geometry()
  holders = {}
  regions = [distance==0,distance==1,(distance>=2)&(distance<8),distance>=8]
  hotspots = rates.argmax(1)
  initial = sorted(set([int(np.flatnonzero(mask)[0]) for mask in regions]+
                       [int(x) for x in hotspots]+[int(distance.argmax())]))
  patches = choose(rates[1],distance)
  write_json(output/"config.json",{"rng":RNG,"follow":follow,"ids":ids.tolist(),"response_times":age,
    "hidden_pilot_sites":initial,"patches":{k:v.tolist() for k,v in patches.items()},
    "amplitude_factors":[1,4],"amplitude_floor_norm":0.10,"pca_sign":"largest coefficient positive",
    "checkpoint_sha256":cfg["checkpoint_sha256"]})
  reports = {}
  _,_,sites,eligible,scan = load(root)
  assert np.array_equal(eligible,ids)
  for p,degrees in enumerate((90,180)):
    site = int(hotspots[p])
    row = int(np.flatnonzero(sites==site)[0])
    i = int(scan[p,row,:,3].argmax())
    index = move(np.array([[site]]),pos[i:i+1])[0]
    example(output/f"example_theta_{degrees}.npz",model,h[i:i+1],a[i:i+1],target[i],
            index,degrees*np.pi/180,None,follow)

  def block(tag,relative,pulse,mode=None,factor=1):
    relative = np.atleast_2d(relative)
    n = len(h)
    metrics, responses, sizes, null_errors, logit_at_pulse = [], [], [], [], []
    best = None
    for start in range(0,len(relative)*n,512):
      idx = np.arange(start,min(start+512,len(relative)*n))
      sites = relative[idx//n]
      source = idx%n
      indices = move(sites,pos[source])
      actual = torch.as_tensor(indices,device=device)
      spatial = torch.as_tensor(DISTANCE[indices].min(1).clip(max=12),device=device)
      if len(idx) not in holders:
        holders[len(idx)] = Sweep(model,len(idx),device,capture,step)
      delta = None
      if mode:
        c = cov[source,actual[:,0]]
        if mode=="random":
          v = torch.as_tensor(np.stack([
            np.random.default_rng(np.random.SeedSequence((RNG,int(ids[j]),int(site)))).normal(size=16)
            for j,site in zip(source,sites[:,0])
          ]),device=device)
        else:
          _,axes = torch.linalg.eigh(P@c@P)
          v = axes[..., -1]
          sign = v.gather(1,v.abs().argmax(1,keepdim=True)).sign()
          v = v*sign
        v = v@P
        v /= v.norm(dim=1,keepdim=True)
        amp = c.diagonal(dim1=1,dim2=2).sum(1).clamp_min(.01).sqrt()*factor
        delta = (v*amp[:,None]).float()
        sizes.extend(amp.cpu().tolist())
        null_errors.extend((delta.double()@w).abs().cpu().tolist())

      def reference(t):
        k = age.index(t)
        return control_h[source,k],control_a[source,k]

      worker = holders[len(idx)]
      result = worker.evaluate(h[source],a[source],target[source],actual,pulse,follow,
                               reference,spatial,delta)
      logit_at_pulse.append(worker.immediate_logit)
      metrics.append(result[follow])
      responses.append(result["response"])
      if mode and factor==4:
        j = int(result[follow][:,3].argmax())
        score = float(result[follow][j,3])
        if best is None or score>best[0]:
          best = (score,int(source[j]),indices[j],delta[j].clone())
    e = np.concatenate(metrics).reshape(len(relative),n,7)
    r = np.concatenate(responses).reshape(len(relative),n,len(age),13,3)
    np.savez_compressed(output/f"{tag}.npz",metrics=e,response=r,sites=relative,
                        amplitude=np.array(sizes),null_errors=np.array(null_errors))
    affected = e[...,0]>=0
    if best is not None:
      _,i,index,v = best
      example(output/f"example_{tag}.npz",model,h[i:i+1],a[i:i+1],target[i],
              index,pulse,v,follow)
    item = {"n":int(affected.size),"affected":int(affected.sum()),"site_counts":affected.sum(1).tolist(),
            "end_exact":int((e[...,1]==0).sum()),"recovered":int((e[...,4]>=0).sum()),
            "max_error":int(e[...,2].max()),
            "max_w_dot_delta":float(max(null_errors,default=0)),
            "max_logit_change_at_pulse":max(logit_at_pulse)}
    reports[tag] = item
    print(tag,item,flush=True)
    return affected.any()

  for key,value in patches.items():
    for pulse in (90,180):
      block(f"patch_{key}_{pulse}",value,pulse*np.pi/180)
  relevant = False
  for mode in ("random","pca"):
    for factor in (1,4):
      relevant |= block(f"hidden_{mode}_{factor}",np.array(initial)[:,None],0,mode,factor)
  if relevant:
    neighboring = np.setdiff1d(np.flatnonzero(distance<=1),initial)
    for mode in ("random","pca"):
      for factor in (1,4):
        block(f"extension_{mode}_{factor}",neighboring[:,None],0,mode,factor)
  write_json(output/"results.json",reports)
  (output/"completed").touch()


if __name__=="__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("sweep",type=Path)
  parser.add_argument("output",type=Path)
  parser.add_argument("--device",default="cuda")
  parser.add_argument("--capture",action="store_true")
  a = parser.parse_args()
  run(a.sweep,a.output,a.device,a.capture)
