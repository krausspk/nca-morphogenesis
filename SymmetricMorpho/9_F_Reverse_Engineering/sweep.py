"""Exhaustive paired single-site angle pulses using inference only."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from core import N, Rollout, geometry, move
from model import SIZE, TAU, SteerableNCA, angular_difference, initial
from targets import offsets, targets


SHA = "b2cc7d69e91983963ca7c90e44b6cb3b0e2ce3881b82b3c79838d06fb7a68a59"
SEED = 95742
PROBES = (1, 8, 32, 128, 256, 512, 1024)
ANCHOR = 512
START_METRICS = 256
PULSES = (90,180)
NAMES = ("first_error","final_error","maximum_error","integrated_error",
         "first_recovery","mean_iou","minimum_iou")
FEATURES = ("omega","abs_omega","angle_R","angle_mean","phase_R","phase_mean",
            "gx","gy","gradient","laplacian")


def write_json(path, obj):
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
  tmp.replace(path)


def load_model(device):
  path = Path(__file__).with_name("phase_b.pt")
  if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
    raise RuntimeError("Unexpected model checkpoint")
  model = SteerableNCA().to(device).eval().requires_grad_(False)
  model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
  return model


def score(model,h,target):
  p = model.logits(h).sigmoid()
  error = ((p>=0.5)!=target).sum((1,2)).to(torch.int32)
  iou = (p*target).sum((1,2))/(20+(p*~target).sum((1,2)))
  return error,iou


def gradient_maps(h):
  east,west = h.roll(-1,2),h.roll(1,2)
  north,south = h.roll(1,1),h.roll(-1,1)
  gx,gy = (east-west)/2,(north-south)/2
  lap = 0.25*((east+west)+(north+south))-h
  xx,yy = gx.square().mean(3),gy.square().mean(3)
  return xx.sqrt(),yy.sqrt(),(xx+yy).sqrt(),lap.square().mean(3).sqrt()


@torch.no_grad()
def prepare(args,model,directory):
  coordinates = offsets(args.device)
  rng = torch.Generator(device=args.device).manual_seed(SEED)
  ref = int(geometry()[0].argmax())
  data = {}
  for begin in range(0,args.samples,32):
    h,theta,pos = initial(min(args.samples-begin,32),args.device,"fixed",rng)
    target = targets(pos,coordinates,1)[:,0].bool()
    p = pos.cpu().numpy()
    aligned = torch.as_tensor(move(np.broadcast_to(np.arange(N),(len(p),N)),p),device=args.device)
    refer = aligned[:,ref,None]
    totals = h.new_zeros(10,*theta.shape)
    start_h = None
    h_samples = []
    first = torch.full_like(pos,-1)
    damaged = torch.zeros_like(pos,dtype=torch.bool)
    for t in range(ANCHOR+1):
      e,_ = score(model,h,target)
      damaged |= (first>=0)&(e>0)
      first = torch.where((first<0)&(e==0),t,first)
      if t>=START_METRICS:
        h_samples.append(h)
        ref_angle = theta.flatten(1).gather(1,refer).view(-1,1,1)
        relative = theta-ref_angle
        totals[2] += theta.cos()
        totals[3] += theta.sin()
        totals[4] += relative.cos()
        totals[5] += relative.sin()
        for j,grid in enumerate(gradient_maps(h),6):
          totals[j] += grid
      if t<ANCHOR:
        h,new = model.step(h,theta)
        if t>=START_METRICS:
          delta = angular_difference(new,theta)
          totals[0] += delta
          totals[1] += delta.abs()
        theta = new
    means = totals/(ANCHOR-START_METRICS+1)
    means[:2] = totals[:2]/(ANCHOR-START_METRICS)
    c,s,cr,sr = means[2:6]
    maps = torch.stack((means[0],means[1],(c*c+s*s).sqrt(),torch.atan2(s,c),
                        (cr*cr+sr*sr).sqrt(),torch.atan2(sr,cr),*means[6:]))
    maps = maps.flatten(2).gather(2,aligned[None].expand(len(maps),-1,-1)).transpose(0,1)
    fluct = torch.stack(h_samples,dim=1).flatten(2,3)
    fluct = fluct-fluct.mean(1,keepdim=True)
    cov = torch.einsum("btni,btnj->bnij",fluct,fluct)/fluct.shape[1]
    eligible = (first>=0)&~damaged
    visible = model.logits(h).sigmoid()
    runner = Rollout(model,len(h),args.device,args.capture)
    control,scores,_ = runner.record(h,theta,target,args.follow)
    sham = theta.clone().flatten(1)
    site = refer
    sham.scatter_(1,site,(sham.gather(1,site)+0).remainder(TAU))
    torch.testing.assert_close(sham.reshape_as(theta),theta,atol=0,rtol=0)
    check,sham_scores,_ = runner.record(h,sham.reshape_as(theta),target,args.follow)
    torch.testing.assert_close(control,check,atol=0,rtol=0)
    torch.testing.assert_close(scores,sham_scores,atol=0,rtol=0)
    runner.h.copy_(h)
    runner.theta.copy_(theta)
    controls_h, controls_theta = [], []
    for t in range(1,args.follow+1):
      if runner.graph is None:
        runner.tick()
      else:
        runner.graph.replay()
      if t in PROBES:
        controls_h.append(runner.h.cpu().numpy().copy())
        controls_theta.append(runner.theta.cpu().numpy().copy())
    fields = dict(h=h,theta=theta,pos=pos,visible=visible,first=first,eligible=eligible,maps=maps,
                  errors=scores[...,0].T.to(torch.int16),soft_iou=scores[...,1].T,cov=cov)
    for name,array in fields.items():
      data.setdefault(name,[]).append(array.cpu().numpy())
    data.setdefault("control_h",[]).append(np.stack(controls_h,axis=1))
    data.setdefault("control_theta",[]).append(np.stack(controls_theta,axis=1))
  data = {key:np.concatenate(value) for key,value in data.items()}
  np.savez_compressed(directory/"anchors.npz",**data)
  return data


class Sweep:
  """Keep one live state and seven running metrics for each independent branch."""
  def __init__(self,model,batch,device,capture,step=None):
    self.model = model
    self.step = step or model.step
    self.h = torch.zeros(batch,SIZE,SIZE,16,device=device)
    self.theta = self.h.new_zeros(batch,SIZE,SIZE)
    self.target = torch.zeros_like(self.theta,dtype=torch.bool)
    self.t = torch.zeros((),device=device,dtype=torch.int32)
    self.first = torch.zeros(batch,device=device,dtype=torch.int32)
    self.recover = self.first.clone()
    self.maximum = self.first.clone()
    self.integrated = self.first.clone()
    self.final = self.first.clone()
    self.mean_q = self.h.new_zeros(batch)
    self.min_q = self.mean_q.clone()
    self.graph = None
    if capture:
      stream = torch.cuda.Stream()
      stream.wait_stream(torch.cuda.current_stream())
      with torch.cuda.stream(stream):
        self.tick()
      torch.cuda.current_stream().wait_stream(stream)
      self.graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(self.graph):
        self.tick()

  def tick(self):
    h,theta = self.step(self.h,self.theta)
    self.h.copy_(h)
    self.theta.copy_(theta)
    self.t.add_(1)
    e,q = score(self.model,h,self.target)
    self.first.copy_(torch.where((self.first<0)&(e>0),self.t,self.first))
    self.recover.copy_(torch.where((self.recover<0)&(self.first>=0)&(e==0),self.t,self.recover))
    self.maximum.copy_(torch.maximum(self.maximum,e))
    self.integrated.add_(e)
    self.final.copy_(e)
    self.mean_q.add_(q)
    self.min_q.copy_(torch.minimum(self.min_q,q))

  def evaluate(self,h,theta,target,index,delta,follow,reference=None,spatial=None,hidden=None):
    self.h.copy_(h)
    self.theta.copy_(theta)
    self.target.copy_(target)
    visible = self.model.logits(self.h)
    if hidden is None:
      self.theta.flatten(1).scatter_(1,index,(self.theta.flatten(1).gather(1,index)+delta).remainder(TAU))
    else:
      self.h.flatten(1,2)[torch.arange(len(h),device=h.device),index[:,0]] += hidden
    changed = self.model.logits(self.h)
    self.immediate_logit = float((changed-visible).abs().max())
    torch.testing.assert_close(visible,changed,atol=2e-5 if hidden is not None else 0,rtol=0)
    assert torch.equal(visible>=0,changed>=0)
    self.t.zero_()
    for x in (self.first,self.recover):
      x.fill_(-1)
    for x in (self.maximum,self.integrated,self.final,self.mean_q):
      x.zero_()
    self.min_q.fill_(1)
    results = {}
    probes = []
    for t in range(1,follow+1):
      if self.graph is None:
        self.tick()
      else:
        self.graph.replay()
      if t==512 or t==follow:
        fields = (self.first,self.final,self.maximum,self.integrated,self.recover,self.mean_q/t,self.min_q)
        results[t] = torch.stack(fields,1).cpu().numpy()
      if reference is not None and t in PROBES:
        rh,ra = reference(t)
        dh = (self.h-rh).square().mean(3).flatten(1)
        da = angular_difference(self.theta,ra).abs().flatten(1)
        dl = (self.model.logits(self.h)-self.model.logits(rh)).abs().flatten(1)
        count = dh.new_zeros(len(h),13).scatter_add_(1,spatial,torch.ones_like(dh))
        vals = [x.new_zeros(len(h),13).scatter_add_(1,spatial,x)/count.clamp_min(1)
                for x in (dh,da,dl)]
        vals[0] = vals[0].sqrt()
        probes.append(torch.stack(vals,dim=-1).cpu().numpy())
    if probes:
      results["response"] = np.stack(probes,axis=1)
    return results


@torch.no_grad()
def experiment(args):
  torch.set_num_threads(2)
  model = load_model(args.device)
  args.output.mkdir(parents=True,exist_ok=args.resume)
  started = time.monotonic()
  if args.resume:
    config = json.loads((args.output/"config.json").read_text())
    for key in ("device","samples","batch","follow","capture","quick","fused"):
      if config.get(key,False)!=getattr(args,key):
        raise ValueError(f"Resume configuration differs in {key}")
  else:
    write_json(args.output/"config.json",{
      **vars(args),"output":str(args.output),"checkpoint_sha256":SHA,"seed":SEED,"pulses":PULSES,
      "anchor":ANCHOR,"metrics_start":START_METRICS,"metrics":NAMES,"features":FEATURES,
      "torch":str(torch.__version__),
    })
  if args.resume and (args.output/"anchors.npz").is_file():
    with np.load(args.output/"anchors.npz") as raw:
      data = dict(raw)
  else:
    data = prepare(args,model,args.output)
  eligible = np.flatnonzero(data["eligible"])
  if not len(eligible):
    raise RuntimeError("No eligible exact anchor")
  print(f"Eligible {len(eligible)}/{args.samples}. Control/SHAM agreement verified.",flush=True)
  pos = data["pos"][eligible]
  h,theta,seed = (torch.as_tensor(data[k][eligible],device=args.device) for k in ("h","theta","pos"))
  from core import DISTANCE
  steps = [t for t in PROBES if t<=args.follow]
  pool_h = torch.as_tensor(data["control_h"][eligible],device=args.device)
  pool_theta = torch.as_tensor(data["control_theta"][eligible],device=args.device)
  target = targets(seed,offsets(args.device),1)[:,0].bool()
  sites = (np.array([0,1,70,249,575]) if args.quick else np.arange(N))
  per_pulse = len(eligible)*len(sites)
  schedule = np.stack((np.repeat(sites,len(eligible)),np.tile(np.arange(len(eligible)),len(sites))),1)
  holders = {}
  step = None
  if args.fused:
    from stencil import EquivalentStep
    step = EquivalentStep(model)
  for pulse in PULSES:
    for begin in range(0,per_pulse,args.batch*12):
      path = args.output/f"pulse_{pulse}_{begin:07}.npz"
      if args.resume and path.is_file():
        continue
      results = {}
      for first in range(begin,min(begin+args.batch*12,per_pulse),args.batch):
        selected = schedule[first:min(first+args.batch,per_pulse)]
        rel,ids = selected.T
        if len(ids) not in holders:
          holders[len(ids)] = Sweep(model,len(ids),args.device,args.capture,step)
        holder = holders[len(ids)]
        absolute = move(rel[:,None],pos[ids])
        def reference(t):
          i = steps.index(t)
          return pool_h[ids,i],pool_theta[ids,i]

        result = holder.evaluate(h[ids],theta[ids],target[ids],
                                 torch.as_tensor(absolute,device=args.device),pulse*np.pi/180,args.follow,
                                 reference,torch.as_tensor(DISTANCE[absolute[:,0]].clip(max=12),
                                                           device=args.device))
        # Keep mean radial responses per anatomical site and batch. Sites
        # can straddle batches, so archive a sum and explicit branch counts.
        response = result.pop("response")
        for site in np.unique(rel):
          keep = rel==site
          results.setdefault("response_site",[]).append(np.array([site,keep.sum()]))
          results.setdefault("response_sum",[]).append(response[keep].sum(0))
        for t,values in result.items():
          results.setdefault(f"t{t}",[]).append(values)
      tmp = path.with_suffix(".tmp")
      with tmp.open("wb") as out:
        np.savez_compressed(out,**{key:np.stack(value) if key.startswith("response") else np.concatenate(value)
                                   for key,value in results.items()})
      tmp.replace(path)
      print(f"{pulse:+}°: {min(begin+args.batch*12,per_pulse)}/{per_pulse} branches, "
            f"{time.monotonic()-started:.1f}s",flush=True)
  write_json(args.output/"layout.json",{
    "eligible_ids":eligible.tolist(),"relative_sites":sites.tolist(),
    "control_continuous":int((data["errors"][eligible]==0).all(1).sum()),
    "excluded_ids":np.flatnonzero(~data["eligible"]).tolist(),
  })
  (args.output/"completed").touch()


if __name__=="__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output",type=Path)
  parser.add_argument("--device",default="cuda")
  parser.add_argument("--capture",action="store_true")
  parser.add_argument("--fused",action="store_true")
  parser.add_argument("--samples",type=int,default=256)
  parser.add_argument("--batch",type=int,default=512)
  parser.add_argument("--follow",type=int,default=512)
  parser.add_argument("--quick",action="store_true")
  parser.add_argument("--resume",action="store_true")
  args = parser.parse_args()
  if min(args.samples,args.batch,args.follow)<1 or ((args.capture or args.fused) and args.device!="cuda"):
    parser.error("positive counts and a CUDA device for capture are required")
  experiment(args)
