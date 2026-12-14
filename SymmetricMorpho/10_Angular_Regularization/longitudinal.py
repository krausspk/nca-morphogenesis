"""Final seed-held-out morphology and joint angular/hidden dynamics."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from core import DISTANCE, N, NEIGHBORS, Rollout, move
from measure import FLOOR, angle_maps, per_organism
from model import SIZE, SteerableNCA, initial
from train import TEST_SEED, coordinates_for, write_report
from targets import targets


TIMES = (32,36,40,44,48,128,512,1024,4096)
REGIONS = ("Figur","Rand","Umgebung","Fern")
MATURE = 1024
EARLY = 256


def event_summary(e,iou,t):
  failed = e[:,:t+1]>0
  exact = ~failed
  ever = exact.any(1)
  first = np.where(ever,exact.argmax(1),-1)
  timeline = np.arange(t+1)
  late = failed & (timeline[None]>first[:,None]) & ever[:,None]
  first_err = np.where(late.any(1),late.argmax(1),-1)
  restoration = exact & (timeline[None]>first_err[:,None]) & (first_err[:,None]>=0)
  recovery = np.where(restoration.any(1),restoration.argmax(1),-1)
  return dict(
    formed=int(ever.sum()),continuous=int((ever&~late.any(1)).sum()),exact_end=int(exact[:,-1].sum()),
    median_first=float(np.median(first[ever])) if ever.any() else None,
    median_first_error=float(np.median(first_err[first_err>=0])) if late.any() else None,
    recovered=int((recovery>=0).sum()),mean_errors=float(e[:,t].mean()),
    max_errors_after_formation=int(np.where(late,e[:,:t+1],0).max()),
    mean_soft_iou=float(iou[:,t].mean()),
  ),(first,first_err,recovery)


class Observer(Rollout):
  def tick(self):
    h,theta,self.increment = self.model.step(self.h,self.theta,return_increment=True)
    self.h.copy_(h)
    self.theta.copy_(theta)
    self.measurement = self.metrics()


def geometry(coordinates,device):
  figure = targets(torch.tensor([0],device=device),coordinates,1).cpu().numpy().reshape(N).astype(bool)
  distance = DISTANCE[:,figure].min(1)
  regions = np.select((distance==0,distance==1,distance<8),(0,1,2),default=3)
  return distance,regions


def collect_dynamics(h,a,inc,w,readout,region,distance,mature,lines):
  z = h[mature:]
  theta = a[mature:]
  phase,edges = angle_maps(theta,region,int(distance.argmax()))
  obs = per_organism(z,theta,w,readout,region,h[:mature+1],lines)
  eigen = np.linalg.eigvalsh(obs.pop("pca_cell").cpu().numpy()).clip(min=0)
  denom = (eigen**2).sum(1)
  pr = np.divide(eigen.sum(1)**2,denom,where=denom>0,out=np.zeros_like(denom))
  # Evaluate gradients and saturation in chunks to limit peak memory.
  neighbors = torch.as_tensor(NEIGHBORS,device=h.device)
  gradient = h.new_zeros(N)
  satur_h = h.new_zeros(N)
  satur_vis = h.new_zeros(N)
  for block in z.split(128):
    dx = block[:,neighbors[0]]-block
    dy = block[:,neighbors[1]]-block
    # Mean squared forward differences across both toroidal axes.
    gradient += (dx.square()+dy.square()).sum((0,2))/2
    satur_h += (block.abs()>3.8).float().mean(2).sum(0)
    p = (block@readout[:16]+readout[16]).sigmoid()
    satur_vis += ((p<.01)|(p>.99)).sum(0)
  # The phasor represents locking relative to the fixed far reference.
  phasor = torch.complex(phase[:,6].cos(),phase[:,6].sin())*phase[:,7]
  info = dict(angle=phase,edges=edges,phasor=phasor,
              angle_rms=inc[mature:].square().mean(0).sqrt(),
              gradient=(gradient/(len(z)*16)).sqrt(),saturation_h=satur_h/len(z),
              saturation_visible=satur_vis/len(z),**obs)
  info = {k:v.cpu().numpy() for k,v in info.items()}
  info["cell_pr"] = pr
  info["cell_active"] = eigen.sum(1)>16*FLOOR**2
  return info


@torch.inference_mode()
def evaluate(run, samples=256, dynamics=16, steps=4096, batch=8, device="cuda", capture=True,
             seed=TEST_SEED, prefix="test"):
  path = run/"best.pt"
  config = json.loads((run/"config.json").read_text())
  sha = hashlib.sha256(path.read_bytes()).hexdigest()
  if sha!=json.loads((run/"hashes.json").read_text())["best.pt"]:
    raise ValueError(f"Checkpoint hash mismatch: {run}")
  model = SteerableNCA().to(device).eval().requires_grad_(False)
  model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
  coords = coordinates_for(config["glyph"],device)
  dist,regions = geometry(coords,device)
  region = torch.as_tensor(regions,device=device)
  lines = [torch.as_tensor(np.flatnonzero(regions==i)[:8],device=device) for i in range(4)]
  readout = torch.cat((model.readout.weight[0],model.readout.bias))
  w = readout[:16]/readout[:16].norm()
  rng = torch.Generator(device=device).manual_seed(seed)
  errors,ious,positions,dynamic,examples = [],[],[],[],[]
  for start in range(0,samples,batch):
    n = min(batch,samples-start)
    h,a,pos = initial(n,device,"fixed",rng)
    target = targets(pos,coords,1)[:,0].bool()
    rollout = Observer(model,n,device,capture)
    rollout.h.copy_(h)
    rollout.theta.copy_(a)
    rollout.target.copy_(target)
    visible = h.new_empty(steps+1,n,2)
    visible[0] = rollout.metrics()
    store = start<dynamics and steps>=MATURE+32
    if store:
      history = h.new_empty(steps-EARLY+1,n,N,16)
      angles = h.new_empty(steps-EARLY+1,n,N)
      velocity = h.new_empty(steps-EARLY,n,N)
    for t in range(1,steps+1):
      if capture:
        rollout.graph.replay()
      else:
        rollout.tick()
      visible[t] = rollout.measurement
      if store and t>=EARLY:
        history[t-EARLY] = rollout.h.flatten(1,2)
        angles[t-EARLY] = rollout.theta.flatten(1)
        if t>EARLY:
          velocity[t-EARLY-1] = rollout.increment.flatten(1)
    e,iou = visible.permute(2,1,0).cpu().numpy()
    errors.append(e.astype(np.int16))
    ious.append(iou)
    positions.append(pos.cpu().numpy())
    if store:
      ids = move(np.broadcast_to(np.arange(N),(n,N)),positions[-1])
      for j in range(min(n,dynamics-start)):
        hh,aa,dd = [z[:,j,ids[j]].contiguous() for z in (history,angles,velocity)]
        obs = collect_dynamics(hh,aa,dd,w,readout,region,dist,MATURE-EARLY,lines)
        dynamic.append(obs)
        if start+j<2:
          row = hh[MATURE-EARLY::16].reshape(-1,N*16).cpu().numpy().astype(np.float64)
          row -= row.mean(0)
          s,basis = np.linalg.eigh(row@row.T)
          s = s[::-1].clip(min=0)
          fraction = s/s.sum() if s.sum()>0 else s
          trace = basis[:,-3:][:,::-1]*np.sqrt(s[:3])
          examples.append((trace,fraction.tolist(),float(1/(fraction@fraction)) if fraction.any() else 0.))
          np.savez_compressed(run/f"example_{start+j}.npz",time=np.arange(MATURE,steps+1,16),
                             h=row.astype(np.float32),theta=aa[MATURE-EARLY::16].cpu().numpy(),
                             h_trace=hh[MATURE-EARLY:][:,np.concatenate([line.cpu().numpy()[:2] for line in lines])].cpu().numpy(),
                             theta_trace=aa[MATURE-EARLY:][:,np.concatenate([line.cpu().numpy()[:2] for line in lines])].cpu().numpy(),
                             pca=trace,variance_fraction=fraction)
      del history,angles,velocity
    del rollout
  e, iou = np.concatenate(errors),np.concatenate(ious)
  frames = [t for t in TIMES if t<=steps]
  if steps not in frames:
    frames.append(steps)
  metrics = {str(t):event_summary(e,iou,t)[0] for t in frames}
  _, (first,error,recovery) = event_summary(e,iou,steps)
  np.savez_compressed(run/f"{prefix}.npz",errors=e,soft_iou=iou,pos=np.concatenate(positions),
                      first=first,first_error=error,first_recovery=recovery)
  report = dict(metrics=metrics,samples=samples,checkpoint_sha256=sha,steps=steps,
                test_seed=seed,criterion_continuous_fraction=.95,n_dynamics=len(dynamic))
  if dynamic:
    values = {key:np.stack([item[key] for item in dynamic]) for key in dynamic[0]}
    region_summary = {}
    for i,name in enumerate(REGIONS):
      pick = regions==i
      angle = values["angle"][:,pick]
      act = values["activity"][:,pick]
      valid = values["cell_active"][:,pick]
      pr = values["cell_pr"][:,pick][valid]
      rms = values["angle_rms"][:,pick]
      angle_freq = angle[...,5]
      resolved = angle_freq>0
      spec = values["regional_spectra"][:,i].mean((0,1))
      region_summary[name] = dict(
        sites=int(pick.sum()),angle_rms=float(np.sqrt(np.mean(rms**2))),
        angle_p95_site_rms=float(np.quantile(rms,.95)),angular_signed=float(angle[...,0].mean()),
        angular_absolute=float(angle[...,1].mean()),
        rotating_positive=float((angle[...,3]>=1).mean()),rotating_negative=float((angle[...,3]<=-1).mean()),
        excursion_p95_rad=float(2*np.pi*np.quantile(angle[...,4],.95)),
        excursion_max_rad=float(2*np.pi*angle[...,4].max()),
        bounded=float((angle[...,4]<1).mean()),bounded_resolved=float(((angle[...,4]<1)&resolved).mean()),
        phase_locking=float(values["edges"][:,i,0].mean()),
        angle_period=float(np.median(1/angle_freq[resolved])) if resolved.any() else None,
        h_rms=float(act[...,0].mean()),h_step_rms=float(act[...,3].mean()),
        h_gradient=float(values["gradient"][:,pick].mean()),
        h_peak_period=float(4096/(spec[1:].argmax()+1)) if spec[1:].max()>0 else None,
        logit_sd=float(act[...,9].mean()), cell_pr=float(pr.mean()) if len(pr) else None,
        active_h_fraction=float(valid.mean()),h_saturated=float(values["saturation_h"][:,pick].mean()),
        readout_saturated=float(values["saturation_visible"][:,pick].mean()))
    # Retain regional channel spectra/ACF and compact cell metrics, including coupling.
    values.pop("acf")
    for key in ("spectral","coupling"):
      values[key] = values[key].astype(np.float16)
    np.savez_compressed(run/"dynamics.npz",**values,regions=regions,distance=dist)
    report.update(regions=region_summary,dynamics_window=[MATURE,steps],
      dynamics_continuous=event_summary(e[:dynamics],iou[:dynamics],steps)[0]["continuous"],
      example_grid_pr=[row[2] for row in examples])
  write_report(run/f"{prefix}.json",report)
  print(f"{run.name} ({prefix}): {metrics[str(steps)]['continuous']}/{samples} continuously exact, t={steps}",flush=True)


if __name__=="__main__":
  torch.set_num_threads(2)
  p = argparse.ArgumentParser()
  p.add_argument("run",type=Path)
  p.add_argument("--samples",type=int,default=256)
  p.add_argument("--dynamics",type=int,default=16)
  p.add_argument("--steps",type=int,default=4096)
  args = p.parse_args()
  evaluate(args.run,args.samples,args.dynamics,args.steps)
