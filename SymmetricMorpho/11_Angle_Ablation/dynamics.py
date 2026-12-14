"""Joint regional hidden-state and angle measurements on four paired examples."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assess import checkpoint
from core import N, DISTANCE, NEIGHBORS, Rollout, move
from measure import spectra, LAGS
from model import SteerableNCA, angular_difference
from targets import targets, offsets
from train import ANGLE_OFFSET, draw, write_json


SEED = 115744
REGIONS = ("Figur","Rand","Umgebung","Fern")


@torch.inference_mode()
def analyze(run,start=256,end=512):
  cfg = json.loads((run/"config.json").read_text())
  model = SteerableNCA(cfg["variant"]).cuda().eval().requires_grad_(False)
  weights = checkpoint(run)
  model.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True))
  coords = offsets("cuda")
  target0 = targets(torch.tensor([0],device="cuda"),coords,1).cpu().numpy().reshape(N).astype(bool)
  distance = DISTANCE[:,target0].min(1)
  region = np.select((distance==0,distance==1,distance<8),(0,1,2),default=3)
  region_gpu = torch.as_tensor(region,device="cuda")
  rng = torch.Generator(device="cuda").manual_seed(SEED)
  arng = torch.Generator(device="cuda").manual_seed(SEED+ANGLE_OFFSET)
  h,a,pos = draw(4,"cuda",cfg["variant"],rng,arng)
  original_angles = a.clone()
  target = targets(pos,coords,1)[:,0].bool()
  worker = Rollout(model,4,"cuda",True)
  worker.h.copy_(h)
  worker.theta.copy_(a)
  worker.target.copy_(target)
  states = h.new_empty(end-start+1,4,N,16)
  angles = h.new_empty(end-start+1,4,N)
  records = h.new_empty(end+1,4,2)
  records[0] = worker.metrics()
  for t in range(1,end+1):
    worker.graph.replay()
    records[t] = worker.measurement
    if t>=start:
      states[t-start] = worker.h.flatten(1,2)
      angles[t-start] = worker.theta.flatten(1)
    if cfg["variant"]!="A" and t%128==0:
      assert torch.equal(worker.theta,original_angles)
  ids = move(np.broadcast_to(np.arange(N),(4,N)),pos.cpu().numpy())
  arrays,per_start = {},[]
  for j in range(4):
    x = states[:,j,ids[j]].contiguous()
    a = angles[:,j,ids[j]].contiguous()
    center = x-x[:1]
    center = center-center.mean(0)
    d = x[1:]-x[:-1]
    da = angular_difference(a[1:],a[:-1])
    rms = center.square().mean((0,2)).sqrt()
    step = d.square().mean((0,2)).sqrt()
    covariance = torch.bmm(center.permute(1,2,0),center.transpose(0,1))/len(x)
    eigen = torch.linalg.eigvalsh(covariance).clamp_min(0)
    eigen_sum = eigen.sum(1)
    pr = eigen_sum.square()/eigen.square().sum(1).clamp_min(1e-30)
    # Central-difference spatial gradient using the same four neighbors as the rule.
    grid = x.reshape(-1,24,24,16)
    gx = .5*(grid.roll(-1,2)-grid.roll(1,2))
    gy = .5*(grid.roll(-1,1)-grid.roll(1,1))
    gradient = (gx.square()+gy.square()).mean((0,3)).sqrt().flatten()
    logits = model.logits(grid).flatten(1)
    probabilities = logits.sigmoid()
    delta = torch.cat((torch.zeros_like(a[:1]),da.cumsum(0)))
    excursion = delta.amax(0)-delta.amin(0)
    saturation = ((probabilities<.01)|(probabilities>.99)).float().mean(0)
    spectral,acf,psd,region_acf,counts = spectra(x.flatten(1),region_gpu)
    data = dict(h_rms=rms,h_step=step,gradient=gradient,cell_pr=pr,
      logit_mean=logits.mean(0),logit_sd=logits.std(0,unbiased=False),saturation=saturation,
      h_saturation=(x.abs()>3.8).float().mean((0,2)),
      angle_rms=da.square().mean(0).sqrt(),angle_abs=da.abs().mean(0),
      angle_signed=da.mean(0),angle_net_turns=delta[-1]/(2*np.pi),angle_excursion=excursion,
      angle_mean_cos=a.cos().mean(0),angle_mean_sin=a.sin().mean(0),spectral=spectral,
      acf=acf,regional_spectra=psd,regional_acf=region_acf,valid_counts=counts)
    for k,v in data.items():
      arrays.setdefault(k,[]).append(v.cpu().numpy())
    summary = {}
    for i,name in enumerate(REGIONS):
      take = region_gpu==i
      active = eigen_sum[take]>16e-10
      estimate = data["cell_pr"][take][active]
      summary[name] = dict(
        h_rms=float(rms[take].mean()),h_step=float(step[take].mean()),
        gradient=float(gradient[take].mean()),cell_pr=float(estimate.mean()) if active.any() else None,
        logit_sd=float(data["logit_sd"][take].mean()),saturation=float(saturation[take].mean()),
        h_saturation=float(data["h_saturation"][take].mean()),
        angle_rms=float(da[:,take].square().mean().sqrt()),
        angle_signed=float(da[:,take].mean()),angle_abs=float(da[:,take].abs().mean()),
        angle_spatial_R=float(torch.complex(a[:,take].cos(),a[:,take].sin()).mean(1).abs().mean()),
        angle_max_excursion=float(excursion[take].max()),
        rotating_fraction=float((delta[-1,take].abs()>=2*np.pi).float().mean()))
    per_start.append(summary)
    if j==0:
      stride = 1 if end-start<512 else 16
      z = center[::stride].flatten(1).double()
      v,axes = torch.linalg.eigh(z@z.T)
      v = v.flip(0).clamp_min(0)
      fraction = v/v.sum().clamp_min(1e-30)
      projection = axes[:,-3:].flip(1)*v[:3].sqrt()
      grid_pr = float(1/fraction.square().sum()) if v.sum()>0 else 0.
      np.savez_compressed(run/f"example_{start}_{end}.npz",
        h=x[::stride].cpu().numpy(),theta=a[::stride].cpu().numpy(),
        times=np.arange(start,end+1,stride),pca=projection.cpu().numpy(),
        variance_fraction=fraction.cpu().numpy(),grid_pr=grid_pr)
  arrays = {key:np.stack(value) for key,value in arrays.items()}
  score = records.permute(1,0,2).cpu().numpy()
  exact = score[...,0]==0
  per_region = {name:{key:float(np.mean([item[name][key] for item in per_start if item[name][key] is not None]))
                if any(item[name][key] is not None for item in per_start) else None
                for key in per_start[0][name]} for name in REGIONS}
  report = dict(start=start,end=end,samples=4,seed=SEED,checkpoint=weights.name,
    morphology_exact_through_window=int(exact[:,start:end+1].all(1).sum()),
    morphology_exact_end=int(exact[:,-1].sum()),regions=per_region,individual=per_start,
    whole_grid_example_pr=grid_pr,acf_lags=LAGS,nfft=4096)
  if cfg["variant"]!="A":
    assert np.count_nonzero(arrays["angle_rms"])==0
  np.savez_compressed(run/f"dynamics_{start}_{end}.npz",**arrays,regions=region,distance=distance,
                      errors=score[...,0].astype(np.int16),soft_iou=score[...,1],pos=pos.cpu().numpy())
  write_json(run/f"dynamics_{start}_{end}.json",report)
  print(run.name,f"dynamics {start}..{end}",per_region,flush=True)


if __name__=="__main__":
  torch.set_num_threads(2)
  p = argparse.ArgumentParser()
  p.add_argument("run",type=Path)
  p.add_argument("--start",type=int,default=256)
  p.add_argument("--end",type=int,default=512)
  a = p.parse_args()
  analyze(a.run,a.start,a.end)
