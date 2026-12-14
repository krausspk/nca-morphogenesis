"""Compact joint dynamics on four organisms, one per prescribed orientation."""

import argparse
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from core import N, DISTANCE, NEIGHBORS, Rollout, move
from measure import coupling, LAGS
from model import SteerableNCA, TAU, angular_difference
from protocol import draw, prescribed, canonical_indices
from targets import targets, offsets
from train import write_json


SEED = 135744
REGIONS = ("Figur","Rand","Umgebung","Fern")


@torch.inference_mode()
def analyze(run,start=256,end=512):
  started = time.perf_counter()
  if start>=end:
    raise ValueError("The dynamics window must contain multiple time points")
  cfg = json.loads((run/"config.json").read_text())
  model = SteerableNCA().cuda().eval().requires_grad_(False)
  weights = run/"best.pt"
  model.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True))
  coords = offsets("cuda")
  target0 = targets(torch.tensor([0],device="cuda"),coords,1).cpu().numpy().reshape(N).astype(bool)
  distance = DISTANCE[:,target0].min(1)
  region = np.select((distance==0,distance==1,distance<8),(0,1,2),default=3)
  region_gpu = torch.as_tensor(region,device="cuda")
  rng = torch.Generator(device="cuda").manual_seed(SEED)
  arng = torch.Generator(device="cuda").manual_seed(SEED+2000000)
  h,a,pos,pose = draw(4,"cuda",rng,arng,balanced=True)
  target = prescribed(pos,pose,coords).bool()
  increment_slot = [None]
  def capture_increment(module,args,out):
    increment_slot[0] = .2*out[...,16].tanh()
  hook = model.update.register_forward_hook(capture_increment)
  worker = Rollout(model,4,"cuda",True)
  worker.h.copy_(h)
  worker.theta.copy_(a)
  worker.target.copy_(target)
  ids = canonical_indices(pos.cpu().numpy(),pose.cpu().numpy())
  selected = np.concatenate([np.flatnonzero(region==i)[:8 if i==0 else 4] for i in range(4)])
  trace_index = torch.as_tensor(ids[:,selected],device="cuda")
  trace_h = h.new_empty(end+1,4,len(selected),16)
  trace_theta = h.new_empty(end+1,4,len(selected))

  def record_trace(t):
    trace_h[t] = worker.h.reshape(4,N,16).gather(1,trace_index[:,:,None].expand(-1,-1,16))
    trace_theta[t] = (worker.theta.flatten(1).gather(1,trace_index)-pose[:,None]*TAU/4).remainder(TAU)

  record_trace(0)
  states = h.new_empty(end-start+1,4,N,16)
  angles = h.new_empty(end-start+1,4,N)
  raw_steps = h.new_empty(end-start,4,N)
  records = h.new_empty(end+1,4,2)
  records[0] = worker.metrics()
  if start==0:
    states[0] = h.flatten(1,2)
    angles[0] = a.flatten(1)
  for t in range(1,end+1):
    worker.graph.replay()
    record_trace(t)
    records[t] = worker.measurement
    if t>=start:
      states[t-start] = worker.h.flatten(1,2)
      angles[t-start] = worker.theta.flatten(1)
    if t>start:
      raw_steps[t-start-1] = increment_slot[0].flatten(1)
  arrays,per_start = {},[]
  for j in range(4):
    x = states[:,j,ids[j]].contiguous()
    a = (angles[:,j,ids[j]]-pose[j]*TAU/4).remainder(TAU).contiguous()
    center = x-x[:1]
    center = center-center.mean(0)
    d = x[1:]-x[:-1]
    da = angular_difference(a[1:],a[:-1])
    actual_increment = raw_steps[:,j,ids[j]].contiguous()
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
    nfft = 2**(len(x)-1).bit_length()
    subset = x[:,selected]
    trend = subset-subset[:1]
    trend -= trend.mean(0)
    taper_time = torch.linspace(-1,1,len(x),device="cuda")
    trend -= (trend*taper_time[:,None,None]).mean(0)/taper_time.square().mean()*taper_time[:,None,None]
    window = torch.hann_window(len(x),periodic=False,device="cuda")
    spectral = torch.fft.rfft(trend*window[:,None,None],n=nfft,dim=0).abs().square()
    spectral = spectral/(nfft*window.square().sum())
    spectral[1:-1] *= 2
    scale = trend.square().mean(0)
    valid = scale>=1e-10
    acf = []
    use_lags = [lag for lag in LAGS if lag<=len(x)//4]
    for lag in use_lags:
      cov = (trend[lag:]*trend[:-lag]).mean(0)
      acf.append(torch.where(valid,cov/scale.clamp_min(1e-30),0))
    acf = torch.stack(acf)
    theta_signal = a.sin()-a.sin().mean(0)
    theta_power = torch.fft.rfft(theta_signal*window[:,None],n=nfft,dim=0).abs().square()
    theta_power[0] = 0
    peak = theta_power.argmax(0)
    angle_frequency = peak/nfft
    resolved = (theta_signal.std(0)>=.01)&(angle_frequency>=2/(len(x)-1))
    theta_frequency = torch.where(resolved,angle_frequency,0)
    _,axes = torch.linalg.eigh(covariance)
    local_pc = torch.einsum("tni,nij->tnj",center,axes[:,:,-1:])
    association = coupling(torch.cat((x,local_pc),dim=2),a)
    cosine,sine = a.cos(),a.sin()
    phasor = torch.complex(cosine,sine)
    adjacent = torch.as_tensor(NEIGHBORS,device="cuda")
    neighbor_phase = phasor[:,adjacent]*phasor[:,:,None].transpose(1,2).conj()
    locks = neighbor_phase.mean(0).abs()
    neighbor_cos = neighbor_phase.real.mean((0,1))
    travel = da.abs().sum(0)
    anchor_angles = a[1:] if start==0 else a
    anchor_cost = (1-anchor_angles.cos()).mean(0)
    anchor_error = torch.atan2(anchor_angles.sin(),anchor_angles.cos()).abs().mean(0)
    concentration = torch.complex(anchor_angles.cos(),anchor_angles.sin()).mean(0).abs()
    data = dict(h_rms=rms,h_step=step,gradient=gradient,cell_pr=pr,
      logit_mean=logits.mean(0),logit_sd=logits.std(0,unbiased=False),saturation=saturation,
      h_saturation=(x.abs()>3.8).float().mean((0,2)),
      angle_rms=actual_increment.square().mean(0).sqrt(),angle_abs=actual_increment.abs().mean(0),
      angle_signed=actual_increment.mean(0),angle_net_turns=delta[-1]/(2*np.pi),angle_excursion=excursion,
      cumulative_angle_travel=travel,anchor_cost=anchor_cost,anchor_abs_error=anchor_error,
      temporal_angle_R=concentration,
      angle_mean_cos=cosine.mean(0),angle_mean_sin=sine.mean(0),spectral=spectral,
      acf=acf,selected_active=valid,theta_frequency=theta_frequency,
      channel_rms=center.square().mean(0).sqrt(),channel_step=d.square().mean(0).sqrt(),
      coupling=association,local_lock=locks.mean(0),neighbor_cos=neighbor_cos)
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
        angle_rms=float(actual_increment[:,take].square().mean().sqrt()),
        angle_signed=float(actual_increment[:,take].mean()),angle_abs=float(actual_increment[:,take].abs().mean()),
        angle_spatial_R=float(torch.complex(a[:,take].cos(),a[:,take].sin()).mean(1).abs().mean()),
        angle_max_excursion=float(excursion[take].max()),
        rotating_fraction=float((delta[-1,take].abs()>=2*np.pi).float().mean()))
      summary[name].update(anchor_cost=float(anchor_cost[take].mean()),
        anchor_abs_error=float(anchor_error[take].mean()),temporal_angle_R=float(concentration[take].mean()),
        cumulative_angle_travel=float(travel[take].mean()),
        mean_net_turns=float((delta[-1,take]/(2*np.pi)).mean()),
        positive_rotating_fraction=float((delta[-1,take]>=2*np.pi).float().mean()),
        negative_rotating_fraction=float((delta[-1,take]<=-2*np.pi).float().mean()))
      frequencies = theta_frequency[take]
      keep = frequencies>0
      summary[name]["resolved_angle_period"] = float((1/frequencies[keep]).median()) if keep.any() else None
      summary[name]["local_lock"] = float(locks[:,take].mean())
      summary[name]["neighbor_cos"] = float(neighbor_cos[take].mean())
      assoc = association[take]
      valid_assoc = assoc[...,1].sum(0)
      corr = (assoc[...,0].abs()*assoc[...,1]).sum(0)
      summary[name]["mean_abs_channel_angle_correlations"] = (corr/valid_assoc.clamp_min(1)).cpu().numpy().tolist()
      summary[name]["valid_channel_angle_counts"] = valid_assoc.cpu().numpy().astype(int).tolist()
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
  scalar_keys = [key for key in per_start[0]["Figur"] if key not in
                 ("mean_abs_channel_angle_correlations","valid_channel_angle_counts")]
  per_region = {name:{key:float(np.mean([item[name][key] for item in per_start if item[name][key] is not None]))
                if any(item[name][key] is not None for item in per_start) else None
                for key in scalar_keys} for name in REGIONS}
  report = dict(start=start,end=end,samples=4,seed=SEED,checkpoint=weights.name,
    checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
    morphology_exact_through_window=int(exact[:,start:end+1].all(1).sum()),
    morphology_exact_end=int(exact[:,-1].sum()),regions=per_region,individual=per_start,
    whole_grid_example_pr=grid_pr,acf_lags=use_lags,nfft=nfft,
    elapsed_seconds=time.perf_counter()-started,canonicalized=True,phi_degrees=(pose*90).cpu().tolist(),
    canonicalization="Seed translated to origin, initial quarter-turn undone, phi subtracted from theta.")
  np.savez_compressed(run/f"dynamics_{start}_{end}.npz",**arrays,regions=region,distance=distance,
                      errors=score[...,0].astype(np.int16),soft_iou=score[...,1],pos=pos.cpu().numpy(),
                      pose=pose.cpu().numpy(),selected_sites=selected)
  np.savez_compressed(run/f"traces_{start}_{end}.npz",h=trace_h.cpu().numpy(),
    theta=trace_theta.cpu().numpy(),times=np.arange(end+1),sites=selected,
    pos=pos.cpu().numpy(),pose=pose.cpu().numpy(),errors=score[...,0].astype(np.int16))
  write_json(run/f"dynamics_{start}_{end}.json",report)
  hook.remove()
  print(run.name,f"dynamics {start}..{end}",per_region,flush=True)


if __name__=="__main__":
  torch.set_num_threads(2)
  p = argparse.ArgumentParser()
  p.add_argument("run",type=Path)
  p.add_argument("--start",type=int,default=256)
  p.add_argument("--end",type=int,default=512)
  a = p.parse_args()
  analyze(a.run,a.start,a.end)
