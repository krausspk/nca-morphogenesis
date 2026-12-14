"""Measure direction-vector dynamics on independent seeded F trajectories."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import SIZE, TAU, SteerableNCA, angular_difference, initial
from stability_evaluate import assess
from targets import INK, offsets, targets


TEST_SEED = 85940
VALIDATION_SEED = 85830


def model_from(path, device):
  model = SteerableNCA().to(device).eval()
  model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
  return model


def geometry():
  xy = np.indices((SIZE, SIZE)).reshape(2,-1).T
  mask = targets(torch.tensor([0]),offsets("cpu"),1).numpy().reshape(-1).astype(bool)
  delta = np.abs(xy[:,None]-xy[mask][None])
  d = np.minimum(delta,SIZE-delta).sum(axis=2).min(axis=1)
  return xy,d


@torch.inference_mode()
def diagnose(model, path, out, device, samples, steps, window):
  xy,distance = geometry()
  rng = torch.Generator(device=device).manual_seed(TEST_SEED)
  coordinate = offsets(device)
  measurements = {}
  example_saved = False
  for start in range(0,samples,16):
    h,a,pos = initial(min(16,samples-start),device,"fixed",rng)
    truth = targets(pos,coordinate,1)[:,0].bool()
    base = (xy[None]+xy[pos.cpu().numpy(),None])%SIZE
    mapping = torch.as_tensor(base[:,:,0]*SIZE+base[:,:,1],device=device)
    p_trace, a_trace, errors, soft = [],[],[],[]
    for t in range(steps+1):
      p = model.logits(h).sigmoid()
      errors.append(((p>=0.5)!=truth).sum((1,2)))
      soft.append((p*truth).sum((1,2))/(INK+(p*~truth).sum((1,2))))
      if t>=window:
        a_trace.append(a.flatten(1).gather(1,mapping))
      if not example_saved and t in (32,48,64,128,256,512,1024,2048,4096):
        p_trace.append(p.flatten(1).gather(1,mapping).cpu().numpy())
      if t<steps:
        h,a = model.step(h,a)
    e = torch.stack(errors,dim=1).cpu().numpy().astype(np.int16)
    a = torch.stack(a_trace,dim=1)
    diff = angular_difference(a[:,1:],a[:,:-1])
    unwrap = torch.cat((torch.zeros_like(a[:,:1]),diff.cumsum(1)),dim=1)/TAU
    sin = a.sin()
    signal = sin-sin.mean(1,keepdim=True)
    power = torch.fft.rfft(signal*torch.hann_window(a.shape[1],device=device)[None,:,None],dim=1).abs().square()
    power[:,0] = 0
    peak = power.argmax(1)
    bins = torch.arange(power.shape[1],device=device)[None,:,None]
    concentration = (power*((bins-peak[:,None]).abs()<=1)).sum(1)/power.sum(1).clamp_min(1e-20)
    resolved = (peak>=3)&(sin.std(1,unbiased=False)>=0.01)&(concentration>=0.15)
    period = torch.where(resolved,a.shape[1]/peak.clamp_min(1),0)
    far = torch.as_tensor(distance>=8,device=device)
    phase_c = a[:,:,far].cos().mean(2)
    phase_s = a[:,:,far].sin().mean(2)
    coherence = (phase_c.square()+phase_s.square()).sqrt().mean(1)
    values = dict(errors=e,soft_iou=torch.stack(soft,1).cpu().numpy(),
                  net_turns=unwrap[:,-1].cpu().numpy(),
                  excursion=(unwrap.amax(1)-unwrap.amin(1)).cpu().numpy(),
                  speed=diff.mean(1).cpu().numpy(),period=period.cpu().numpy(),
                  peak_fraction=concentration.cpu().numpy(),coherence=coherence.cpu().numpy())
    for k,v in values.items():
      measurements.setdefault(k,[]).append(v)
    suitable = np.flatnonzero((e[:,window:]==0).all(1))
    if not example_saved and (len(suitable) or start==0):
      row = int(suitable[0]) if len(suitable) else 0
      example_saved = bool(len(suitable))
      np.savez_compressed(out/"example.npz",theta=a[row].cpu().numpy(),window=window,
                          visible=np.asarray(p_trace)[:,row],source=start+row,
                          picture_times=[t for t in (32,48,64,128,256,512,1024,2048,4096) if t<=steps])
  data = {key:np.concatenate(parts) for key,parts in measurements.items()}
  e = data["errors"]
  exact = e==0
  first = np.where(exact.any(1),exact.argmax(1),-1)
  ever = first>=0
  after = np.arange(steps+1)[None]>=first[:,None]
  retained = ever&~(after&~exact).any(1)
  eligible = exact[:,window:].all(1)
  data.update(eligible=eligible, distance=distance, first_exact=first)
  np.savez_compressed(out/"measurements.npz",**data)
  report = dict(samples=samples,steps=steps,window=window,seed=TEST_SEED,checkpoint=str(path),
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                ever_exact=int(ever.sum()),median_first=float(np.median(first[ever])) if ever.any() else None,
                exact_since_formation=int(retained.sum()),exact_whole_analysis_window=int(eligible.sum()),
                exact={str(t):int(exact[:,t].sum()) for t in (32,48,128,256,512,1024,2048,4096) if t<=steps},
                continuous_32={str(t):int(exact[:,32:t+1].all(1).sum())
                               for t in (48,128,256,512,1024,2048,4096) if t<=steps})
  mask = eligible if eligible.any() else np.ones(samples,dtype=bool)
  report["angle_cohort"] = "pixel_exact_entire_window" if eligible.any() else "all_starts_no_exact_window"
  report["background_resultant"] = float(data["coherence"][mask].mean())
  report["regions"] = {}
  for name,select in (("F",distance==0),("rim",distance==1),("mid",(distance>=2)&(distance<8)),
                      ("far",distance>=8)):
    net = data["net_turns"][mask][:,select]
    extent = data["excursion"][mask][:,select]
    period = data["period"][mask][:,select]
    rotating = np.abs(net)>=1
    report["regions"][name] = dict(
      cells=int(select.sum()),positive=float((net>=1).mean()),negative=float((net<=-1).mean()),
      starts_with_rotation=int(rotating.any(1).sum()),
      rotating_resolved_fraction=float((period[rotating]>0).mean()) if rotating.any() else None,
      median_rotation_speed=float(np.median(data["speed"][mask][:,select][rotating])) if rotating.any() else None,
      bounded_periodic_fraction=float(((extent<1)&(period>0)).mean()),
      period_median=float(np.median(period[period>0])) if (period>0).any() else None,
    )
  (out/"results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
  print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint",type=Path)
  parser.add_argument("output",type=Path)
  parser.add_argument("--device",default="cuda")
  parser.add_argument("--samples",type=int,default=256)
  parser.add_argument("--steps",type=int,default=4096)
  parser.add_argument("--window",type=int,default=1024)
  parser.add_argument("--validate",action="store_true")
  args = parser.parse_args()
  torch.set_num_threads(2)
  model = model_from(args.checkpoint,args.device)
  args.output.mkdir(parents=True,exist_ok=False)
  if args.validate:
    result = assess(model,offsets(args.device),64,VALIDATION_SEED,512)
    (args.output/"validation.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(result["times"]["512"],flush=True)
  else:
    if not 0<=args.window<args.steps:
      parser.error("window must precede the last step")
    diagnose(model,args.checkpoint,args.output,args.device,args.samples,args.steps,args.window)
