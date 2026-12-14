"""Collect 16D data from the unchanged archived checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from core import N, Rollout, geometry, move
from measure import angle_maps, per_organism, LAGS, COUPLING_LAGS, RECURRENCE, NFFT, FLOOR
from model import SIZE, SteerableNCA, initial, angular_difference
from targets import offsets, targets


SHA = "b2cc7d69e91983963ca7c90e44b6cb3b0e2ce3881b82b3c79838d06fb7a68a59"
SEED = 95740
REGIONS = ("F","Rand","Umgebung","Fern")
LINES = ("Oberer Balken","Mittlerer Balken","Schaft","Rand","Fernreihe")
ACTIVITY = ("variability","parallel_var","orthogonal_var","step","parallel_step","orthogonal_step",
            "norm","drift","logit_mean","logit_sd","sigmoid_sd")
SPECTRAL = ("detrended_sd","frequency","peak_fraction","bandwidth","harmonic2","harmonic3",
            "background_frequency_fraction","active","resolved")


def write_json(path, data):
  temporary = path.with_suffix(".tmp")
  temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
  temporary.replace(path)


def sites():
  return (
    np.ravel_multi_index((np.repeat(20,8),np.arange(-4,4)%24),(24,24)),
    np.ravel_multi_index((np.repeat(23,6),np.arange(-4,2)%24),(24,24)),
    np.ravel_multi_index((np.arange(-4,4)%24,np.repeat(20,8)),(24,24)),
    np.ravel_multi_index((np.repeat(19,8),np.arange(-4,4)%24),(24,24)),
    np.ravel_multi_index((np.repeat(10,8),np.arange(7,15)),(24,24)),
  )


@torch.inference_mode()
def run(args):
  torch.set_num_threads(2)
  device = args.device
  checkpoint = Path(__file__).with_name("phase_b.pt")
  if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=SHA:
    raise RuntimeError("Wrong checkpoint hash")
  model = SteerableNCA().to(device).eval().requires_grad_(False)
  model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
  distance,_,_,_,_ = geometry()
  mask = np.select((distance==0,distance==1,distance<8),(0,1,2),default=3)
  region_id = torch.as_tensor(mask,device=device)
  line_data = np.stack([np.pad(line,(0,8-len(line)),constant_values=-1) for line in sites()])
  lines = [torch.as_tensor(line,device=device) for line in sites()]
  rng = torch.Generator(device=device).manual_seed(SEED)
  coordinate = offsets(device)
  raw_w = model.readout.weight[0]
  w = raw_w/raw_w.norm()
  weights = torch.cat((raw_w,model.readout.bias))
  args.output.mkdir(parents=True,exist_ok=False)
  write_json(args.output/"config.json",{
    **vars(args),"output":str(args.output),"checkpoint_sha256":SHA,"seed":SEED,
    "torch":str(torch.__version__),"regions":REGIONS,"lines":LINES,"activity":ACTIVITY,
    "spectral_metrics":SPECTRAL,"lags":LAGS,"coupling_lags":COUPLING_LAGS,
    "recurrence_lags":RECURRENCE,"spectral_floor":FLOOR,"nfft":NFFT,
  })
  np.savez_compressed(args.output/"geometry.npz",distance=distance,region=mask,lines=line_data,
                      readout=weights.cpu().numpy())
  start = time.monotonic()
  eligible_ids = []
  for begin in range(0,args.samples,args.batch):
    n = min(args.batch,args.samples-begin)
    h,theta,pos = initial(n,device,"fixed",rng)
    target = targets(pos,coordinate,1)[:,0].bool()
    runner = Rollout(model,n,device,args.capture)
    # Store only one complete batch of matured states at any time.
    runner.h.copy_(h)
    runner.theta.copy_(theta)
    runner.target.copy_(target)
    pre_steps = args.early
    hist = h.new_empty(args.steps-pre_steps+1,n,N,16)
    angles = h.new_empty(args.steps-pre_steps+1,n,N)
    scores = h.new_empty(args.steps+1,n,2)
    scores[0] = runner.metrics()
    for t in range(1,args.steps+1):
      if runner.graph is None:
        runner.tick()
      else:
        runner.graph.replay()
      scores[t] = runner.measurement
      if t>=pre_steps:
        hist[t-pre_steps] = runner.h.flatten(1,2)
        angles[t-pre_steps] = runner.theta.flatten(1)
    position = pos.cpu().numpy()
    score = scores.transpose(0,1).cpu().numpy()
    errors = score[...,0].astype(np.int16)
    exact = errors==0
    first = np.where(exact.any(1),exact.argmax(1),-1)
    eligible = (first>=0)&(~((~exact)&(np.arange(args.steps+1)[None]>=first[:,None])).any(1))
    indices = move(np.broadcast_to(np.arange(N),(n,N)),position)
    outputs = {}
    lines_len = [len(line) for line in lines]
    for j in np.flatnonzero(eligible):
      h = hist[:,j,indices[j]].contiguous()
      theta = angles[:,j,indices[j]].contiguous()
      if begin+j<args.examples:
        np.savez_compressed(args.output/f"example_{begin+j:03}.npz",
                            h=h.cpu().numpy(),theta=theta.cpu().numpy(),start=pre_steps,
                            source=begin+j,pos=position[j])
      mature = args.mature-pre_steps
      hh, aa = h[mature:],theta[mature:]
      data = per_organism(hh,aa,w,weights,region_id,h[:mature+1],lines)
      data["angles"],data["angle_edges"] = angle_maps(aa,region_id)
      speed = angular_difference(aa[1:],aa[:-1])
      east,west = hh[:,torch.as_tensor(np.roll(np.arange(N).reshape(SIZE,SIZE),-1,axis=1).ravel(),device=device)], \
                  hh[:,torch.as_tensor(np.roll(np.arange(N).reshape(SIZE,SIZE),1,axis=1).ravel(),device=device)]
      north,south = hh[:,torch.as_tensor(np.roll(np.arange(N).reshape(SIZE,SIZE),1,axis=0).ravel(),device=device)], \
                    hh[:,torch.as_tensor(np.roll(np.arange(N).reshape(SIZE,SIZE),-1,axis=0).ravel(),device=device)]
      gx,gy = (east-west)/2,(north-south)/2
      lap = .25*((east+west)+(north+south))-hh
      data["correlates"] = torch.stack((speed.mean(0),speed.abs().mean(0),
                                        ((gx.square()+gy.square()).mean(2).sqrt()).mean(0),
                                        (lap.square().mean(2).sqrt()).mean(0)),dim=1)
      for key,val in data.items():
        if key=="pca_cell":
          array = np.linalg.eigvalsh(val.cpu().numpy())[...,::-1].clip(min=0)
        elif key=="coupling":
          array = torch.where(val[...,1]>0,val[...,0],2).cpu().numpy().astype(np.float16)
        elif key=="acf":
          array = val.cpu().numpy().astype(np.float16)
        else:
          array = val.cpu().numpy()
        outputs.setdefault(key,[]).append(array)
      eligible_ids.append(int(begin+j))
      del east,west,north,south,gx,gy,lap,data
    archive = {key:np.stack(values) for key,values in outputs.items()}
    np.savez_compressed(args.output/f"stats_{begin:03}.npz",**archive,
                        id=np.arange(begin,begin+n),pos=position,eligible=eligible,first=first,
                        errors=errors,soft_iou=score[...,1],lines_len=lines_len)
    del hist,angles,scores,runner
    print(f"{begin+n}/{args.samples}; eligible {len(eligible_ids)}; {time.monotonic()-start:.1f}s",flush=True)
  write_json(args.output/"cohort.json",{"eligible":eligible_ids,"excluded":sorted(set(range(args.samples))-set(eligible_ids))})
  (args.output/"completed").touch()


if __name__=="__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output",type=Path)
  parser.add_argument("--device",default="cuda")
  parser.add_argument("--samples",type=int,default=256)
  parser.add_argument("--batch",type=int,default=8)
  parser.add_argument("--examples",type=int,default=2)
  parser.add_argument("--steps",type=int,default=4096)
  parser.add_argument("--early",type=int,default=256)
  parser.add_argument("--mature",type=int,default=1024)
  parser.add_argument("--capture",action="store_true")
  a = parser.parse_args()
  if not 0<a.early<a.mature<=a.steps-40 or min(a.samples,a.batch)<1 or a.capture and a.device!="cuda":
    parser.error("Invalid counts, device, or analysis windows")
  run(a)
