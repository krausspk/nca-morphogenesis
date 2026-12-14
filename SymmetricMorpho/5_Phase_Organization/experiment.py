"""Run the phase survey and paired local phase perturbations without training."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from analysis import DWELL, METRICS, TOLERANCE, first_failure, intervention_summary, paired_angles, phase_maps
from core import N, SQUARES, Rollout, geometry, move
from model import SIZE, TAU, SteerableNCA, initial
from targets import offsets, targets


SHA = "9f1a45a1cd764ba993639db087adc08d2e87638f5cc95f50d4dec6bcbeb5844f"
SEED = 55740
PATCH_SEED = 55741
REGIONS = ("far", "rim", "random")


def save(path, obj):
  partial = path.with_suffix(".tmp")
  partial.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")
  partial.replace(path)


def choose_patches(samples, near, far, candidates):
  rng = np.random.default_rng(PATCH_SEED)
  random = np.stack([rng.choice(candidates,2,replace=False) for _ in range(samples)])
  return {
    "far": np.repeat(SQUARES[far][None],samples,axis=0),
    "rim": np.repeat(SQUARES[near][None],samples,axis=0),
    "random": SQUARES[random],
  }


@torch.no_grad()
def run(args):
  device = args.device
  torch.set_num_threads(2)
  root = Path(__file__).resolve().parent
  checkpoint = root / "phase_b.pt"
  if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != SHA:
    raise RuntimeError("Unexpected model checkpoint")
  model = SteerableNCA().to(device).eval().requires_grad_(False)
  model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
  coordinates = offsets(device)
  rng = torch.Generator(device=device).manual_seed(SEED)
  distance, regions, near, far, candidates = geometry()
  reference = int(distance.argmax())
  patches = choose_patches(args.samples,near,far,candidates)
  args.output.mkdir(parents=True,exist_ok=False)
  save(args.output/"config.json", {
    **vars(args), "output": str(args.output), "seed": SEED, "patch_seed": PATCH_SEED,
    "checkpoint_sha256": SHA, "reference_seed_relative": reference, "far_min_j_distance": 8,
    "random_min_j_distance": 4, "tolerance_radian": TOLERANCE, "dwell": DWELL,
    "torch": str(torch.__version__), "numpy": np.__version__, "metric_columns": METRICS,
  })
  if args.capture:
    test_rng = torch.Generator(device=device).manual_seed(55710)
    h,a,pos = initial(2,device,"fixed",test_rng)
    target = targets(pos,coordinates,1)[:,0].bool()
    plain = Rollout(model,2,device,False).record(h,a,target,8)
    graph = Rollout(model,2,device,True).record(h,a,target,8)
    for x,y in zip(plain[:2],graph[:2]):
      torch.testing.assert_close(x,y)
  accumulated = {}
  events = {}
  radial = {}
  anchors = []
  saved_examples = {}
  started = time.monotonic()

  def collect(name,array):
    accumulated.setdefault(name,[]).append(array)

  def store_condition(name, scores, metrics, shell, counts, field, ids, actual, example_position):
    e = scores[...,0].T.cpu().numpy().astype(np.int16)
    q = scores[...,1].T.cpu().numpy()
    events.setdefault(name,[]).append((e,q,metrics,ids,actual))
    if name not in radial:
      radial[name] = (np.zeros((args.follow+1,SIZE+1)),np.zeros(SIZE+1,dtype=np.int32))
    a,b = radial[name]
    a[:,:len(counts)] += shell
    b[:len(counts)] += counts
    if field is not None:
      saved_examples[name] = (field, int(ids[0]), int(example_position), actual[0])

  for start in range(0,args.samples,args.batch):
    ids = np.arange(start,min(start+args.batch,args.samples))
    n = len(ids)
    h,theta,pos = initial(n,device,"fixed",rng)
    target = targets(pos,coordinates,1)[:,0].bool()
    position = pos.cpu().numpy()
    aligned = torch.as_tensor(move(np.broadcast_to(np.arange(N),(n,N)),position),device=device)
    rollout = Rollout(model,n,device,args.capture)
    angles,scores,anchor = rollout.record(h,theta,target,args.steps,args.anchor)
    maps, population = phase_maps(angles[args.window:],aligned,reference,regions)
    for key,array in maps.items():
      collect(key,array.cpu().numpy().reshape(n,SIZE,SIZE))
    for region,values in population.items():
      for key,array in values.items():
        collect(f"{region}.{key}",array.cpu().numpy())
    errors = scores[...,0].T.cpu().numpy().astype(np.int16)
    quality = scores[...,1].T.cpu().numpy()
    first = np.where((errors==0).any(1),(errors==0).argmax(1),-1)
    observed = np.arange(args.anchor+1)[None]>=first[:,None]
    eligible = (first>=0)&(first<=args.anchor)&~((errors[:,:args.anchor+1]>0)&observed).any(1)
    for key,array in (("errors",errors),("soft_iou",quality),("pos",position),
                      ("first_exact",first),("eligible",eligible)):
      collect(key,array)
    anchors.append((anchor[0].cpu().numpy(),anchor[1].cpu().numpy()))
    if eligible.any():
      k = np.flatnonzero(eligible)
      eligible_ids = ids[k]
      h,a = anchor[0][k],anchor[1][k]
      truth = target[k]
      ctrl = angles[args.anchor:args.anchor+args.follow+1,k].contiguous()
      ctrl_scores = scores[args.anchor:args.anchor+args.follow+1,k].contiguous()
      if len(k) != n:
        # The matched reference then uses the same batch shape as the intervention.
        rollout = Rollout(model,len(k),device,args.capture)
        ctrl,ctrl_scores,_ = rollout.record(h,a,truth,args.follow)
      del angles
      example_positions = position[k]
      dist = np.empty((len(k),N),dtype=np.int16)
      dist[np.arange(len(k))[:,None],aligned[k].cpu().numpy()] = distance
      for region in REGIONS:
        for repeat in range(2):
          actual = move(patches[region][eligible_ids,repeat],example_positions)
          chosen = torch.as_tensor(actual,device=device)
          sham = a.clone().flatten(1)
          sham.scatter_(1,chosen,(sham.gather(1,chosen)+0).remainder(TAU))
          torch.testing.assert_close(sham.reshape_as(a),a,atol=0,rtol=0)
          if region == "far" and repeat == 0:
            trace,sham_scores,_ = rollout.record(h,sham.reshape_as(a),truth,args.follow)
            torch.testing.assert_close(trace,ctrl,atol=0,rtol=0)
            torch.testing.assert_close(sham_scores,ctrl_scores,atol=0,rtol=0)
            del trace,sham_scores
          for degrees in (90,180):
            local = a.clone().flatten(1)
            local.scatter_(1,chosen,(local.gather(1,chosen)+degrees*np.pi/180).remainder(TAU))
            trace,scores_case,_ = rollout.record(h,local.reshape_as(a),truth,args.follow)
            tag = f"{region}_{repeat+1}_{degrees}"
            assert torch.equal(scores_case[0],ctrl_scores[0])
            values,shell,counts,field = paired_angles(trace,ctrl,actual,dist,tag not in saved_examples)
            store_condition(tag,scores_case,values,shell,counts,field,eligible_ids,actual,example_positions[0])
            del trace,scores_case
    else:
      del angles
    print(f"{ids[-1]+1}/{args.samples} paired starts complete, {time.monotonic()-started:.1f}s",flush=True)

  combined = {key: np.concatenate(parts) for key,parts in accumulated.items()}
  np.savez_compressed(args.output/"control.npz",**combined,
                      j_distance=distance.reshape(SIZE,SIZE),reference=np.array(reference))
  np.savez_compressed(args.output/"anchors.npz",h=np.concatenate([a[0] for a in anchors]),
                      theta=np.concatenate([a[1] for a in anchors]),pos=combined["pos"],
                      eligible=combined["eligible"])
  np.savez_compressed(args.output/"relative_patches.npz",**patches)
  error = combined["errors"]
  first = combined["first_exact"]
  late = np.arange(args.steps+1)[None]>=first[:,None]
  primary = combined["eligible"]
  summary = {
    "eligible": int(primary.sum()), "ineligible_ids": np.flatnonzero(~primary).tolist(),
    "control_since_formation": int(((first>=0)&~((error>0)&late).any(1)).sum()),
    "control_exact_end": int((error[:,-1]==0).sum()), "conditions": {},
    "regional_means": {key: float(val.mean()) for key,val in combined.items() if "." in key},
  }
  for tag, parts in events.items():
    e,q,values,ids,actual = map(np.concatenate,zip(*parts))
    report,fail,recovery,absolute = intervention_summary(e,q,values)
    shell,counts = radial[tag]
    field,which,pos,patch = saved_examples[tag]
    np.savez_compressed(args.output/f"{tag}.npz",errors=e,soft_iou=q,values=values,
                        radial=shell/counts.clip(min=1),radial_count=counts,
                        ids=ids,indices=actual,first_error=fail,first_relative=recovery,
                        first_absolute=absolute,example_field=field,example_id=which,
                        example_pos=pos,example_patch=patch)
    summary["conditions"][tag] = report
  save(args.output/"results.json",summary)
  (args.output/"completed").touch()
  print(f"Finished in {time.monotonic()-started:.1f}s",flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output",type=Path)
  parser.add_argument("--device",default="cuda")
  parser.add_argument("--capture",action="store_true")
  parser.add_argument("--samples",type=int,default=256)
  parser.add_argument("--batch",type=int,default=32)
  parser.add_argument("--steps",type=int,default=4096)
  parser.add_argument("--anchor",type=int,default=512)
  parser.add_argument("--window",type=int,default=1024)
  parser.add_argument("--follow",type=int,default=2048)
  args = parser.parse_args()
  if min(args.samples,args.batch,args.follow)<1 or not 0<=args.window<args.steps or \
      not 0<=args.anchor<args.steps or args.anchor+args.follow>args.steps:
    parser.error("invalid counts or time windows")
  if args.capture and args.device!="cuda":
    parser.error("capture requires CUDA")
  run(args)
