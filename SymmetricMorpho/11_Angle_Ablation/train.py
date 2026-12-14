"""Resumable, paired A/B/C training with no random operations in the CUDA graph."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from model import SteerableNCA, TAU, angular_difference, initial
from targets import offsets, targets, loss


SUPERVISION = (32,36,40,44,48)
SEEDS = (115720,115721)
VALIDATION_SEED = 115730
PILOT_SEED = 115731
ANGLE_OFFSET = 2000000
DATA_OFFSET = 1000000


def write_json(path,obj):
  temp = path.with_suffix(".tmp")
  temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
  temp.replace(path)


def save_torch(path,obj):
  temp = path.with_suffix(".tmp")
  torch.save(obj,temp)
  temp.replace(path)


def weight_hash(model):
  digest = hashlib.sha256()
  for v in model.state_dict().values():
    digest.update(v.detach().cpu().numpy().tobytes())
  return digest.hexdigest()


def draw(batch,device,variant,data_rng,angle_rng):
  h,theta,pos = initial(batch,device,"fixed",data_rng)
  if variant=="C":
    theta = torch.rand(theta.shape,device=device,generator=angle_rng)*TAU
  return h,theta,pos


def regions(target):
  rim = target.roll(1,1)|target.roll(-1,1)|target.roll(1,2)|target.roll(-1,2)
  return (target,rim&~target,~(rim|target))


class Trainer:
  def __init__(self,model,device="cuda",capture=True,batch=8):
    self.model = model
    self.coords = offsets(device)
    self.h = torch.zeros(batch,24,24,16,device=device)
    self.theta = torch.zeros(batch,24,24,device=device)
    self.target = torch.zeros_like(self.theta)
    self.optimizer = torch.optim.Adam(model.parameters(),lr=.001,capturable=device=="cuda",foreach=False)
    self.graph = None
    for p in model.parameters():
      p.grad = torch.zeros_like(p)
    if capture:
      weights = copy.deepcopy(model.state_dict())
      stream = torch.cuda.Stream()
      stream.wait_stream(torch.cuda.current_stream())
      with torch.cuda.stream(stream):
        for _ in range(3):
          self.body()
      torch.cuda.current_stream().wait_stream(stream)
      self.graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(self.graph):
        self.body()
      # Warmup and capture are setup only, and consume no training data.
      model.load_state_dict(weights)
      for state in self.optimizer.state.values():
        for value in state.values():
          value.zero_()
      self.optimizer.zero_grad(set_to_none=False)

  def body(self):
    self.optimizer.zero_grad(set_to_none=False)
    h,a = self.h,self.theta
    snapshots = []
    for t in range(1,49):
      h,a = self.model.step(h,a)
      if t in SUPERVISION:
        snapshots.append(self.model.logits(h))
    self.objective = loss(torch.stack(snapshots,dim=1),self.target[:,None])
    self.objective.backward()
    self.gradnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
    self.optimizer.step()

  def step(self,h,theta,target):
    self.h.copy_(h)
    self.theta.copy_(theta)
    self.target.copy_(target)
    if self.graph is None:
      self.body()
    else:
      self.graph.replay()

  def restore_optimizer(self,saved):
    if self.graph is None:
      self.optimizer.load_state_dict(saved)
      return
    for param,idx in zip(self.optimizer.param_groups[0]["params"],saved["param_groups"][0]["params"]):
      for key,value in saved["state"][idx].items():
        self.optimizer.state[param][key].copy_(value)


@torch.inference_mode()
def validate(model,n,seed=VALIDATION_SEED,device="cuda"):
  data_rng = torch.Generator(device=device).manual_seed(seed)
  angle_rng = torch.Generator(device=device).manual_seed(seed+ANGLE_OFFSET)
  coordinates = offsets(device)
  errors,ious,firsts,diagnostics = [],[],[],[]
  for begin in range(0,n,8):
    h,a,pos = draw(min(8,n-begin),device,model.variant,data_rng,angle_rng)
    target = targets(pos,coordinates,1)[:,0].bool()
    masks = regions(target)
    counts = torch.stack([mask.sum((1,2)) for mask in masks],dim=1)
    rms_h = h.new_zeros(len(h),3)
    rms_a = h.new_zeros(len(h),3)
    e,q = [],[]
    for t in range(49):
      p = model.logits(h).sigmoid()
      e.append(((p>=.5)!=target).sum((1,2)))
      q.append((p*target).sum((1,2))/(target.sum((1,2))+(p*~target).sum((1,2))))
      if t<48:
        hh,aa = model.step(h,a)
        if t>=31:
          dh = (hh-h).square().mean(3)
          da = angular_difference(aa,a).square()
          rms_h += torch.stack([(dh*mask).sum((1,2)) for mask in masks],dim=1)/counts
          rms_a += torch.stack([(da*mask).sum((1,2)) for mask in masks],dim=1)/counts
        h,a = hh,aa
    e,q = torch.stack(e,dim=1),torch.stack(q,dim=1)
    errors.append(e.cpu().numpy())
    ious.append(q.cpu().numpy())
    diagnostics.append(torch.stack(((rms_h/17).sqrt(),(rms_a/17).sqrt()),dim=-1).cpu().numpy())
  e,q = np.concatenate(errors),np.concatenate(ious)
  d = np.concatenate(diagnostics)
  exact = e==0
  form = exact[:,:49].any(1)
  return dict(samples=n,seed=seed,formed48=int(form.sum()),exact48=int(exact[:,-1].sum()),
    continuous32_48=int(exact[:,32:49].all(1).sum()),mean_iou32_48=float(q[:,32:49].mean()),
    mean_errors48=float(e[:,-1].mean()),
    first_exact_median=float(np.median(exact[form].argmax(1))) if form.any() else None,
    regional_step_rms=d.mean(0).tolist(),regions=("Figur","Rand","Hintergrund"))


def restore_rng(saved,data_rng,angle_rng):
  data_rng.set_state(saved["data_rng"].cpu())
  angle_rng.set_state(saved["angle_rng"].cpu())
  torch.set_rng_state(saved["torch_rng"].cpu())
  if torch.cuda.is_available():
    torch.cuda.set_rng_state_all([x.cpu() for x in saved["cuda_rng"]])
  numpy_rng = saved["numpy_rng"]
  if isinstance(numpy_rng,dict):
    numpy_rng = (numpy_rng["name"],np.array(numpy_rng["keys"],dtype=np.uint32),
                 numpy_rng["position"],numpy_rng["has_gauss"],numpy_rng["cached_gaussian"])
  np.random.set_state(numpy_rng)
  random.setstate(saved["python_rng"])


def resume_blob(model,trainer,update,data_rng,angle_rng,history,initial_hash,seconds):
  name,keys,position,has_gauss,cached_gaussian = np.random.get_state()
  return dict(model=model.state_dict(),optimizer=trainer.optimizer.state_dict(),update=update,
    data_rng=data_rng.get_state(),angle_rng=angle_rng.get_state(),torch_rng=torch.get_rng_state(),
    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    numpy_rng=dict(name=name,keys=keys.tolist(),position=position,has_gauss=has_gauss,
                   cached_gaussian=cached_gaussian),
    python_rng=random.getstate(),history=history,
    initial_sha256=initial_hash,train_seconds=seconds)


def run(variant,replica,end,stage,device="cuda",capture=True):
  if not 0<=replica<len(SEEDS) or not 1<=end<=6000:
    raise ValueError("The F study permits two seeds and at most 6000 updates per run.")
  directory = Path("runs")/f"F_{variant}_r{replica+1}"
  directory.mkdir(exist_ok=True,parents=True)
  seed = SEEDS[replica]
  config = dict(variant=variant,replica=replica,train_seed=seed,data_seed=seed+DATA_OFFSET,
                angle_seed=seed+ANGLE_OFFSET,lr=.001,batch=8,supervision=SUPERVISION,
                validation_seed=VALIDATION_SEED,pilot_validation_seed=PILOT_SEED,
                capture=capture,device=device,torch=str(torch.__version__),max_updates=6000)
  saved = torch.load(directory/"resume.pt",map_location=device,weights_only=False) if (directory/"resume.pt").exists() else None
  if (directory/"config.json").exists():
    if json.loads((directory/"config.json").read_text())!=json.loads(json.dumps(config)):
      raise ValueError(f"Resume configuration differs: {directory}")
  else:
    write_json(directory/"config.json",config)
  torch.manual_seed(seed)
  model = SteerableNCA(variant).to(device)
  original_hash = weight_hash(model)
  trainer = Trainer(model,device,capture)
  assert weight_hash(model)==original_hash
  data_rng = torch.Generator(device=device).manual_seed(seed+DATA_OFFSET)
  angle_rng = torch.Generator(device=device).manual_seed(seed+ANGLE_OFFSET)
  update,history,seconds = 0,[],0.
  if saved:
    model.load_state_dict(saved["model"])
    trainer.restore_optimizer(saved["optimizer"])
    restore_rng(saved,data_rng,angle_rng)
    update,history,seconds = saved["update"],saved["history"],saved["train_seconds"]
    assert saved["initial_sha256"]==original_hash
  if update>=end:
    return
  nval,frequency,val_seed = (32,300,PILOT_SEED) if stage=="pilot" else (64,400,VALIDATION_SEED)
  t0 = time.perf_counter()
  train_elapsed = seconds
  interval_start = t0
  interval_update = update
  while update<end:
    first_stage = not any(row["stage"]==stage for row in history)
    if update and not first_stage:
      h,a,pos = draw(8,device,variant,data_rng,angle_rng)
      target = targets(pos,trainer.coords,1)[:,0]
      trainer.step(h,a,target)
      update += 1
    if update%frequency==0 or update==end or first_stage:
      if device=="cuda":
        torch.cuda.synchronize()
      elapsed = time.perf_counter()-interval_start
      train_elapsed += elapsed
      record = validate(model,nval,val_seed,device)
      record.update(update=update,stage=stage,train_seconds=train_elapsed,
                    seconds_per_update=elapsed/max(1,update-interval_update),
                    peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else 0.,
                    loss=(history[-1]["loss"] if first_stage and saved else float(trainer.objective))
                    if update else None,
                    gradient_norm=(history[-1]["gradient_norm"] if first_stage and saved else float(trainer.gradnorm))
                    if update else None)
      if record["loss"] is not None and not np.isfinite([record["loss"],record["gradient_norm"]]).all():
        raise FloatingPointError(directory)
      history.append(record)
      write_json(directory/"history.json",history)
      # Each validation stage uses its own independent, fixed cohort.
      same = [row for row in history if row["stage"]==stage]
      best = max(same,key=lambda row:(row["continuous32_48"],row["mean_iou32_48"]))
      if best is record:
        save_torch(directory/f"best_{stage}.pt",model.state_dict())
        write_json(directory/f"best_{stage}.json",record)
      blob = resume_blob(model,trainer,update,data_rng,angle_rng,history,original_hash,train_elapsed)
      save_torch(directory/"resume.pt",blob)
      print(f"{directory.name} {stage} {update}: exact32-48={record['continuous32_48']}/{nval} "
            f"formed={record['formed48']}/{nval} IoU={record['mean_iou32_48']:.5f} "
            f"{record['seconds_per_update']:.4f}s/update",flush=True)
      interval_start,interval_update = time.perf_counter(),update
    if update==0:
      # Update zero was only a validation observation.
      h,a,pos = draw(8,device,variant,data_rng,angle_rng)
      trainer.step(h,a,targets(pos,trainer.coords,1)[:,0])
      update = 1
  save_torch(directory/f"state_{end}.pt",resume_blob(model,trainer,update,data_rng,angle_rng,
                                                  history,original_hash,train_elapsed))
  hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob("*.pt")}
  write_json(directory/"hashes.json",hashes)


if __name__=="__main__":
  torch.set_num_threads(2)
  p = argparse.ArgumentParser()
  p.add_argument("variant",choices=("A","B","C"))
  p.add_argument("--replica",type=int,default=0)
  p.add_argument("--end",type=int,default=1500)
  p.add_argument("--stage",choices=("pilot","comparison","extension"),default="pilot")
  a = p.parse_args()
  run(a.variant,a.replica,a.end,a.stage)
