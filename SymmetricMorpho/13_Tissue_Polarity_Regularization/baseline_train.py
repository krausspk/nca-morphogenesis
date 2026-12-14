"""Resumable training with one prescribed polarity-dependent F pose."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from model import SteerableNCA
from protocol import draw, morphology_loss, prescribed, POSE_OFFSET
from targets import offsets
from validation import assess as validate


SUPERVISION = (32,36,40,44,48)
SEEDS = (125720,125721)
VALIDATION_SEED = 125730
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
    self.objective = morphology_loss(torch.stack(snapshots,dim=1),self.target)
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


def resume_blob(model,trainer,update,data_rng,angle_rng,history,initial_hash,seconds,pose_counts):
  name,keys,position,has_gauss,cached_gaussian = np.random.get_state()
  return dict(model=model.state_dict(),optimizer=trainer.optimizer.state_dict(),update=update,
    data_rng=data_rng.get_state(),angle_rng=angle_rng.get_state(),torch_rng=torch.get_rng_state(),
    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    numpy_rng=dict(name=name,keys=keys.tolist(),position=position,has_gauss=has_gauss,
                   cached_gaussian=cached_gaussian),
    python_rng=random.getstate(),history=history,
    initial_sha256=initial_hash,train_seconds=seconds,pose_counts=pose_counts)


def run(replica,end,stage,device="cuda",capture=True):
  if not 0<=replica<len(SEEDS) or not 1<=end<=4000:
    raise ValueError("At most two replicates and 4000 updates are permitted.")
  directory = Path("runs")/f"F_r{replica+1}"
  directory.mkdir(exist_ok=True,parents=True)
  seed = SEEDS[replica]
  config = dict(replica=replica,train_seed=seed,data_seed=seed+DATA_OFFSET,
                pose_seed=seed+POSE_OFFSET,lr=.001,batch=8,supervision=SUPERVISION,
                validation_seed=VALIDATION_SEED,validation_samples=64,
                capture=capture,device=device,torch=str(torch.__version__),max_updates=4000,
                polarity="common iid quarter-turn per organism",angle_regularization=0.)
  saved = torch.load(directory/"resume.pt",map_location=device,weights_only=False) if (directory/"resume.pt").exists() else None
  if (directory/"config.json").exists():
    if json.loads((directory/"config.json").read_text())!=json.loads(json.dumps(config)):
      raise ValueError(f"Resume configuration differs: {directory}")
  else:
    write_json(directory/"config.json",config)
  torch.manual_seed(seed)
  model = SteerableNCA().to(device)
  original_hash = weight_hash(model)
  trainer = Trainer(model,device,capture)
  assert weight_hash(model)==original_hash
  data_rng = torch.Generator(device=device).manual_seed(seed+DATA_OFFSET)
  angle_rng = torch.Generator(device=device).manual_seed(seed+POSE_OFFSET)
  update,history,seconds = 0,[],0.
  pose_counts = [0,0,0,0]
  if saved:
    model.load_state_dict(saved["model"])
    trainer.restore_optimizer(saved["optimizer"])
    restore_rng(saved,data_rng,angle_rng)
    update,history,seconds = saved["update"],saved["history"],saved["train_seconds"]
    pose_counts = saved["pose_counts"]
    assert saved["initial_sha256"]==original_hash
  if update>=end:
    return
  nval,frequency,val_seed = 64,300,VALIDATION_SEED
  t0 = time.perf_counter()
  train_elapsed = seconds
  interval_start = t0
  interval_update = update
  while update<end:
    first_stage = not any(row["stage"]==stage for row in history)
    if update and not first_stage:
      h,a,pos,pose = draw(8,device,data_rng,angle_rng)
      target = prescribed(pos,pose,trainer.coords)
      trainer.step(h,a,target)
      pose_counts = [x+int((pose==k).sum()) for k,x in enumerate(pose_counts)]
      update += 1
    if update%frequency==0 or update==end or first_stage:
      if device=="cuda":
        torch.cuda.synchronize()
      elapsed = time.perf_counter()-interval_start
      train_elapsed += elapsed
      record = validate(model,nval,val_seed,device)
      record.update(update=update,stage=stage,train_seconds=train_elapsed,
                    pose_counts=pose_counts,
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
      best = max(history,key=lambda row:(row["continuous32_48"],row["mean_iou32_48"]))
      if best is record:
        save_torch(directory/"best.pt",model.state_dict())
        write_json(directory/"best.json",record)
      blob = resume_blob(model,trainer,update,data_rng,angle_rng,history,original_hash,train_elapsed,pose_counts)
      save_torch(directory/"resume.pt",blob)
      print(f"{directory.name} {stage} {update}: exact32-48={record['continuous32_48']}/{nval} "
            f"formed={record['formed48']}/{nval} IoU={record['mean_iou32_48']:.5f} "
            f"per_phi={[z['continuous32_48'] for z in record['per_pose'].values()]} "
            f"{record['seconds_per_update']:.4f}s/update",flush=True)
      interval_start,interval_update = time.perf_counter(),update
    if update==0:
      # Update zero was only a validation observation.
      h,a,pos,pose = draw(8,device,data_rng,angle_rng)
      trainer.step(h,a,prescribed(pos,pose,trainer.coords))
      pose_counts = [int((pose==k).sum()) for k in range(4)]
      update = 1
  save_torch(directory/f"state_{end}.pt",resume_blob(model,trainer,update,data_rng,angle_rng,
                                                  history,original_hash,train_elapsed,pose_counts))
  hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob("*.pt")}
  write_json(directory/"hashes.json",hashes)


if __name__=="__main__":
  torch.set_num_threads(2)
  p = argparse.ArgumentParser()
  p.add_argument("--replica",type=int,default=0)
  p.add_argument("--end",type=int,default=1500)
  p.add_argument("--stage",choices=("pilot","main"),default="pilot")
  a = p.parse_args()
  if a.end>1500:
    decision = json.loads(Path(f"continue_r{a.replica+1}.json").read_text())
    if not decision["continue"]:
      raise RuntimeError("Continuation gate was not passed")
  if a.replica:
    decision = json.loads(Path("replicate_decision.json").read_text())
    if not decision["continue"]:
      raise RuntimeError("Second replicate was not selected")
  run(a.replica,a.end,a.stage)
