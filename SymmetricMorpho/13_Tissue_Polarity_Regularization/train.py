"""Paired, resumable four-arm fine-tuning from one byte-identical checkpoint."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from baseline_train import write_json, save_torch, weight_hash, restore_rng, resume_blob
from model import SteerableNCA, TAU
from protocol import draw, prescribed, morphology_loss, POSE_OFFSET
from targets import offsets
from validation import assess


SHA = "ac67e37f662868b4f3e924b3d1d9b5b651b1fbd5896f07a788b6f05f456b6510"
DATA_SEED = 135720
VALIDATION_SEED = 135730
ARMS = ("K","M","A","MA")
SUPERVISION = (32,36,40,44,48)


def load_model(device="cuda"):
  source = Path(__file__).with_name("source.pt")
  if hashlib.sha256(source.read_bytes()).hexdigest()!=SHA:
    raise ValueError("Incorrect Task-12 source checkpoint")
  model = SteerableNCA().to(device)
  model.load_state_dict(torch.load(source,map_location=device,weights_only=True))
  return model


def penalties(increments,angles,phi,target):
  motion = (increments/.2).square().mean()
  outside = 1-target
  anchor_values = 1-(angles-phi[None,:,None,None]).cos()
  anchor = (anchor_values*outside[None]).sum()/(len(angles)*outside.sum())
  return motion,anchor


class Trainer:
  def __init__(self,model,lm=0.,la=0.,capture=True,batch=8,lr=.0001):
    self.model,self.lm,self.la = model,lm,la
    self.coords = offsets("cuda")
    self.h = torch.zeros(batch,24,24,16,device="cuda")
    self.theta = torch.zeros(batch,24,24,device="cuda")
    self.phi = torch.zeros(batch,device="cuda")
    self.target = torch.zeros_like(self.theta)
    self.optimizer = torch.optim.Adam(model.parameters(),lr=lr,capturable=True,foreach=False)
    self.hook = model.update.register_forward_hook(self.capture_increment)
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
      model.load_state_dict(weights)
      for state in self.optimizer.state.values():
        for value in state.values():
          value.zero_()
      self.optimizer.zero_grad(set_to_none=False)

  def capture_increment(self,module,args,output):
    self.increment = .2*output[...,16].tanh()

  def body(self):
    self.optimizer.zero_grad(set_to_none=False)
    h,a = self.h,self.theta
    snapshots,increments,angles = [],[],[]
    for t in range(1,49):
      h,a = self.model.step(h,a)
      increments.append(self.increment)
      angles.append(a)
      if t in SUPERVISION:
        snapshots.append(self.model.logits(h))
    morph = morphology_loss(torch.stack(snapshots,dim=1),self.target)
    motion,anchor = penalties(torch.stack(increments),torch.stack(angles),self.phi,self.target)
    objective = morph
    if self.lm:
      objective = objective+self.lm*motion
    if self.la:
      objective = objective+self.la*anchor
    self.losses = torch.stack((morph.detach(),motion.detach(),anchor.detach(),objective.detach()))
    objective.backward()
    self.gradnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
    self.optimizer.step()

  def step(self,h,a,pos,pose):
    self.h.copy_(h)
    self.theta.copy_(a)
    self.phi.copy_(pose*TAU/4)
    self.target.copy_(prescribed(pos,pose,self.coords))
    if self.graph is None:
      self.body()
    else:
      self.graph.replay()

  def restore_optimizer(self,saved):
    for parameter,idx in zip(self.optimizer.param_groups[0]["params"],saved["param_groups"][0]["params"]):
      for key,val in saved["state"][idx].items():
        self.optimizer.state[parameter][key].copy_(val)

  def close(self):
    self.hook.remove()


def optimizer_hash(optimizer):
  digest = hashlib.sha256()
  for idx,item in sorted(optimizer.state_dict()["state"].items()):
    for key,val in sorted(item.items()):
      digest.update(key.encode())
      digest.update(val.cpu().numpy().tobytes())
  return digest.hexdigest()


def run(arm,end=400):
  if arm not in ARMS or end not in (400,800):
    raise ValueError("Use the four predefined arms and a reviewed 400/800 budget.")
  audit = json.loads(Path("audit.json").read_text())
  if not audit["smoke"]["proceed"]:
    raise RuntimeError("Review GPU performance before training")
  if end==800 and not json.loads(Path("phase3_decision.json").read_text())["continue"]:
    raise RuntimeError("The optional extension was not selected")
  calibration = json.loads(Path("calibration.json").read_text())
  lm = calibration["lambda_m"] if arm in ("M","MA") else 0.
  la = calibration["lambda_a"] if arm in ("A","MA") else 0.
  run = Path("runs")/arm
  run.mkdir(exist_ok=True,parents=True)
  cfg = dict(arm=arm,lambda_m=lm,lambda_a=la,lr=.0001,batch=8,source_sha256=SHA,
             data_seed=DATA_SEED,pose_seed=DATA_SEED+POSE_OFFSET,validation_seed=VALIDATION_SEED,
             validation_samples=32,max_updates=800,torch=str(torch.__version__))
  if (run/"config.json").exists():
    assert cfg==json.loads((run/"config.json").read_text())
  else:
    write_json(run/"config.json",cfg)
  torch.manual_seed(135700)
  torch.cuda.reset_peak_memory_stats()
  model = load_model()
  initial_hash = weight_hash(model)
  trainer = Trainer(model,lm,la)
  assert weight_hash(model)==initial_hash
  initial_optimizer = optimizer_hash(trainer.optimizer)
  write_json(run/"initial.json",dict(source_sha256=SHA,weights_sha256=initial_hash,
             optimizer_sha256=initial_optimizer,optimizer_step=0))
  rng = torch.Generator(device="cuda").manual_seed(DATA_SEED)
  pose_rng = torch.Generator(device="cuda").manual_seed(DATA_SEED+POSE_OFFSET)
  update,history,seconds,counts = 0,[],0.,[0,0,0,0]
  if (run/"resume.pt").exists():
    saved = torch.load(run/"resume.pt",map_location="cuda",weights_only=False)
    model.load_state_dict(saved["model"])
    trainer.restore_optimizer(saved["optimizer"])
    restore_rng(saved,rng,pose_rng)
    update,history,seconds,counts = saved["update"],saved["history"],saved["train_seconds"],saved["pose_counts"]
  if update>=end:
    trainer.close()
    return
  interval = time.perf_counter()
  previous = update
  if not history:
    result = assess(model,32,VALIDATION_SEED)
    result.update(update=0,loss_morph=None,loss_motion=None,loss_anchor=None,loss_total=None,
      gradient_norm=None,train_seconds=0.,seconds_per_update=0.,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,
      pose_counts=counts,source_candidate=True)
    history.append(result)
    save_torch(run/"best.pt",model.state_dict())
    write_json(run/"best.json",result)
  best_key = max((row["continuous32_48"],row["mean_iou32_48"]) for row in history)
  interval = time.perf_counter()
  while update<end:
    h,a,pos,pose = draw(8,"cuda",rng,pose_rng)
    trainer.step(h,a,pos,pose)
    counts = [n+int((pose==k).sum()) for k,n in enumerate(counts)]
    update += 1
    if update%100==0 or update==end:
      torch.cuda.synchronize()
      elapsed = time.perf_counter()-interval
      seconds += elapsed
      losses = trainer.losses.cpu().tolist()
      if not np.isfinite(losses+[float(trainer.gradnorm)]).all():
        raise FloatingPointError(f"{arm} update {update}")
      record = assess(model,32,VALIDATION_SEED)
      record.update(update=update,train_seconds=seconds,pose_counts=counts,
        seconds_per_update=elapsed/(update-previous),source_candidate=False,
        peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,
        gradient_norm=float(trainer.gradnorm))
      record.update(zip(("loss_morph","loss_motion","loss_anchor","loss_total"),losses))
      history.append(record)
      key = record["continuous32_48"],record["mean_iou32_48"]
      if key>best_key:
        best_key = key
        save_torch(run/"best.pt",model.state_dict())
        write_json(run/"best.json",record)
      write_json(run/"history.json",history)
      save_torch(run/"resume.pt",resume_blob(model,trainer,update,rng,pose_rng,history,initial_hash,seconds,counts))
      print(arm,update,f"exact32-48={record['continuous32_48']}/32",
            f"IoU={record['mean_iou32_48']:.6f}",f"losses={losses}",flush=True)
      interval,previous = time.perf_counter(),update
  save_torch(run/f"state_{end}.pt",resume_blob(model,trainer,update,rng,pose_rng,history,initial_hash,seconds,counts))
  save_torch(run/f"last_{end}.pt",model.state_dict())
  write_json(run/"hashes.json",{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in run.glob("*.pt")})
  trainer.close()


if __name__=="__main__":
  torch.set_num_threads(2)
  p = argparse.ArgumentParser()
  p.add_argument("arm",choices=ARMS)
  p.add_argument("--end",type=int,choices=(400,800),default=400)
  args = p.parse_args()
  run(args.arm,args.end)
