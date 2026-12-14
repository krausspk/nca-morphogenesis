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
  def __init__(self,model,device="cuda",capture=True,batch=8,lr=.0001):
    self.model = model
    self.coords = offsets(device)
    self.h = torch.zeros(batch,24,24,16,device=device)
    self.theta = torch.zeros(batch,24,24,device=device)
    self.target = torch.zeros_like(self.theta)
    self.optimizer = torch.optim.Adam(model.parameters(),lr=lr,capturable=device=="cuda",foreach=False)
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
    early,late = [],[]
    for t in range(1,129):
      h,a = self.model.step(h,a)
      if t in SUPERVISION:
        early.append(self.model.logits(h))
      if t in (64,80,96,112,128):
        late.append(self.model.logits(h))
    self.early_loss = morphology_loss(torch.stack(early,dim=1),self.target)
    self.late_loss = morphology_loss(torch.stack(late,dim=1),self.target)
    self.objective = .5*self.early_loss+.5*self.late_loss
    self.final_theta = a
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

