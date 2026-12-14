# -*- coding: utf-8 -*-
"""Immutable sources, exact original rule, and explicit Task34 conventions."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from model import SteerableNCA

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent/'33_Seedless_Background_and_Seed_Propagation'
SOURCE = ROOT.parent/'20_Frozen_Robustness_From_Scratch'
EXPECTED = '09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
AGES = [0,1,4,16,32,64,128,256,512,10000]
EARLY = [0,1,2,4,8,16,32,64,128,256,512,1024]


def sha(path):
  result = hashlib.sha256()
  with Path(path).open('rb') as f:
    for data in iter(lambda:f.read(2**20),b''):
      result.update(data)
  return result.hexdigest()


def write(name,value):
  (ROOT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def model_for(dtype):
  model = SteerableNCA('B').to(dtype=dtype)
  model.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True))
  model.eval().requires_grad_(False)
  return model


def uniform_map(x,model):
  """Exact uniform reduction: laplacian and both gradients vanish."""
  p = torch.cat((x,torch.zeros_like(x).repeat(3)))
  d = model.update(p)[:16]
  return 4*torch.tanh((x+.2*d)/4)


def load_age(age):
  if age<=128:
    return np.stack([np.load(PREV/'dense'/f'organism_{i:02d}.npz')['h'][0,age] for i in range(64)])
  return np.load(PREV/'checkpoints'/f'state_{age:05d}.npz')['h'][0]


def geometry(target):
  r,c = np.indices((24,24))
  ink = np.argwhere(target)
  dr = abs(r[...,None]-ink[:,0]);dr = np.minimum(dr,24-dr)
  dc = abs(c[...,None]-ink[:,1]);dc = np.minimum(dc,24-dc)
  return dict(F_manhattan=(dr+dc).min(-1),F_euclidean=np.sqrt(dr**2+dc**2).min(-1),
    seed_manhattan=np.minimum(r,24-r)+np.minimum(c,24-c))
