"""Original float64 model, fixed source roots, safe compact output."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
import torch
from model import SteerableNCA

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent if (ROOT.parent/'20_Frozen_Robustness_From_Scratch').exists() else Path('/home/claus/projects/SymmetricMorpho')
PREV=PROJECT/'35_Fixed_Point_Verification_and_Spectral_Stability'
SOURCE=PROJECT/'20_Frozen_Robustness_From_Scratch'
EXPECTED='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
COLS=['rms_W','rms_F0','inf_W','inf_F0','hamming_W','hamming_F0','step_rms','margin_W','margin_F0','min_abs_logit','mask_changes','step_inf']

def sha(p):
  h=hashlib.sha256()
  with Path(p).open('rb') as f:
    for b in iter(lambda:f.read(2**20),b''):
      h.update(b)
  return h.hexdigest()

def write(name,value):
  (ROOT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def safe():
  u=shutil.disk_usage(ROOT)
  assert u.free>5*1024**3
  if hasattr(os,'statvfs'):
    assert os.statvfs(ROOT).f_favail>5000
  size=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
  assert size<512*1024**2
  return dict(path=str(ROOT),free_bytes=u.free,output_bytes=size,inodes_available=os.statvfs(ROOT).f_favail if hasattr(os,'statvfs') else None)

def save(name,**arrays):
  safe()
  np.savez_compressed(ROOT/name,**arrays)

def model_for():
  m=SteerableNCA('B').double()
  m.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True))
  return m.eval().requires_grad_(False)

def G(m,h):
  out,theta=m.step(h,h.new_zeros(h.shape[:-1]))
  assert not theta.any() and out.dtype==torch.float64
  return out

def roots():
  z=np.load(PREV/'roots.npz')
  return z['W'],z['F'][0],np.load(PREV/'target.npz')['target'].astype(bool)

def numpy_G(h,w):
  east,west=np.roll(h,-1,axis=-2),np.roll(h,1,axis=-2)
  north,south=np.roll(h,1,axis=-3),np.roll(h,-1,axis=-3)
  p=np.concatenate((h,.25*((east+west)+(north+south))-h,.5*(east-west),.5*(north-south)),axis=-1)
  pre=p@w['update.0.weight'].T+w['update.0.bias']
  delta=np.maximum(pre,0)@w['update.2.weight'][:16].T+w['update.2.bias'][:16]
  return 4*np.tanh((h+.2*delta)/4)
