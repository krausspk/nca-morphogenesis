"""Fixed original model, provenance and data-mount safety."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from model import SteerableNCA

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent if (ROOT.parent/'20_Frozen_Robustness_From_Scratch').exists() else Path('/home/claus/projects/SymmetricMorpho')
SOURCE=PROJECT/'20_Frozen_Robustness_From_Scratch'
PREV=PROJECT/'35_Fixed_Point_Verification_and_Spectral_Stability'
REF=PROJECT/'37_Morphogenetic_Basin_Boundary'
EXPECTED='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
TIMES=[0,1,2,4,8,16,32,64,128,256,512,1024,2048,4096,10000]
COLS=['black_count','step_RMS','W_RMS','mask_changes','step_inf','W_inf']

def sha(p):
  h=hashlib.sha256()
  with Path(p).open('rb') as f:
    for b in iter(lambda:f.read(2**20),b''):
      h.update(b)
  return h.hexdigest()

def write(n,value):
  (ROOT/n).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def safe(extra=0):
  u=shutil.disk_usage(ROOT);size=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
  assert u.free>5*1024**3+extra
  assert size+extra<512*1024**2
  if hasattr(os,'statvfs'):
    assert os.statvfs(ROOT).f_favail>5000
  return dict(path=str(ROOT),free_bytes=u.free,output_bytes=size,inodes_free=os.statvfs(ROOT).f_favail if hasattr(os,'statvfs') else None)

def save(n,**arrays):
  safe(sum(a.nbytes for a in arrays.values() if hasattr(a,'nbytes')))
  np.savez_compressed(ROOT/n,**arrays)

def model_for(dtype=torch.float64,device='cpu'):
  m=SteerableNCA('B').to(dtype=dtype)
  m.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True))
  return m.to(device).eval().requires_grad_(False)

def G(m,h):
  return m.step(h,h.new_zeros(h.shape[:-1]))[0]

def roots():
  z=np.load(PREV/'roots.npz')
  return z['W'],z['F'][0],np.load(PREV/'target.npz')['target'].astype(bool)

def kernel(ell):
  d=np.minimum(np.arange(24),24-np.arange(24));g=np.exp(-d*d/(2*ell*ell));g/=g.sum()
  return g[:,None]*g[None,:]

def generate(rec):
  rng=np.random.default_rng(rec['seed']);shape=(24,24,16);family=rec['family'];sigma=rec['sigma']
  if family in ['gaussian','clipped','W_gaussian','spatial1','spatial2','channel']:
    z=rng.standard_normal(shape)
  elif family=='uniform':
    z=rng.uniform(-np.sqrt(3),np.sqrt(3),shape)
  elif family=='laplace':
    z=rng.laplace(0,1/np.sqrt(2),shape)
  if family.startswith('spatial'):
    k=kernel(int(family[-1]))
    z=np.fft.ifft2(np.fft.fft2(z,axes=(0,1))*np.fft.fft2(k)[...,None],axes=(0,1)).real/np.sqrt((k*k).sum())
  if family=='channel':
    shared=rng.standard_normal((24,24,1));z[:,:,:4]=(z[:,:,:4]+shared)/np.sqrt(2)
  h=sigma*z
  if family=='W_gaussian':
    h=h+roots()[0]
  if family=='clipped':
    h=np.clip(h,-4,4)
  return h.astype(np.float32)

def initial_stats(h):
  x=h.astype(np.float64);flat=x.reshape(-1,16);c=np.corrcoef(flat,rowvar=False)
  spatial=[]
  for axis in [0,1]:
    spatial.append(float(np.corrcoef(x.ravel(),np.roll(x,1,axis).ravel())[0,1]))
  return dict(mean=float(x.mean()),variance=float(x.var()),minimum=float(x.min()),maximum=float(x.max()),fraction_outside4=float((abs(x)>4).mean()),channel_means=flat.mean(0).tolist(),channel_variances=flat.var(0).tolist(),first4_mean_correlation=float(c[:4,:4][np.triu_indices(4,1)].mean()),remaining_mean_abs_correlation=float(abs(c[np.triu_indices(16,1)]).mean()),spatial_neighbor_correlation=spatial)

def periodic_rms(x,y):
  cross=np.fft.ifft2((np.fft.fft2(x,axes=(0,1))*np.conj(np.fft.fft2(y,axes=(0,1)))).sum(2)).real
  dr,dc=np.unravel_index(np.argmax(cross),cross.shape)
  d=x-np.roll(y,(dr,dc),(0,1))
  return float(np.sqrt(np.mean(d*d))),float(abs(d).max()),[int(dr),int(dc)]

def canonical(mask):
  best=None;shift=None
  for dr in range(24):
    for dc in range(24):
      key=np.packbits(np.roll(mask,(dr,dc),(0,1))).tobytes()
      if best is None or key<best:
        best=key;shift=[dr,dc]
  return best.hex(),shift
