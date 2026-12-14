"""Task39 immutable model, float64 states and explicit pre/post-pulse observables."""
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
EXPECTED='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
DRIVE=4096
BASE_END=8192
MAX_END=14096
FLOAT_COLS=['dF','infF','dW','infW','step_RMS','step_inf']
INT_COLS=['D','FP','FN']

def sha(p):
  h=hashlib.sha256()
  with Path(p).open('rb') as f:
    for b in iter(lambda:f.read(2**20),b''):
      h.update(b)
  return h.hexdigest()

def write(name,value):
  (ROOT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def safe(extra=0):
  u=shutil.disk_usage(ROOT);size=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
  assert u.free>5*1024**3+extra and size+extra<512*1024**2
  if hasattr(os,'statvfs'):
    assert os.statvfs(ROOT).f_favail>5000
  return dict(path=str(ROOT),free_bytes=u.free,output_bytes=size,inodes_free=os.statvfs(ROOT).f_favail if hasattr(os,'statvfs') else None)

def save(name,**arrays):
  safe(sum(a.nbytes for a in arrays.values() if hasattr(a,'nbytes')))
  path=ROOT/name;temp=path.with_name(path.stem+'.tmp.npz')
  np.savez_compressed(temp,**arrays)
  os.replace(temp,path)

def roots():
  z=np.load(PREV/'roots.npz')
  return z['W'],z['F'][0],np.load(PREV/'target.npz')['target'].astype(bool)

def model_for(device='cpu'):
  m=SteerableNCA('B').double()
  m.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True))
  return m.to(device).eval().requires_grad_(False)

def G(m,h):
  return m.step(h,h.new_zeros(h.shape[:-1]))[0]

def numpy_G(h,w):
  e,v=np.roll(h,-1,axis=-2),np.roll(h,1,axis=-2);n,s=np.roll(h,1,axis=-3),np.roll(h,-1,axis=-3)
  p=np.concatenate((h,.25*((e+v)+(n+s))-h,.5*(e-v),.5*(n-s)),axis=-1)
  a=np.maximum(p@w['update.0.weight'].T+w['update.0.bias'],0)
  delta=a@w['update.2.weight'][:16].T+w['update.2.bias'][:16]
  return 4*np.tanh((h+.2*delta)/4)

def metrics(m,h,W,F,target):
  df=h-F;dw=h-W;mask=m.logits(h)>0
  fl=torch.stack((df.square().mean((1,2,3)).sqrt(),df.abs().amax((1,2,3)),dw.square().mean((1,2,3)).sqrt(),dw.abs().amax((1,2,3))),dim=1)
  fp=(mask&~target).sum((1,2));fn=(~mask&target).sum((1,2))
  ints=torch.stack((fp+fn,fp,fn),dim=1)
  return fl.numpy(),ints.numpy(),mask.numpy()

def apply_pulse(m,h,t,records,schedule,F,target):
  """Mutate only drawn cells; return exact old cells for step differences."""
  N=len(records);reps=np.array([r['replicate'] for r in records]);probs=np.array([r['P'] for r in records]);sig=np.array([r['sigma'] for r in records])
  yes=schedule['uniforms'][reps,t]<probs;ids=np.flatnonzero(yes);sites=schedule['sites'][reps[ids],t];rr=sites//24;cc=sites%24
  old=h[ids,rr,cc].clone();delta=torch.from_numpy(schedule['gaussian'][reps[ids],t]*sig[ids,None])
  if len(ids):
    h[ids,rr,cc]=old+delta
  return ids,rr,cc,old,delta

def return_label(floats,tail_states,final,mask,F,target):
  a=floats[-32:]
  if ((a[:,0]<=1e-10)&(a[:,1]<=1e-8)).all():
    return dict(outcome='F0',shift=[0,0])
  if ((a[:,2]<=1e-10)&(a[:,3]<=1e-8)).all():
    return dict(outcome='W',shift=None)
  # W and F use distances to named roots, not phenotype equality.
  if mask.sum()==20:
    for dr in range(24):
      for dc in range(24):
        if dr==dc==0 or not np.array_equal(mask,np.roll(target,(dr,dc),(0,1))):
          continue
        shifted=np.roll(F,(dr,dc),(0,1));d=tail_states-shifted
        if (np.sqrt(np.mean(d*d,(1,2,3)))<=1e-10).all() and (abs(d).max((1,2,3))<=1e-8).all():
          return dict(outcome='translated_F0',shift=[dr,dc])
  if ((a[:,4]<=1e-10)&(a[:,5]<=1e-8)).all():
    return dict(outcome='other_stationary_candidate',shift=None)
  return dict(outcome='unresolved',shift=None)
