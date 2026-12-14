# -*- coding: utf-8 -*-
"""Task36 fixed conventions; original float64 model with immutable dependencies."""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from model import SteerableNCA

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent if (ROOT.parent/'20_Frozen_Robustness_From_Scratch').is_dir() else Path('/home/claus/projects/SymmetricMorpho')
PREV=PROJECT/'35_Fixed_Point_Verification_and_Spectral_Stability'
SOURCE=PROJECT/'20_Frozen_Robustness_From_Scratch'
TASK34=PROJECT/'34_Localized_Excitations_and_Background_Competence'
EXPECTED='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'


def sha(path):
  d=hashlib.sha256()
  with Path(path).open('rb') as f:
    for part in iter(lambda:f.read(2**20),b''):
      d.update(part)
  return d.hexdigest()


def write(name,value):
  (ROOT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def model_for():
  m=SteerableNCA('B').double()
  m.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True))
  m.eval().requires_grad_(False)
  assert all(p.dtype==torch.float64 for p in m.parameters())
  return m


def G(m,h):
  out,angle=m.step(h,h.new_zeros(h.shape[:-1]))
  assert out.dtype==torch.float64 and not angle.any()
  return out


def preactivation(m,h):
  e,w=h.roll(-1,2),h.roll(1,2);n,s=h.roll(1,1),h.roll(-1,1)
  p=torch.cat((h,.25*((e+w)+(n+s))-h,.5*(e-w),.5*(n-s)),dim=-1)
  return m.update[0](p)


def phase_fix(v):
  z=np.asarray(v,dtype=np.complex128).copy();z/=np.linalg.norm(z)
  pivot=int(np.argmax(abs(z)))
  z*=np.exp(-1j*np.angle(z.ravel()[pivot]))
  return z,pivot


def distances(target):
  r,c=np.indices((24,24));ink=np.argwhere(target)
  dr=abs(r[...,None]-ink[:,0]);dc=abs(c[...,None]-ink[:,1])
  return (np.minimum(dr,24-dr)+np.minimum(dc,24-dc)).min(-1)


def real_basis(vectors,tolerance=1e-12):
  A=np.column_stack([p for v in vectors for p in [v.real,v.imag] if np.linalg.norm(p)>1e-12])
  U,s,_=np.linalg.svd(A,full_matrices=False);rank=int((s>tolerance*s[0]).sum())
  return U[:,:rank],s


def spatial_stats(energy,distance,target):
  e=energy.reshape(24,24);assert abs(e.sum()-1)<1e-12
  result=dict(IPR=float((e*e).sum()),N_eff=float(1/(e*e).sum()),N_eff_fraction=float(1/(576*(e*e).sum())),
    energy_black=float(e[target].sum()),energy_adjacent=float(e[distance==1].sum()),energy_other_white=float(e[(distance>1)&~target].sum()),
    mean_distance=float((e*distance).sum()))
  for name,count in [('black',20),('adjacent',39),('other_white',517)]:
    result['enrichment_'+name]=result['energy_'+name]/(count/576)
  for d in [0,1,2,3,4,6,8]:
    result[f'within_d{d}']=float(e[distance<=d].sum())
  for q in [.5,.9,.95]:
    result[f'd{int(q*100)}']=next(int(d) for d in np.unique(distance) if e[distance<=d].sum()>=q)
  return result


def ensure_storage():
  usage=shutil.disk_usage(ROOT)
  assert usage.free>5*1024**3,'Data safety reserve5GiB, stop before writing'
  import os
  if hasattr(os,'statvfs'):
    assert os.statvfs(ROOT).f_favail>5000,'Inode safety reserve'
  return dict(path=str(ROOT),free_bytes=usage.free,total_bytes=usage.total)
