# -*- coding: utf-8 -*-
"""Exact original float64 dynamics and independently derived local derivatives."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from model import SteerableNCA

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'20_Frozen_Robustness_From_Scratch'
PREV=ROOT.parent/'34_Localized_Excitations_and_Background_Competence'
EXPECTED='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
OFFSETS=[(0,0),(0,1),(0,-1),(-1,0),(1,0)]


def sha(path):
  out=hashlib.sha256()
  with Path(path).open('rb') as f:
    for data in iter(lambda:f.read(2**20),b''):
      out.update(data)
  return out.hexdigest()


def write(name,value):
  (ROOT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def model_for():
  m=SteerableNCA('B').double()
  m.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True))
  m.eval().requires_grad_(False)
  assert all(p.dtype==torch.float64 for p in m.parameters())
  return m


def G(m,h):
  out,theta=m.step(h,h.new_zeros(h.shape[:-1]))
  assert out.dtype==torch.float64 and theta.dtype==torch.float64 and not bool(theta.any())
  return out


def uniform(m,x):
  return 4*torch.tanh((x+.2*m.update(torch.cat((x,torch.zeros_like(x).repeat(3))))[:16])/4)


def weights(m):
  return {k:v.detach().numpy().copy() for k,v in m.state_dict().items()}


def perception(h):
  east=np.roll(h,-1,axis=-2);west=np.roll(h,1,axis=-2)
  north=np.roll(h,1,axis=-3);south=np.roll(h,-1,axis=-3)
  return np.concatenate((h,.25*((east+west)+(north+south))-h,.5*(east-west),.5*(north-south)),axis=-1)


def numpy_G(h,w):
  p=perception(h);pre=p@w['update.0.weight'].T+w['update.0.bias']
  delta=np.maximum(pre,0)@w['update.2.weight'][:16].T+w['update.2.bias'][:16]
  return 4*np.tanh((h+.2*delta)/4)


def preactivation(h,w):
  return perception(h)@w['update.0.weight'].T+w['update.0.bias']


def local_blocks(h,w):
  """Output-row/source-column blocks of DG, not of DG-I."""
  pre=preactivation(h,w);active=(pre>0).astype(float)
  K=np.einsum('ab,...b,bc->...ac',w['update.2.weight'][:16],active,w['update.0.weight'])
  scale=1-(numpy_G(h,w)/4)**2;I=np.eye(16)
  matrices=[I+.2*(K[...,:16]-K[...,16:32]),
    .2*(.25*K[...,16:32]+.5*K[...,32:48]),
    .2*(.25*K[...,16:32]-.5*K[...,32:48]),
    .2*(.25*K[...,16:32]+.5*K[...,48:64]),
    .2*(.25*K[...,16:32]-.5*K[...,48:64])]
  return np.stack([scale[...,None]*mat for mat in matrices],axis=-3),pre


def sparse_jacobian(blocks):
  from scipy.sparse import bsr_matrix
  indices=[]
  for r,c in np.ndindex(24,24):
    indices.extend([((r+dr)%24)*24+(c+dc)%24 for dr,dc in OFFSETS])
  matrix=bsr_matrix((blocks.reshape(576*5,16,16),np.array(indices),np.arange(577)*5),shape=(9216,9216))
  return matrix.tocsr()


def residual(h,out):
  d=np.asarray(out)-np.asarray(h)
  return dict(L2=float(np.linalg.norm(d)),component_RMS=float(np.sqrt(np.mean(d*d))),infinity=float(abs(d).max()))
