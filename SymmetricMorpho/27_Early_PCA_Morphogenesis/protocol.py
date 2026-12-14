"""Common polarity, prescribed targets and seed/pose-aligned coordinates."""

import numpy as np
import torch
from torch.nn import functional as F

from model import SIZE, TAU, initial
from targets import offsets, targets


POSE_OFFSET = 2000000


def prescribed(pos,pose,coordinates):
  bank = targets(pos,coordinates,4)
  return bank[torch.arange(len(pos),device=pos.device),pose]


def draw(batch,device,data_rng,pose_rng,balanced=False,zero=False):
  h,a,pos = initial(batch,device,"fixed",data_rng)
  if zero:
    pose = torch.zeros(batch,device=device,dtype=torch.long)
  elif balanced:
    if batch%4:
      raise ValueError("Balanced cohorts require a multiple of four")
    pose = torch.arange(batch,device=device)%4
  else:
    pose = torch.randint(4,(batch,),device=device,generator=pose_rng)
  a = (pose[:,None,None]*TAU/4).expand_as(a).clone()
  return h,a,pos,pose


def morphology_loss(logits,target):
  base = F.softplus(logits).mean(dim=1)
  foreground = 4*F.softplus(-logits).mean(dim=1)
  return ((1-target)*base+target*foreground).mean((-2,-1)).mean()


def rotate_position(pos,turns):
  row,col = pos//SIZE,pos%SIZE
  for _ in range(turns%4):
    row,col = SIZE-1-col,row
  return row*SIZE+col


def canonical_indices(pos,pose):
  """Gather from absolute grids into the seed-relative zero-polarity pose."""
  row,col = np.unravel_index(np.arange(SIZE**2),(SIZE,SIZE))
  idx = []
  for seed,k in zip(pos,pose):
    r,c = row.copy(),col.copy()
    for _ in range(int(k)):
      r,c = -c,r
    r = (r+int(seed)//SIZE)%SIZE
    c = (c+int(seed)%SIZE)%SIZE
    idx.append(r*SIZE+c)
  return np.stack(idx)
