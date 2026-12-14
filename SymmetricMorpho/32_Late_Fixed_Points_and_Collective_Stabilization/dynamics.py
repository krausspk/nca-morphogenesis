"""Exact original local map for zero fixed orientation, with explicit broadcast."""
import torch

def neighbors(h):
  return torch.stack((h[...,22,20,:],h[...,0,20,:],h[...,23,21,:],h[...,23,19,:]),dim=-2)

def local(model,h,n):
  north,south,east,west=n.unbind(-2)
  lap=.25*((east+west)+(north+south))-h
  gx=(.5*(east-west)).expand_as(h);gy=(.5*(north-south)).expand_as(h)
  delta=model.update(torch.cat((h,lap,gx,gy),dim=-1))
  return 4*((h+.2*delta[...,:16])/4).tanh()
