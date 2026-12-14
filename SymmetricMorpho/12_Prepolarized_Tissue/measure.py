"""Masked lagged channel/angle correlations on compact examples."""

import torch

from model import angular_difference


FLOOR = 1e-5
LAGS = (1,4,8,16,24,32,38,40,43,48,64,96,128,256,512)
COUPLING_LAGS = (-38,-16,-8,0,8,16,38)


def rms(x,axis):
  return x.square().mean(axis).sqrt()


def coupling(h,theta):
  delta = angular_difference(theta[1:],theta[:-1])
  theta = theta[1:]
  h = h[1:]
  signals = torch.stack((theta.cos(),theta.sin(),delta),dim=2)
  values = []
  for lag in COUPLING_LAGS:
    if lag<0:
      y,x = h[-lag:],signals[:lag]
    elif lag>0:
      y,x = h[:-lag],signals[lag:]
    else:
      y,x = h,signals
    y = y-y[:1]
    x = x-x[:1]
    y = y-y.mean(0)
    x = x-x.mean(0)
    c = torch.bmm(y.permute(1,2,0),x.transpose(0,1))/len(y)
    sy,sx = rms(y,0),rms(x,0)
    valid = (sy[...,None]>=FLOOR)&(sx[:,None,:]>=FLOOR)
    c = torch.where(valid,c/(sy[...,None]*sx[:,None,:]).clamp_min(1e-20),0)
    values.append(torch.stack((c,valid.float()),dim=-1))
  return torch.stack(values,dim=1)

