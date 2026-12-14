"""Per-organism statistics on the full-step, seed-aligned trajectories."""

import numpy as np
import torch

from core import N, NEIGHBORS
from model import angular_difference


FLOOR = 1e-5
LAGS = (1,4,8,16,24,32,38,40,43,48,64,96,128,256,512)
COUPLING_LAGS = (-38,-16,-8,0,8,16,38)
RECURRENCE = (8,24,38,40,43,48,64,128,256,512)
NFFT = 4096


def rms(x,axis):
  return x.square().mean(axis).sqrt()


def covariance(x):
  x = x.reshape(-1,16)
  x = x-x[:1]
  x = x - x.mean(0)
  return x.T@x/len(x)


def spectra(y,region_id):
  """One Hann periodogram and one linear ACF per detrended signal."""
  size,channels = y.shape
  nfft = max(NFFT,2**(size-1).bit_length())
  freqs = torch.fft.rfftfreq(nfft,device=y.device)
  scale = torch.hann_window(size,periodic=False,device=y.device)
  time = torch.linspace(-1,1,size,device=y.device)
  region = region_id.repeat_interleave(16)
  result,autocorrelation = [],[]
  psd = y.new_zeros(4,16,len(freqs))
  acf = y.new_zeros(4,16,len(LAGS))
  counts = y.new_zeros(4,16)
  keep_lag = [lag for lag in LAGS if lag<size]
  channel_id = torch.arange(channels,device=y.device)%16
  for start in range(0,channels,512):
    sl = slice(start,start+512)
    x = y[:,sl].T.contiguous()
    x = x - x[:,:1]
    x = x - x.mean(1,keepdim=True)
    x = x - ((x*time).sum(1)/time.square().sum())[:,None]*time
    amp = rms(x,1)
    valid = amp>=FLOOR
    power = torch.fft.rfft(x*scale,n=nfft).abs().square()/(scale.square().sum()*nfft)
    power[:,1:-1] *= 2
    total = power.sum(1)
    normalized = power/total[:,None].clamp_min(1e-25)
    peak = power[:,1:].argmax(1)+1
    center = freqs[peak]
    bins = torch.arange(len(freqs),device=y.device)[None]

    def mass(k):
      return (normalized*((bins-k[:,None]).abs()<=1)).sum(1)

    peak_mass = mass(peak)
    harmonic2,harmonic3 = mass(2*peak),mass(3*peak)
    width = (normalized*(freqs-center[:,None]).square()).sum(1).sqrt()
    reference = mass(torch.full_like(peak,round(nfft/38.5)))
    reliable = valid&(peak>=4)&(peak_mass>=.15)
    result.append(torch.stack((amp,torch.where(reliable,center,0),peak_mass,width,harmonic2,
                               harmonic3,reference,valid.float(),reliable.float()),dim=1))
    z = torch.fft.rfft(x,n=2*nfft).abs().square()
    linear = torch.fft.irfft(z,n=2*nfft)[:,keep_lag]
    normalizer = x.square().sum(1).clamp_min(1e-25)
    lag_factor = size/(size-y.new_tensor(keep_lag))
    linear = linear/normalizer[:,None]*lag_factor
    padded = y.new_zeros(len(x),len(LAGS))
    padded[:,:len(keep_lag)] = linear*valid[:,None]
    autocorrelation.append(padded)
    index = 16*region[sl]+channel_id[sl]
    psd.flatten(0,1).index_add_(0,index,power)
    acf.flatten(0,1).index_add_(0,index,padded)
    counts.flatten().index_add_(0,index,valid.float())
  return torch.cat(result).reshape(N,16,-1),torch.cat(autocorrelation).reshape(N,16,-1),psd,acf,counts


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


def vector_rho(a,b):
  scale = rms(a,(0,2))*rms(b,(0,2))
  return torch.where(scale>=FLOOR**2,(a*b).mean((0,2))/scale.clamp_min(1e-20),0)


def angle_maps(a,region):
  from core import geometry
  step = angular_difference(a[1:],a[:-1])
  total = torch.cat((torch.zeros_like(a[:1]),step.cumsum(0)))
  vector = torch.complex(a.cos(),a.sin())
  ref = int(geometry()[0].argmax())
  z = (vector*vector[:,ref,None].conj()).mean(0)
  sine = vector.imag
  power = torch.fft.rfft((sine-sine.mean(0))*torch.hann_window(len(a),device=a.device)[:,None],
                         n=NFFT,dim=0).abs().square()
  power[0] = 0
  peak = power.argmax(0)
  bins = torch.arange(len(power),device=a.device)[:,None]
  fraction = (power*((bins-peak).abs()<=1)).sum(0)/power.sum(0).clamp_min(1e-20)
  freq = torch.where((fraction>=.15)&(peak>=4)&(sine.std(0)>=.01),peak/NFFT,0)
  origin = torch.arange(N,device=a.device).repeat(2)
  neighbor = torch.as_tensor(NEIGHBORS.ravel(),device=a.device)
  edge = vector[:,neighbor]*vector[:,origin].conj()
  metrics = []
  for i in range(4):
    keep = (region[origin]==i)&(region[neighbor]==i)
    metrics.append(torch.stack((edge[:,keep].mean(0).abs().mean(),
                                edge[:,keep].angle().abs().mean())))
  return torch.stack((step.mean(0),step.abs().mean(0),vector.mean(0).abs(),
                     total[-1]/(2*np.pi),(total.amax(0)-total.amin(0))/(2*np.pi),
                     freq,z.angle(),z.abs()),dim=1),torch.stack(metrics)


def per_organism(h,theta,w,bias,region_id,pre,lines):
  t = len(h)
  origin = h[0]
  relative = h-origin
  offset = relative.mean(0)
  mean = origin+offset
  centered = relative-offset
  increment = h[1:]-h[:-1]
  parallel = centered@w
  plane = increment@w
  total = centered.square().mean((0,2))
  motion = increment.square().mean((0,2))
  endpoint = min(256,t//2)
  drift = relative[-endpoint:].mean(0)-relative[:endpoint].mean(0)
  lin_time = torch.linspace(-1,1,t,device=h.device)
  slope = (centered*lin_time[:,None,None]).mean(0)/lin_time.square().mean()*2/(t-1)
  logits = h@bias[:16]+bias[16]
  per_cell = torch.bmm(centered.permute(1,2,0),centered.transpose(0,1))/t
  covariances = {}
  for i in range(4):
    m = region_id==i
    covariances[f"dynamic_{i}"] = per_cell[m].mean(0)
    covariances[f"pooled_{i}"] = covariances[f"dynamic_{i}"]+covariance(mean[m])
    first = pre[:,m]-pre[0,m]
    a,b = relative[:t//2,m],relative[t//2:,m]
    covariances[f"early_{i}"] = covariance(first-first.mean(0))
    covariances[f"half1_{i}"] = covariance(a-a.mean(0))
    covariances[f"half2_{i}"] = covariance(b-b.mean(0))
  overall = per_cell.mean(0)
  pooled = overall+covariance(mean)
  _,vecs = torch.linalg.eigh(overall)
  pc = centered@vecs[:,-1:]
  spectral,acf,region_spectra,region_acf,valid_counts = spectra(h.flatten(1),region_id)
  association = coupling(torch.cat((h,pc),dim=2),theta)
  origins = torch.arange(N,device=h.device).repeat(2)
  adjacent = torch.as_tensor(NEIGHBORS.ravel(),device=h.device)
  edge_dist = rms(mean[origins]-mean[adjacent],1)
  # Chunk edges to keep peak GPU memory bounded.
  edge_dyn = torch.cat([vector_rho(centered[:,a],centered[:,b])
                        for a,b in zip(origins.split(128),adjacent.split(128))])
  edge_region = torch.where(region_id[origins]==region_id[adjacent],region_id[origins],-1)
  edges = torch.stack([torch.stack((edge_dist[edge_region==i].mean(),edge_dyn[edge_region==i].mean(),
                                   (total[origins[edge_region==i]]>=FLOOR**2).float().mean()))
                       for i in range(4)])
  lagged_lines = []
  for line in lines:
    series = centered[:,line]
    correlation = torch.stack([
      vector_rho(series[max(0,-lag):t-max(0,lag),:-1],
                 series[max(0,lag):t-max(0,-lag),1:])
      for lag in range(-12,13)
    ])
    lagged_lines.append(torch.nn.functional.pad(correlation,(0,8-len(line))))
  recurrence = torch.stack([rms(h[lag:]-h[:-lag],(0,2)) if lag<t else h.new_zeros(N)
                            for lag in RECURRENCE],dim=1)
  return dict(
    mean=mean,var=centered.square().mean(0),step_channel=rms(increment,0),slope=slope,
    activity=torch.stack((total.sqrt(),(parallel.square().mean(0)/16).sqrt(),
                          (total-parallel.square().mean(0)/16).clamp_min(0).sqrt(),
                          motion.sqrt(),(plane.square().mean(0)/16).sqrt(),
                          (motion-plane.square().mean(0)/16).clamp_min(0).sqrt(),
                          rms(h,(0,2))*4,rms(drift,1),logits.mean(0),logits.std(0,unbiased=False),
                          logits.sigmoid().std(0,unbiased=False)),dim=1),
    pca_cell=per_cell,pca_dynamic=overall,pca_pooled=pooled,
    spectral=spectral,acf=acf,regional_spectra=region_spectra,regional_acf=region_acf,
    valid_counts=valid_counts,coupling=association,edge_statistics=edges,
    recurrence=recurrence,
    lagged_lines=torch.stack(lagged_lines), **covariances,
  )
