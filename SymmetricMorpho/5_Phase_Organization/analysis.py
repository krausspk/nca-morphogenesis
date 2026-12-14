"""Circular statistics, frequency estimates and paired recovery metrics."""

import numpy as np
import torch

from core import DISTANCE, N, NEIGHBORS
from model import TAU, angular_difference


TOLERANCE = 0.10
DWELL = 64
METRICS = ("patch_absolute", "patch_aligned", "edge_error", "global_offset",
           "global_resultant", "patch_omega_difference", "background_omega_difference",
           "background_aligned")


def phase_maps(angles, aligned, reference, regions):
  # Each increment is bounded by 0.2 rad in the archived model. This is
  # exact unwrapping apart from floating-point rounding.
  a = angles.gather(2, aligned[None].expand(len(angles), -1, -1))
  increments = angular_difference(a[1:], a[:-1])
  omega = increments.mean(0)
  deviation = increments.std(0, unbiased=False)
  integrated = torch.cat((torch.zeros_like(a[:1]), increments.cumsum(0)))
  turns = integrated[-1] / TAU
  support = (integrated.amax(0)-integrated.amin(0)) / TAU
  relative = a - a[..., reference, None]
  c,s = relative.cos().mean(0), relative.sin().mean(0)
  maps = dict(phi=torch.atan2(s,c), R=(c.square()+s.square()).sqrt(),
              omega=omega, omega_sd=deviation, net_turns=turns, excursion_turns=support)
  summaries = {}
  for name, mask in regions.items():
    neighbor = NEIGHBORS.reshape(-1)
    origin = np.tile(np.arange(N), 2)
    both = mask[origin] & mask[neighbor]
    right,left = neighbor[both],origin[both]
    pair = angular_difference(a[...,right], a[...,left])
    edge_lock = (pair.cos().mean(0).square()+pair.sin().mean(0).square()).sqrt()
    summaries[name] = {
      "R": maps["R"][:,mask].mean(1),
      "frequency_spatial_sd": omega[:,mask].std(1, unbiased=False),
      "frequency_mean": omega[:,mask].mean(1),
      "frequency_temporal_sd": deviation[:,mask].mean(1),
      "edge_phase_gap": pair.abs().mean((0,2)),
      "edge_locking": edge_lock.mean(1),
      "edge_frequency_gap": (omega[:,right]-omega[:,left]).abs().mean(1),
      "fraction_full_rotation": (turns[:,mask].abs() >= 1).float().mean(1),
      "fraction_bounded_below_one_turn": (support[:,mask] < 1).float().mean(1),
      "fraction_positive_net_rotation": (turns[:,mask] >= 1).float().mean(1),
      "fraction_negative_net_rotation": (turns[:,mask] <= -1).float().mean(1),
    }
  return maps, summaries


def patch_geometry(patches, distance_to_j, device):
  distance = DISTANCE[patches].min(1)
  near_patch = distance == 0
  far = (distance_to_j >= 8) & (distance >= 3)
  neighbors = torch.as_tensor(NEIGHBORS.ravel(), device=device)
  origins = torch.arange(N, device=device).repeat(2)
  cut = near_patch[:, NEIGHBORS.ravel()] != near_patch[:, np.tile(np.arange(N),2)]
  return (torch.as_tensor(distance, device=device), torch.as_tensor(far, device=device),
          origins, neighbors, torch.as_tensor(cut, device=device))


def paired_angles(angles, control, patches, distance_to_j, example):
  """Compare with the same control at every time, allowing a common offset."""
  device = angles.device
  distance, ref, origins, neighbors, cut = patch_geometry(patches, distance_to_j, device)
  patch = torch.as_tensor(patches, device=device)[None].expand(len(angles),-1,-1)
  radial_bins = int(distance.max())+1
  shell_counts = torch.zeros(len(patches),radial_bins,device=device).scatter_add_(
    1,distance,torch.ones_like(distance, dtype=torch.float32))
  vectors, radial, fields = [], [], []
  previous = torch.zeros_like(angles[0])
  for start in range(0,len(angles),128):
    part = angular_difference(angles[start:start+128], control[start:start+128])
    c = (part.cos()*ref).sum(2)/ref.sum(1)
    s = (part.sin()*ref).sum(2)/ref.sum(1)
    offset = torch.atan2(s,c)
    resultant = (c.square()+s.square()).sqrt()
    aligned = angular_difference(part, offset[...,None]).abs()
    raw = part.abs().gather(2, patch[start:start+len(part)]).mean(2)
    local = aligned.gather(2, patch[start:start+len(part)]).mean(2)
    edge = (angular_difference(part[...,neighbors], part[...,origins]).abs()*cut).sum(2)/cut.sum(1)
    increment = angular_difference(part, torch.cat((previous[None],part[:-1])))
    if start == 0:
      # Time zero is an intervention, with no intervening dynamical update.
      increment[0].zero_()
    previous = part[-1]
    delta_patch = increment.gather(2,patch[start:start+len(part)]).mean(2)
    delta_bg = (increment*ref).sum(2)/ref.sum(1)
    bg_aligned = (aligned*ref).sum(2)/ref.sum(1)
    vectors.append(torch.stack((raw,local,edge,offset,resultant,delta_patch,delta_bg,bg_aligned),dim=2))
    shell = aligned.new_zeros(len(part),len(patches),radial_bins)
    shell.scatter_add_(2,distance[None].expand(len(part),-1,-1),aligned)
    radial.append((shell/shell_counts.clamp_min(1)).cpu().numpy())
    if example:
      fields.append(aligned[:,0].cpu().numpy())
  raid = np.concatenate(radial,axis=0)
  samples = (shell_counts.cpu().numpy() > 0).astype(np.int16)
  return (torch.cat(vectors).cpu().numpy().transpose(1,0,2), raid.sum(axis=1),
          samples.sum(axis=0), np.concatenate(fields) if fields else None)


def first_run(mask, dwell=DWELL):
  if mask.shape[1] < dwell:
    return np.full(len(mask),-1,dtype=np.int16)
  sums = np.pad(mask.cumsum(axis=1), ((0,0),(1,0)))
  success = (sums[:,dwell:]-sums[:,:-dwell]) == dwell
  return np.where(success.any(1),success.argmax(1),-1).astype(np.int16)


def first_failure(errors):
  bad = errors > 0
  return np.where(bad.any(1), bad.argmax(1),-1).astype(np.int16)


def intervention_summary(error, quality, values):
  f = first_failure(error)
  first = first_run((values[...,1]<=TOLERANCE)&(values[...,2]<=TOLERANCE))
  absolute = first_run((values[...,0]<=TOLERANCE)&(values[...,2]<=TOLERANCE))
  stable = (values[:,-DWELL:,1:3]<=TOLERANCE).all((1,2))
  abs_stable = ((values[:,-DWELL:,0]<=TOLERANCE)&(values[:,-DWELL:,2]<=TOLERANCE)).all(1)
  phase = np.exp(1j*values[:,-DWELL:,3]).mean(1)
  result = {
    "n": len(error), "uninterrupted_exact": int((f<0).sum()), "exact_end": int((error[:,-1]==0).sum()),
    "within_two_end": int((error[:,-1]<=2).sum()),
    "first_error_median": float(np.median(f[f>=0])) if (f>=0).any() else None,
    "soft_iou_end": float(quality[:,-1].mean()),
    "recovered_relative": int((first>=0).sum()),
    "first_relative_median": float(np.median(first[first>=0])) if (first>=0).any() else None,
    "relative_final64": int(stable.sum()), "recovered_absolute": int((absolute>=0).sum()),
    "absolute_final64": int(abs_stable.sum()),
    "relative_with_offset_final64": int((stable & ~abs_stable & (np.abs(np.angle(phase))>TOLERANCE)
                                        & (np.abs(phase)>=0.99)
                                        & (values[:,-DWELL:,4].min(1)>=0.99)
                                        & (values[:,-DWELL:,7].max(1)<=TOLERANCE)).sum()),
    "mean_absolute_global_offset_last64": float(np.abs(np.angle(phase)).mean()),
    "mean_late_patch_speed_difference_abs": float(np.abs(values[:,-DWELL:,5].mean(1)).mean()),
    "mean_late_bg_speed_difference_abs": float(np.abs(values[:,-DWELL:,6].mean(1)).mean()),
    "late_patch_aligned": float(values[:,-DWELL:,1].mean()),
    "late_patch_edge_error": float(values[:,-DWELL:,2].mean()),
    "late_background_aligned": float(values[:,-DWELL:,7].mean()),
  }
  return result,f,first,absolute
