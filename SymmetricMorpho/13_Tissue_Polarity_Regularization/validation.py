"""Balanced prescribed-pose validation, with alternate poses only as diagnostics."""

import numpy as np
import torch

from model import angular_difference
from protocol import POSE_OFFSET, draw, prescribed
from targets import targets, offsets


def region_masks(target):
  near = target.roll(1,1)|target.roll(-1,1)|target.roll(1,2)|target.roll(-1,2)
  return (target,near&~target,~(target|near))


@torch.inference_mode()
def assess(model,n=64,seed=125730,device="cuda"):
  if n%8:
    raise ValueError("Use multiples of eight for balanced four-pose validation")
  data_rng = torch.Generator(device=device).manual_seed(seed)
  pose_rng = torch.Generator(device=device).manual_seed(seed+POSE_OFFSET)
  coordinates = offsets(device)
  error_parts,iou_parts,poses,confusion_parts,motion_parts = [],[],[],[],[]
  for begin in range(0,n,8):
    h,a,pos,pose = draw(8,device,data_rng,pose_rng,balanced=True)
    target = prescribed(pos,pose,coordinates).bool()
    bank = targets(pos,coordinates,4).bool()
    masks = region_masks(target)
    denom = torch.stack([m.sum((1,2)) for m in masks],dim=1)
    motion = h.new_zeros(8,3,2)
    errors,quality,alternate = [],[],[]
    for t in range(49):
      p = model.logits(h).sigmoid()
      errors.append(((p>=.5)!=target).sum((1,2)))
      quality.append((p*target).sum((1,2))/(target.sum((1,2))+(p*~target).sum((1,2))))
      alternate.append(((p[:,None]>=.5)!=bank).sum((2,3)))
      if t<48:
        hh,aa = model.step(h,a)
        if t>=31:
          dh = (hh-h).square().mean(3)
          da = angular_difference(aa,a).square()
          motion[...,0] += torch.stack([(dh*m).sum((1,2)) for m in masks],dim=1)/denom
          motion[...,1] += torch.stack([(da*m).sum((1,2)) for m in masks],dim=1)/denom
        h,a = hh,aa
    error_parts.append(torch.stack(errors,dim=1).cpu().numpy())
    iou_parts.append(torch.stack(quality,dim=1).cpu().numpy())
    poses.append(pose.cpu().numpy())
    confusion_parts.append(torch.stack(alternate,dim=1).cpu().numpy())
    motion_parts.append((motion/17).sqrt().cpu().numpy())
  e,q,phi,alt,motion = [np.concatenate(z) for z in
                       (error_parts,iou_parts,poses,confusion_parts,motion_parts)]

  def group(mask):
    exact = e[mask]==0
    first = exact.any(1)
    wrong = (alt[mask,48].min(1)==0)&~exact[:,48]
    return dict(samples=int(mask.sum()),formed48=int(first.sum()),exact48=int(exact[:,48].sum()),
      continuous32_48=int(exact[:,32:49].all(1).sum()),
      first_exact_median=float(np.median(exact[first].argmax(1))) if first.any() else None,
      mean_iou32_48=float(q[mask,32:49].astype(np.float64).mean()),
      mean_errors48=float(e[mask,48].mean()),wrong_pose_exact48=int(wrong.sum()))
  result = group(np.ones(n,bool))
  result.update(seed=seed,per_pose={str(k*90):group(phi==k) for k in range(4)},
    regional_step_rms=motion.mean(0).tolist(),regions=("Figur","Rand","Hintergrund"))
  return result
