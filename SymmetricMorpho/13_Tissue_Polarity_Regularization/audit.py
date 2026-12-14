"""Calibrate loss scales once, audit gradients/equivariance, benchmark 30 updates."""

import copy
from pathlib import Path
import time

import numpy as np
import torch

from baseline_train import Trainer as ReferenceTrainer
from model import TAU, angular_difference, rotate
from protocol import draw, prescribed, morphology_loss, rotate_position
from targets import offsets
from train import Trainer, penalties, load_model, weight_hash, write_json


def rollout(model,h,a,pos,pose):
  increments,snapshots,angles = [],[],[]
  hook = model.update.register_forward_hook(lambda module,args,out: increments.append(.2*out[...,16].tanh()))
  for t in range(1,49):
    h,a = model.step(h,a)
    angles.append(a)
    if t in (32,36,40,44,48):
      snapshots.append(model.logits(h))
  hook.remove()
  target = prescribed(pos,pose,offsets(h.device))
  motion,anchor = penalties(torch.stack(increments),torch.stack(angles),pose*TAU/4,target)
  return morphology_loss(torch.stack(snapshots,dim=1),target),motion,anchor


def gradient(term,model):
  grads = torch.autograd.grad(term,tuple(model.parameters()),retain_graph=True,allow_unused=True)
  return torch.cat([g.flatten() if g is not None else torch.zeros_like(p).flatten()
                    for g,p in zip(grads,model.parameters())]).detach()


def run():
  torch.set_num_threads(2)
  model = load_model()
  data = torch.Generator(device="cuda").manual_seed(135710)
  poses = torch.Generator(device="cuda").manual_seed(2135710)
  calibration = []
  for _ in range(4):
    h,a,pos,pose = draw(8,"cuda",data,poses,balanced=True)
    losses = rollout(model,h,a,pos,pose)
    grads = [gradient(term,model) for term in losses]
    calibration.append(dict(loss=[float(term) for term in losses],
      gradient_norm=[float(g.norm()) for g in grads],
      gradient_cosine_to_morph=[float(torch.dot(grads[0],g)/(grads[0].norm()*g.norm()).clamp_min(1e-30))
                              for g in grads]))
  values = np.mean([r["loss"] for r in calibration],axis=0)
  norms = np.mean([r["gradient_norm"] for r in calibration],axis=0)
  ratios = .01*norms[1:]/max(norms[0],1e-30)
  factor = 1.
  reason = "Keep the suggested doses; weighted gradient norms are not separated from morphology by two orders of magnitude."
  if ratios.max()>100:
    factor = float(10**np.floor(np.log10(10/ratios.max())))
    reason = "One common downward correction: the largest weighted gradient exceeds morphology by at least two orders. Bring it to at most ten times the morphology norm."
  elif ratios.max()<.01:
    factor = float(min(100.,10**np.ceil(np.log10(1/ratios.max()))))
    reason = "One common upward correction: both weighted gradients are over two orders below morphology."
  lm=la=.01*factor
  write_json(Path("calibration.json"),dict(seed=135710,batches=4,batch_size=8,
    initial_lambda_m=.01,initial_lambda_a=.01,lambda_m=lm,lambda_a=la,
    common_factor=factor,reason=reason,term_order=["morphology","motion","anchor"],
    mean_losses=values.tolist(),mean_gradient_norms=norms.tolist(),
    initial_weighted_gradient_ratios=ratios.tolist(),
    final_weighted_gradient_norms=[float(norms[0]),float(lm*norms[1]),float(la*norms[2])],
    batches_raw=calibration))

  # Check periodicity and spatial restriction on independent leaf tensors.
  theta = torch.randn(3,8,24,24,device="cuda",requires_grad=True)
  inc = (theta*.02).clone()
  phi = torch.arange(8,device="cuda")%4*TAU/4
  target = prescribed(torch.arange(8,device="cuda"),torch.arange(8,device="cuda")%4,offsets("cuda"))
  m,a = penalties(inc,theta,phi,target)
  m2,a2 = penalties(inc,theta+TAU,phi+TAU,target)
  torch.testing.assert_close(m,m2,atol=0,rtol=0)
  torch.testing.assert_close(a,a2,atol=1e-6,rtol=0)
  g, = torch.autograd.grad(a,theta,retain_graph=True)
  assert torch.count_nonzero(g[:,target.bool()])==0 and g.abs().sum()>0
  assert torch.autograd.grad(m,theta)[0].abs().sum()>0
  inc_check = torch.tensor([.05,-.05],device="cuda")
  old = torch.tensor([TAU-.01,.01],device="cuda")
  new = (old+inc_check).remainder(TAU)
  assert (new-old).abs().max()>6
  torch.testing.assert_close(angular_difference(new,old),inc_check,atol=6e-7,rtol=0)
  # Repeat entries along batch/cell-independent time axis: means must not change.
  m3,a3 = penalties(inc.repeat(2,1,1,1),theta.repeat(2,1,1,1),phi,target)
  torch.testing.assert_close(m,m3)
  torch.testing.assert_close(a,a3)

  # All terms and raw gradients commute with complete geometric rotations.
  h,angle,pos,pose = draw(8,"cuda",data,poses,balanced=True)
  ref = rollout(model,h,angle,pos,pose)
  reference_grad = [gradient(term,model) for term in ref]
  rotations = {}
  with torch.no_grad():
    x,b = h,angle
    history = []
    for _ in range(32):
      x,b = model.step(x,b)
      history.append((x,b,model.logits(x)))
  for k in range(4):
    hh,aa = rotate(h,angle,k)
    pp = rotate_position(pos,k)
    kk = (pose+k)%4
    expected_goal = prescribed(pos,pose,offsets("cuda")).rot90(k,(1,2))
    assert torch.equal(prescribed(pp,kk,offsets("cuda")),expected_goal)
    values = rollout(model,hh,aa,pp,kk)
    grad = [gradient(term,model) for term in values]
    errors = [float((a-b).abs()) for a,b in zip(values,ref)]
    rel = [float((a-b).norm()/b.norm().clamp_min(1e-20)) for a,b in zip(grad,reference_grad)]
    maxima = torch.zeros(3,device="cuda")
    with torch.no_grad():
      for oh,ot,ol in history:
        hh,aa = model.step(hh,aa)
        eh,ea = rotate(oh,ot,k)
        maximum = torch.stack(((hh-eh).abs().max(),angular_difference(aa,ea).abs().max(),
                               (model.logits(hh)-ol.rot90(k,(1,2))).abs().max()))
        maxima = torch.maximum(maxima,maximum)
    rotations[str(90*k)] = dict(loss_abs_errors=errors,gradient_relative_errors=rel,
                               trajectory_max_errors=maxima.tolist())
    assert max(errors)<1e-4 and max(rel)<.03 and float(maxima.max())<.002,rotations
  # The K arm must reproduce the inherited morphology-only optimizer.
  first,second = load_model(),load_model()
  reference = ReferenceTrainer(first,capture=False)
  reference.optimizer.param_groups[0]["lr"] = .0001
  control = Trainer(second,capture=False)
  for _ in range(4):
    h,aa,pos,pose = draw(8,"cuda",data,poses)
    target = prescribed(pos,pose,offsets("cuda"))
    reference.step(h,aa,target)
    control.step(h,aa,pos,pose)
    assert weight_hash(first)==weight_hash(second)
  control.close()
  # Performance and finiteness for the most expensive MA arm.
  model = load_model()
  trainer = Trainer(model,lm,la)
  initial = weight_hash(model)
  snap = copy.deepcopy(dict(model=model.state_dict(),optimizer=trainer.optimizer.state_dict(),
                            data=data.get_state(),pose=poses.get_state()))
  h,aa,pos,pose = draw(8,"cuda",data,poses)
  trainer.step(h,aa,pos,pose)
  next_hash = weight_hash(model)
  resumed_model = load_model()
  resumed = Trainer(resumed_model,lm,la)
  resumed_model.load_state_dict(snap["model"])
  resumed.restore_optimizer(snap["optimizer"])
  data.set_state(snap["data"])
  poses.set_state(snap["pose"])
  h,aa,pos,pose = draw(8,"cuda",data,poses)
  resumed.step(h,aa,pos,pose)
  assert next_hash==weight_hash(resumed_model)
  resumed.close()
  model.load_state_dict(snap["model"])
  trainer.restore_optimizer(snap["optimizer"])
  assert weight_hash(model)==initial
  torch.cuda.reset_peak_memory_stats()
  torch.cuda.synchronize()
  before = time.perf_counter()
  for _ in range(30):
    h,aa,pos,pose = draw(8,"cuda",data,poses)
    trainer.step(h,aa,pos,pose)
  torch.cuda.synchronize()
  elapsed = time.perf_counter()-before
  assert torch.isfinite(trainer.losses).all() and trainer.gradnorm.isfinite()
  write_json(Path("audit.json"),dict(periodicity=True,modulo=True,normalized_means=True,
    anchor_gradient_zero_inside_F=True,penalty_gradients_nonzero=True,rotations=rotations,
    K_reference_bitwise=True,resume_bitwise=True,
    smoke=dict(updates=30,seconds=elapsed,seconds_per_update=elapsed/30,
      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,arm="MA",
      proceed=elapsed/30<.2,losses=trainer.losses.cpu().tolist())))
  trainer.close()
  print("Audit and gradient calibration completed",calibration,lm,la,elapsed/30,flush=True)


if __name__=="__main__":
  run()
