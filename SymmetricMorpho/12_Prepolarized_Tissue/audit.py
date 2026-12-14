"""Check all four prescribed poses, C4 trajectories, resume and a 50-update smoke."""

import copy
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import SteerableNCA, SIZE, TAU, angular_difference, initial, rotate
from protocol import draw, prescribed, morphology_loss, rotate_position, canonical_indices
from targets import offsets, targets, loss, GLYPH
from train import Trainer, weight_hash, write_json


@torch.inference_mode()
def equivariance(dtype):
  model = SteerableNCA().cuda().to(dtype).eval()
  rng = torch.Generator(device="cuda").manual_seed(125701)
  h,a,pos = initial(4,"cuda","fixed",rng)
  h,a = h.to(dtype),a.to(dtype)
  a = a+torch.arange(4,device="cuda",dtype=dtype)[:,None,None]*TAU/4
  pose = torch.arange(4,device="cuda")
  goal = prescribed(pos,pose,offsets("cuda"))
  trajectory = []
  x,angle = h,a
  for _ in range(32):
    x,angle = model.step(x,angle)
    trajectory.append((x,angle,model.logits(x)))
  results = {}
  for k in range(4):
    x,angle = rotate(h,a,k)
    moved = rotate_position(pos,k)
    target = prescribed(moved,(pose+k)%4,offsets("cuda"))
    assert torch.equal(target,goal.rot90(k,(1,2)))
    assert torch.equal(x[:,:,:,:4].sum(3).flatten(1).argmax(1),moved)
    maximum = torch.zeros(3,device="cuda",dtype=dtype)
    for original_h,original_a,original_logit in trajectory:
      x,angle = model.step(x,angle)
      expected_h,expected_a = rotate(original_h,original_a,k)
      residual = torch.stack(((x-expected_h).abs().max(),
        angular_difference(angle,expected_a).abs().max(),
        (model.logits(x)-original_logit.rot90(k,(1,2))).abs().max()))
      maximum = torch.maximum(maximum,residual)
    results[str(k*90)] = dict(zip(("h","theta","logits"),maximum.tolist()))
  limit = 1e-4 if dtype==torch.float32 else 1e-10
  assert max(max(x.values()) for x in results.values())<limit,results
  return results


def geometry_check():
  coords = offsets("cuda")
  pos = torch.arange(SIZE**2,device="cuda")
  for pose in range(4):
    phi = torch.full_like(pos,pose)
    original = prescribed(pos,phi,coords)
    assert (original.sum((1,2))==20).all()
    for k in range(4):
      goal = prescribed(rotate_position(pos,k),(phi+k)%4,coords)
      assert torch.equal(goal,original.rot90(k,(1,2)))
    index = canonical_indices(pos.cpu().numpy(),phi.cpu().numpy())
    canonical = original.flatten(1).gather(1,torch.as_tensor(index,device="cuda"))
    expected = targets(torch.zeros_like(pos),coords,1)[:,0].flatten(1)
    assert torch.equal(canonical,expected)
  raw = np.array([[int(c) for c in row] for row in GLYPH])
  coordinates = np.argwhere(raw)-4
  for pose in range(4):
    r,c = coordinates.T
    for _ in range(pose):
      r,c = -c,r
    expected = np.zeros((SIZE,SIZE))
    expected[(r+12)%SIZE,(c+12)%SIZE] = 1
    goal = prescribed(torch.tensor([12*24+12],device="cuda"),torch.tensor([pose],device="cuda"),coords)
    np.testing.assert_array_equal(goal.cpu().numpy()[0],expected)
  fig,axes = plt.subplots(1,4,figsize=(12,3.7),constrained_layout=True)
  for k,ax in enumerate(axes):
    goal = prescribed(torch.tensor([12*24+12],device="cuda"),torch.tensor([k],device="cuda"),coords)
    ax.imshow(goal.cpu().numpy()[0],cmap="Greys",vmin=0,vmax=1)
    ax.scatter([12],[12],marker="x",c="#b74631",s=55,label="Seedanker")
    ax.set(title=f"φ = {90*k}°",xticks=[0,12,23],yticks=[0,12,23])
    ax.legend(fontsize=7)
  fig.suptitle("Vorgegebenes F um denselben Seedanker · positive Vierteldrehung = torch.rot90(k=1)")
  fig.savefig("00_target_rotation.png",dpi=150)
  plt.close(fig)


def run():
  torch.set_num_threads(2)
  torch.manual_seed(125700)
  geometry_check()
  result = dict(equivariance_float32=equivariance(torch.float32),
                equivariance_float64=equivariance(torch.float64),
                geometry=dict(seed_positions=576,poses=4,joint_turns=4,exact=True,
                              rotation="relative (dr,dc) -> (-dc,dr), theta -> theta+pi/2"))
  rng1 = torch.Generator(device="cuda").manual_seed(125702)
  rng2 = torch.Generator(device="cuda").manual_seed(125702)
  pose_rng = torch.Generator(device="cuda").manual_seed(125703)
  h,a,pos = initial(8,"cuda","fixed",rng1)
  hh,aa,pp,pose = draw(8,"cuda",rng2,pose_rng,zero=True)
  assert torch.equal(h,hh) and torch.equal(a,aa) and torch.equal(pos,pp)
  target = prescribed(pp,pose,offsets("cuda"))
  random_logits = torch.randn(8,5,24,24,device="cuda",requires_grad=True)
  torch.testing.assert_close(morphology_loss(random_logits,target),loss(random_logits,target[:,None]),atol=0,rtol=0)
  result["zero_initialization_bitwise"] = True
  result["single_prescribed_pose_loss_bitwise"] = True
  # Mixed-pose batches retain the original h/seed stream.
  draw(8,"cuda",rng2,pose_rng)
  initial(8,"cuda","fixed",rng1)
  assert torch.equal(rng1.get_state(),rng2.get_state())
  first = SteerableNCA().cuda()
  second = SteerableNCA().cuda()
  second.load_state_dict(first.state_dict())
  eager = Trainer(first,capture=False)
  captured = Trainer(second,capture=True)
  assert weight_hash(first)==weight_hash(second)
  for _ in range(4):
    h,a,pos,pose = draw(8,"cuda",rng2,pose_rng)
    target = prescribed(pos,pose,offsets("cuda"))
    eager.step(h,a,target)
    captured.step(h,a,target)
    torch.testing.assert_close(eager.objective,captured.objective,atol=0,rtol=0)
    assert weight_hash(first)==weight_hash(second)
  snap = copy.deepcopy(dict(model=second.state_dict(),optimizer=captured.optimizer.state_dict(),
                            data=rng2.get_state(),pose=pose_rng.get_state()))
  h,a,pos,pose = draw(8,"cuda",rng2,pose_rng)
  captured.step(h,a,prescribed(pos,pose,offsets("cuda")))
  third = SteerableNCA().cuda()
  resumed = Trainer(third,capture=True)
  third.load_state_dict(snap["model"])
  resumed.restore_optimizer(snap["optimizer"])
  rng2.set_state(snap["data"])
  pose_rng.set_state(snap["pose"])
  h2,a2,p2,k2 = draw(8,"cuda",rng2,pose_rng)
  assert all(torch.equal(x,y) for x,y in zip((h,a,pos,pose),(h2,a2,p2,k2)))
  resumed.step(h2,a2,prescribed(p2,k2,offsets("cuda")))
  assert weight_hash(third)==weight_hash(second)
  result.update(graph_eager_bitwise=True,resume_bitwise=True,separate_pose_rng_verified=True)
  model = SteerableNCA().cuda()
  trainer = Trainer(model,capture=True)
  torch.cuda.reset_peak_memory_stats()
  torch.cuda.synchronize()
  before = time.perf_counter()
  counts = [0,0,0,0]
  for _ in range(50):
    h,a,pos,pose = draw(8,"cuda",rng2,pose_rng)
    counts = [x+int((pose==k).sum()) for k,x in enumerate(counts)]
    trainer.step(h,a,prescribed(pos,pose,offsets("cuda")))
  torch.cuda.synchronize()
  seconds = time.perf_counter()-before
  assert torch.isfinite(trainer.objective) and torch.isfinite(trainer.gradnorm)
  result["smoke"] = dict(updates=50,seconds=seconds,seconds_per_update=seconds/50,
    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,pose_counts=counts,
    final_loss=float(trainer.objective),final_gradnorm=float(trainer.gradnorm),
    proceed=seconds/50<.2,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
  write_json(Path("audit.json"),result)
  print(result,flush=True)


if __name__=="__main__":
  run()
