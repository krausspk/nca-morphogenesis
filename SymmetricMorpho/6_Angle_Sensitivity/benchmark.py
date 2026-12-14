"""Check stencil equivalence and measure branch throughput on the research GPU."""

from pathlib import Path
import time

import numpy as np
import torch

from core import move
from experiment import Sweep, load_model, write_json
from stencil import EquivalentStep
from targets import offsets, targets


@torch.no_grad()
def main():
  torch.set_num_threads(2)
  run = Path("runs/pilot_v1")
  model = load_model("cuda")
  fused = EquivalentStep(model)
  with np.load(run/"anchors.npz") as source:
    h,a,pos = (torch.as_tensor(source[k],device="cuda") for k in ("h","theta","pos"))
  expected_h,expected_a = h.clone(),a.clone()
  for _ in range(256):
    expected_h,expected_a = model.step(expected_h,expected_a)
    h,a = fused(h,a)
    torch.testing.assert_close(h,expected_h,atol=0,rtol=0)
    torch.testing.assert_close(a,expected_a,atol=0,rtol=0)
  print("256 updates, full state bitwise equal.",flush=True)
  with np.load(run/"anchors.npz") as source:
    h,a,pos = (torch.as_tensor(source[k],device="cuda") for k in ("h","theta","pos"))
  coordinates = offsets("cuda")
  metrics = {}
  for batch in (128,256,512,1024):
    ids = np.arange(batch) % len(pos)
    relative = np.arange(batch)//len(pos)
    actual = torch.as_tensor(move(relative[:,None],pos[ids].cpu().numpy()),device="cuda")
    targets_b = targets(pos[ids],coordinates,1)[:,0].bool()
    result = None
    for name,step in (("original",None),("fused",fused)):
      worker = Sweep(model,batch,"cuda",True,step)
      worker.evaluate(h[ids],a[ids],targets_b,actual,np.pi,8)
      torch.cuda.synchronize()
      start = time.monotonic()
      values = worker.evaluate(h[ids],a[ids],targets_b,actual,np.pi,128)[128]
      elapsed = time.monotonic()-start
      if result is None:
        result = values
      else:
        np.testing.assert_array_equal(result,values)
      metrics[f"{batch}.{name}"] = {"seconds":elapsed,"branch_updates_per_second":128*batch/elapsed}
      print(batch,name,elapsed,flush=True)
      del worker
  write_json(run/"benchmark.json",metrics)


if __name__=="__main__":
  main()
