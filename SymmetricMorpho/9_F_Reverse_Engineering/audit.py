"""Check archived F controls and the fused update against the original rule."""

from pathlib import Path

import numpy as np
import torch

from model import TAU
from stencil import EquivalentStep
from sweep import load_model, PROBES


@torch.inference_mode()
def audit():
  model = load_model("cuda")
  with np.load(Path("runs/sweep/anchors.npz")) as raw:
    anchor = dict(raw)
  h,a = (torch.as_tensor(anchor[k],device="cuda") for k in ("h","theta"))
  hs,asham = h.clone(),a.clone()
  asham[:,0,0] = (asham[:,0,0]+0).remainder(TAU)
  for t in range(anchor["errors"].shape[1]):
    torch.testing.assert_close(h,hs,rtol=0,atol=0)
    torch.testing.assert_close(a,asham,rtol=0,atol=0)
    if t in PROBES:
      j = PROBES.index(t)
      for k,actual in (("control_h",h),("control_theta",a)):
        torch.testing.assert_close(actual,torch.as_tensor(anchor[k][:,j],device="cuda"),rtol=0,atol=0)
    if t+1<anchor["errors"].shape[1]:
      h,a = model.step(h,a)
      hs,asham = model.step(hs,asham)
  print(f"Control/SHAM exact in h and theta at all {t+1} times on {len(h)} F anchors")

  h,a = (torch.as_tensor(anchor[k][:2],device="cuda") for k in ("h","theta"))
  a[:,5,7] = (a[:,5,7]+np.pi/2).remainder(TAU)
  step = EquivalentStep(model)
  hf,af = h.clone(),a.clone()
  for _ in range(32):
    h,a = model.step(h,a)
    hf,af = step(hf,af)
    torch.testing.assert_close(h,hf,rtol=0,atol=0)
    torch.testing.assert_close(a,af,rtol=0,atol=0)
  print("Fused/original h and theta bitwise identical after 32 successive updates on two pulsed anchors")


if __name__=="__main__":
  audit()
