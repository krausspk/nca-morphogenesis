"""Illustrative R1 probability frames, using first fixed test example per pose."""

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiment import cohort,TEST_SEED
from model import SteerableNCA,TAU
from targets import targets,offsets


@torch.inference_mode()
def main():
  torch.set_num_threads(2)
  started = time.perf_counter()
  selected = json.loads((ROOT/'selection.json').read_text())['runs']['R1']
  checkpoint = ROOT/'runs'/'R1'/'best.pt'
  assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==selected['sha256']
  data = cohort(64,TEST_SEED)
  ids = torch.stack([torch.where(data['pose']==k)[0][0] for k in range(4)])
  h = data['h'][ids].repeat(4,1,1,1)
  pos,pose,z = [data[key][ids].repeat((4,)+(1,)*(data[key].ndim-1)) for key in ('pos','pose','z')]
  sigmas = torch.tensor([0,5,10,15],device='cuda').repeat_interleave(4)
  a = (pose[:,None,None]*TAU/4+sigmas[:,None,None]*(TAU/360)*z).remainder(TAU)
  a0 = a.clone()
  model = SteerableNCA('B').cuda().eval()
  model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True),strict=True)
  bank = targets(pos,offsets('cuda'),4).bool()
  goal = bank[torch.arange(16,device='cuda'),pose]
  probabilities = torch.empty(257,16,24,24,device='cuda')
  errors = torch.empty(257,16,device='cuda',dtype=torch.int16)
  for t in range(257):
    if t:
      h,a = model.step(h,a)
    assert torch.equal(a,a0)
    p = model.logits(h).sigmoid()
    probabilities[t] = p
    errors[t] = ((p>=.5)!=goal).sum((1,2))
  torch.cuda.synchronize()
  dest = ROOT/'videos'
  np.savez_compressed(dest/'R1_frames.npz',p=probabilities.cpu().numpy().reshape(257,4,4,24,24),
    errors=errors.cpu().numpy().reshape(257,4,4),pos=pos[:4].cpu().numpy(),
    pose=pose[:4].cpu().numpy(),organism_ids=ids.cpu().numpy(),sigma_degrees=[0,5,10,15])
  metadata = dict(checkpoint_sha256=selected['sha256'],selected_update=selected['update'],
    seed=TEST_SEED,pose_seed=TEST_SEED+2000000,z_seed=TEST_SEED+2,
    examples='First test-set organism per pose, chosen without looking at outcome',
    organism_ids=ids.cpu().tolist(),seed_positions=pos[:4].cpu().tolist(),
    phi_degrees=[0,90,180,270],sigma_degrees=[0,5,10,15],
    all_angles_bitwise_frozen=True,steps=256,illustrative_trajectories=16,
    elapsed_seconds=time.perf_counter()-started,
    note='Additional visualization only; original training/test results unchanged.')
  (dest/'R1_video_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
  print(json.dumps(metadata,indent=2))


if __name__=='__main__':
  main()
