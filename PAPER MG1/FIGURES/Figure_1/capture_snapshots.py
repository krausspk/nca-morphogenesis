"""Measured Figure1 snapshots from the unchanged R1 checkpoint; no training."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'20_Frozen_Robustness_From_Scratch').exists())
sys.path.insert(0,str(PROJECT/'20_Frozen_Robustness_From_Scratch'))
from model import SteerableNCA
from targets import targets,offsets

@torch.inference_mode()
def main():
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  checkpoint=PROJECT/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt'
  sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
  assert sha=='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
  m=SteerableNCA('B').double();m.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True));m.eval().requires_grad_(False)
  source=np.load(PROJECT/'38_Seedless_Morphogenesis_and_Attractor_Discovery/confirmations.npz');ids=source['ids'].tolist();initial=source['initial'];standard=initial[ids.index('r0000')].copy();strong=initial[ids.index('r0331')].copy()
  # Exact archived Gaussian draws: sigma=.05, seed380000 and sigma=2, seed380011.
  for H,sigma,seed in [(standard,.05,380000),(strong,2.,380011)]:
    expected=(sigma*np.random.default_rng(seed).standard_normal((24,24,16))).astype(np.float32).astype(np.float64);assert np.array_equal(H,expected)
  seeded=standard.copy();seeded[12,12,:4]+=2
  h=torch.from_numpy(np.stack((standard,seeded,strong)));a=torch.zeros((3,24,24),dtype=torch.float64);times=[0,10,20,30,40];states=[];masks=[];probs=[];archive_times=source['times'].tolist();archive=source['states'];max_error=0.
  for t in range(257):
    if t in times:
      states.append(h.numpy().copy());masks.append((m.logits(h)>0).numpy());probs.append(m.logits(h).sigmoid().numpy())
    if t in archive_times:
      for j,id in [(0,'r0000'),(2,'r0331')]:
        error=float(abs(h[j].numpy()-archive[archive_times.index(t),ids.index(id)]).max());max_error=max(max_error,error);assert error<1e-8,(t,id,error)
    if t==40:
      target=targets(torch.tensor([12*24+12]),offsets('cpu'))[0,0].bool().numpy();assert np.array_equal(masks[-1][1],target)
    if t<256:
      h,a=m.step(h,a);assert not a.any()
  W=np.load(PROJECT/'35_Fixed_Point_Verification_and_Spectral_Stability/roots.npz')['W']
  stored=np.asarray(states);mask=np.asarray(masks)
  np.savez_compressed(HERE/'snapshots_DEF.npz',times=times,h=stored,mask=mask,probability=np.asarray(probs),organizer=np.array([12,12]),readout_weight=m.readout.weight.numpy(),readout_bias=m.readout.bias.numpy(),endpoint256=h.numpy())
  meta=dict(checkpoint_sha256=sha,times=times,dtype='float64',theta='identically0 and frozen',update='original synchronous deterministic model.step; no ongoing perturbation',display='binary logit>0; zero is white; original absolute row/column positions',d=dict(sigma=.05,seed=380000,Task38_id='r0000',organizer=False,black_counts=mask[:,0].sum((1,2)).tolist(),W_RMS_t40=float(np.sqrt(np.mean((stored[-1,0]-W)**2))),W_RMS_t256=float(np.sqrt(np.mean((h[0].numpy()-W)**2)))),e=dict(sigma=.05,seed=380000,paired_with_d=True,organizer=[12,12],insertion='add2 to channels0..3 only at t0',target_exact_t40=True,black_counts=mask[:,1].sum((1,2)).tolist()),f=dict(sigma=2,seed=380011,Task38_id='r0331',organizer=False,selection='illustrative previously float64-confirmed stationary nonwhite Gaussian run; first confirmed such run at sigma>=2',black_counts=mask[:,2].sum((1,2)).tolist(),known_long_horizon='Task38 stationary_nonwhite at10000; early snapshots need not yet be stationary'),archived_replay_max_absolute_error=max_error)
  meta['e']['Hamming_to_target']=(mask[:,1]!=target).sum((1,2)).tolist()
  difference=stored[0,1]-stored[0,0];assert np.array_equal(np.flatnonzero(np.any(difference!=0,axis=-1)),[300]) and np.array_equal(difference[12,12],np.r_[np.full(4,2.),np.zeros(12)])
  (HERE/'snapshots_DEF_provenance.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8');print(json.dumps(meta,indent=2))

if __name__=='__main__':
  main()
