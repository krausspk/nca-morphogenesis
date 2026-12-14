"""Exactly32 independent early trajectories, t0..6; two-space Python indent."""
import time
import json
import hashlib
import traceback
import numpy as np
import torch
from prepare import ROOT,sha,write,CHECKPOINT,BASIS
from model import SteerableNCA
from protocol import draw,canonical_indices,prescribed
from targets import offsets

def main():
  assert not (ROOT/'RUN_STARTED.json').exists(),'No automatic reruns'
  start=time.perf_counter();plan=json.loads((ROOT/'plan.json').read_text())
  source=ROOT.parent/'20_Frozen_Robustness_From_Scratch';old=ROOT.parent/'25_Hidden_Morphogenetic_Fields'
  assert sha(source/'runs/R1/best.pt')==CHECKPOINT and sha(old/'pca_basis.npz')==BASIS
  assert json.loads((source/'selection.json').read_text())['runs']['R1']['update']==2500
  hashes={name:sha(ROOT/name) for name in ('model.py','protocol.py','targets.py')}
  assert all(value==sha(source/name) for name,value in hashes.items())
  basis=np.load(old/'pca_basis.npz');assert np.allclose(basis['eigenvectors'].T@basis['eigenvectors'],np.eye(16),atol=1e-12)
  torch.set_num_threads(2);device='cuda'
  model=SteerableNCA('B').to(device);model.load_state_dict(torch.load(source/'runs/R1/best.pt',map_location=device,weights_only=True));model.eval();model.requires_grad_(False)
  before={k:v.cpu().clone() for k,v in model.state_dict().items()}
  assert np.array_equal(basis['readout_w'],before['readout.weight'].numpy().reshape(16)) and float(basis['readout_b'])==float(before['readout.bias'][0])
  pos=torch.arange(576,device=device);pose=torch.zeros_like(pos);idx=canonical_indices(pos.cpu().numpy(),pose.cpu().numpy())
  coords=offsets('cpu')[0].numpy();ti=(coords[0]%24)*24+coords[1]%24;mask=np.zeros(576,bool);mask[ti]=True
  assert mask.sum()==20 and mask[552] and not mask[0]
  assert bool((prescribed(pos,pose,offsets(device)).flatten(1).gather(1,torch.tensor(idx,device=device))==torch.tensor(mask,device=device)).all())
  write('audit.json',dict(passed=True,checkpoint_sha256=CHECKPOINT,basis_sha256=BASIS,plan_sha256=sha(ROOT/'plan.json'),source_hashes=hashes,
    original_w_b=True,orthonormal_basis=True,geometry_all576_seeds=True,torch=torch.__version__,cuda_visible_devices=__import__('os').environ.get('CUDA_VISIBLE_DEVICES')))
  write('RUN_STARTED.json',dict(organisms=32,max_time=6,plan_sha256=sha(ROOT/'plan.json')))
  full_h=np.empty((32,7,24,24,16),dtype='float32');logits=np.empty((32,7,24,24),dtype='float32');records=[];hashes0=[]
  for begin in range(0,32,8):
    hs=[];ps=[]
    for i in range(begin,begin+8):
      rng=torch.Generator(device=device).manual_seed(271000+i)
      h,a,p,k=draw(1,device,rng,torch.Generator(device=device).manual_seed(1271000+i),zero=True)
      assert not bool(a.any()) and h.shape==(1,24,24,16)
      hs.append(h);ps.append(p);hhash=hashlib.sha256(h.cpu().numpy().tobytes()).hexdigest();hashes0.append(hhash)
      records.append(dict(organism=i,data_seed=271000+i,seed_position=int(p[0]),h0_sha256=hhash,predictor_split='fit' if i<16 else 'validation' if i<24 else 'test'))
    h=torch.cat(hs);pos=torch.cat(ps);a=torch.zeros((8,24,24),device=device);a0=a.clone()
    gather=torch.tensor(canonical_indices(pos.cpu().numpy(),np.zeros(8,int)),device=device)
    with torch.inference_mode():
      for t in range(7):
        if t:
          h,a=model.step(h,a)
        assert torch.equal(a,a0) and bool(torch.isfinite(h).all())
        ll=model.logits(h);assert bool(torch.isfinite(ll).all())
        full_h[begin:begin+8,t]=h.reshape(8,576,16).gather(1,gather[...,None].expand(-1,-1,16)).reshape(8,24,24,16).cpu().numpy()
        logits[begin:begin+8,t]=ll.flatten(1).gather(1,gather).reshape(8,24,24).cpu().numpy()
    print('BATCH',begin,'complete',begin+8,flush=True)
  assert len(set(hashes0))==32 and all(torch.equal(v,model.state_dict()[k].cpu()) for k,v in before.items())
  assert sha(source/'runs/R1/best.pt')==CHECKPOINT and sha(old/'pca_basis.npz')==BASIS
  np.savez_compressed(ROOT/'raw_early.npz',h=full_h,logits=logits,target_mask=mask.reshape(24,24),target_indices=ti,target_rowcol=coords,times=np.arange(7),
    seed_positions=np.array([v['seed_position'] for v in records]),data_seeds=np.arange(271000,271032),h0_sha256=np.array(hashes0))
  write('organisms.json',records)
  write('simulation.json',dict(complete=True,organisms=32,max_time=6,theta_all_steps_bitwise=True,nca_weights_bitwise_unchanged=True,unique_h0=32,
    raw_sha256=sha(ROOT/'raw_early.npz'),plan_sha256=sha(ROOT/'plan.json'),elapsed_seconds=time.perf_counter()-start))
  print('COMPLETE',time.perf_counter()-start,flush=True)

if __name__=='__main__':
  try:
    main()
  except Exception as exc:
    write('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()))
    raise
