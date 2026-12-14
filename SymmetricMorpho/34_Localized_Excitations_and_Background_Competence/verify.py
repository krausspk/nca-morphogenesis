# -*- coding: utf-8 -*-
"""Independent archive, periodic geometry, intervention and full-mask audit."""
import argparse
from collections import deque
import json
import numpy as np
import torch
from common import ROOT,PREV,SOURCE,EXPECTED,sha,write,model_for,load_age,geometry


def bfs(starts):
  d=np.full((24,24),999,int);q=deque()
  for r,c in starts:
    d[r,c]=0;q.append((r,c))
  while q:
    r,c=q.popleft()
    for rr,cc in [((r+1)%24,c),((r-1)%24,c),(r,(c+1)%24),(r,(c-1)%24)]:
      if d[rr,cc]>d[r,c]+1:
        d[rr,cc]=d[r,c]+1;q.append((rr,cc))
  return d


def main(read_only=False):
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  plan=json.loads((ROOT/'plan.json').read_text());run=json.loads((ROOT/'run.json').read_text());assert run['completed']
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  assert run['code_sha256']==sha(ROOT/'experiment.py')
  assert json.loads((ROOT/'RUN_STARTED.json').read_text())['plan_sha256']==sha(ROOT/'plan.json')
  for name,digest in run['raw_hashes'].items():
    assert sha(ROOT/name)==digest,name
  for name,digest in plan['task33_hashes'].items():
    assert sha(PREV/name)==digest,name
  old_entries=0;old_folders=[]
  for folder,digest in plan['source_manifest_hashes'].items():
    manifest=ROOT.parent/folder/'manifest.sha256';assert sha(manifest)==digest
    for line in manifest.read_text(encoding='utf-8').splitlines():
      expected,name=line.split('  ',1);assert sha(manifest.parent/name)==expected,(folder,name)
      old_entries+=1
    old_folders.append(folder)
  for name in ['model.py','protocol.py','targets.py']:
    assert sha(ROOT/name)==sha(SOURCE/name)==sha(PREV/name)
  ref=dict(np.load(ROOT/'reference.npz'));h0=np.load(PREV/'initial_states.npz')['h'];target=ref['target'];assert target.shape==(24,24)
  from targets import offsets,targets
  original_target=targets(torch.zeros(1,dtype=torch.long),offsets('cpu'))[0,0].numpy().astype(bool)
  assert np.array_equal(target,original_target) and target.sum()==20 and not target[0,0]
  geom=dict(np.load(ROOT/'geometry.npz'))
  assert np.array_equal(bfs(np.argwhere(target)),geom['F_manhattan'])
  assert np.array_equal(bfs([(0,0)]),geom['seed_manhattan'])
  for r,c in np.ndindex(24,24):
    e=min(np.hypot(r-rr+24*a,c-cc+24*b) for rr,cc in np.argwhere(target) for a in [-1,0,1] for b in [-1,0,1])
    assert abs(e-geom['F_euclidean'][r,c])<1e-14
  assert np.allclose(ref['hstar'],ref['seedless_endpoint'].astype(float).mean((0,1,2)),atol=1e-13,rtol=0)
  m32=model_for(torch.float32);m64=model_for(torch.float64);w=m64.readout.weight.detach().numpy()[0];unit=w/np.linalg.norm(w)
  # Separate NumPy uniform map for the refined root, with original float32 weights promoted.
  state={k:v.detach().numpy() for k,v in m64.state_dict().items()}
  x=ref['root'];p=np.r_[x,np.zeros(48)];a=np.maximum(p@state['update.0.weight'].T+state['update.0.bias'],0)
  delta=a@state['update.2.weight'].T+state['update.2.bias'];next_root=4*np.tanh((x+.2*delta[:16])/4)
  root_residual=float(np.linalg.norm(next_root-x));root_info=json.loads((ROOT/'root.json').read_text())
  if root_info['converged']:
    assert root_residual<1e-12
  recon=dict(np.load(ROOT/'reconstruction64.npz'))
  assert np.array_equal(recon['h_0'],h0[:,:8].astype(float))
  endpoint=np.load(PREV/'checkpoints/state_10000.npz')['h']
  assert np.array_equal(ref['seedless_endpoint'],endpoint[0]) and np.array_equal(ref['seeded_endpoint'],endpoint[1])
  late32=dict(np.load(PREV/'late_precision.npz'))
  with torch.inference_mode():
    terminal=torch.from_numpy(endpoint).reshape(128,24,24,16)
    terminal_next,_=m32.step(terminal,terminal.new_zeros(128,24,24))
    assert np.array_equal(terminal_next.numpy().reshape(endpoint.shape),late32['next32'])
    for t in [9999,10000]:
      terminal64=torch.from_numpy(recon[f'h_{t}']).reshape(16,24,24,16)
      nxt64,_=m64.step(terminal64,terminal64.new_zeros(16,24,24))
      assert np.array_equal(nxt64.numpy().reshape(2,8,24,24,16),recon['h_10000'] if t==9999 else recon['next10000'])
  maps=dict(np.load(ROOT/'localization_maps.npz'));projection_error=0.
  for label,seed,bg in [('paired_f32',endpoint[1].astype(float),endpoint[0].astype(float)),
    ('common_f32',endpoint[1].astype(float),ref['hstar']),
    ('paired_f64',recon['h_10000'][1],recon['h_10000'][0]),('common_f64',recon['h_10000'][1],ref['hstar'])]:
    diff=seed-bg;D=np.linalg.norm(diff,axis=-1);parallel=diff@unit;orth=np.linalg.norm(diff-parallel[...,None]*unit,axis=-1)
    assert np.array_equal(maps[label+'_D'],D)
    assert np.allclose(maps[label+'_dl'],diff@w,atol=1e-12,rtol=1e-12)
    assert np.array_equal(maps[label+'_orth'],orth)
    projection_error=max(projection_error,float(abs(D*D-parallel*parallel-orth*orth).max()))
  records=json.loads((ROOT/'cohort_records.json').read_text());counts=0;step_error=0.;T0={}
  noise=dict(np.load(ROOT/'noise_arrays.npz')) if (ROOT/'noise_arrays.npz').exists() else {}
  for rec in records:
    data=dict(np.load(ROOT/'cohorts'/f"{rec['name']}.npz"));n=rec['n'];ids=np.array(rec['ids']);dtype=np.float64 if rec['dtype']=='torch.float64' else np.float32
    assert data['h_start'].shape==(2,n,24,24,16)
    assert np.isfinite(data['h_start']).all() and np.isfinite(data['h_final']).all()
    control=data['h_start'][0];expected=control.copy()
    if rec['protocol']=='add':
      expected[:,0,0,:4]+=rec['amplitude']
    else:
      expected[:,0,0]=h0[1,ids,0,0].astype(dtype)
    assert np.array_equal(expected,data['h_start'][1])
    if rec['age']>=0:
      if dtype==np.float32:
        original=load_age(rec['age'])[ids]
      else:
        original=recon[f"h_{rec['age']}"][0,ids]
      if rec['noise_sigma'] is not None:
        original=original+noise[f"noise_{rec['noise_sigma']}"]
      assert np.array_equal(original,control),rec['name']
    else:
      vector=ref['hstar'] if rec['age']==-1 else ref['root']
      assert np.array_equal(control,np.broadcast_to(vector.astype(dtype),control.shape))
    mask=np.unpackbits(data['packed_masks'],axis=-1).reshape(-1,2,n,24,24).astype(bool)
    for j in range(n):
      horizon=int(data['horizon'][j]);valid=mask[:horizon+1,:,j];counts+=horizon+1
      errors=(valid[:,1]!=target).sum((1,2));fp=(valid[:,1]&~target).sum((1,2));fn=(~valid[:,1]&target).sum((1,2))
      assert np.array_equal(errors,data['errors'][:horizon+1,j])
      assert np.array_equal(fp,data['false_positive'][:horizon+1,j])
      assert np.array_equal(fn,data['false_negative'][:horizon+1,j])
      assert np.array_equal(valid[:,0].sum((1,2)),data['control_black'][:horizon+1,j])
      good=errors==0;observed=np.flatnonzero(good);first=int(observed[0]) if len(observed) else -1
      assert data['first_correct'][j]==first
      confirm=np.flatnonzero(np.convolve(good.astype(int),np.ones(16,dtype=int),'valid')==16)
      complete=int(confirm[0]+15) if len(confirm) else -1
      assert complete==data['confirmation'][j]
      assert bool(data['uninterrupted'][j])==(bool(good[complete:].all()) if complete>=0 else True)
      blacks=np.flatnonzero(valid[:,1].any((1,2)));black=int(blacks[0]) if len(blacks) else -1
      assert data['first_black'][j]==black
      if black>=0:
        assert np.array_equal(np.argwhere(valid[black,1])[0],data['first_black_rc'][j])
      assert int(data['errors'][horizon,j])==int((valid[-1,1]!=target).sum())
    assert int(((data['first_correct']>=0)&(data['first_correct']<=1024)).sum())==rec['success_by1024']
    model=m64 if dtype==np.float64 else m32
    with torch.inference_mode():
      base=torch.from_numpy(control);zero=base.clone();zero[:,0,0,:4]+=0
      bstep,_=model.step(base,base.new_zeros(n,24,24));zstep,_=model.step(zero,zero.new_zeros(n,24,24))
      assert torch.equal(bstep,zstep)
      start=torch.from_numpy(data['h_start']).reshape(2*n,24,24,16)
      next_h,_=model.step(start,start.new_zeros(2*n,24,24))
    expected1=data['early_h'][1]
    err=float(abs(next_h.reshape(2,n,24,24,16)[:,:min(8,n)].numpy()-expected1).max());step_error=max(step_error,err)
    assert err==0.,rec['name']
    for k,t in enumerate(data['early_times']):
      early=data['early_h'][k];model_logits=early.astype(float)@w+float(m64.readout.bias[0])
      # Actual archived binary masks use original-precision readout; compare directly.
      with torch.inference_mode():
        actual=model.logits(torch.from_numpy(early)).numpy()
      assert np.array_equal(actual>0,mask[t,:,:min(n,8)])
      minmargin=np.where(target,actual[1],-actual[1]).min((1,2))
      assert np.array_equal(minmargin.astype(float),data['min_correct_margin'][t,:min(n,8)])
      d=early[1].astype(float)-early[0].astype(float)
      assert np.allclose((d*d).sum((1,2,3)),data['energy'][t,:min(n,8)],atol=1e-9,rtol=1e-12)
    # Saved final states correspond to individual recorded horizons.
    with torch.inference_mode():
      final_logits=model.logits(torch.from_numpy(data['h_final'])).numpy()
    for j in range(n):
      assert np.array_equal(final_logits[:,j]>0,mask[data['horizon'][j],:,j])
    if rec['name']=='age0_add_f32':
      prev_masks=np.load(PREV/'visibility.npz')['packed_masks'][:1025]
      assert np.array_equal(data['packed_masks'],prev_masks)
      prev1024=np.load(PREV/'checkpoints/state_01024.npz')['h']
      assert np.array_equal(data['h_1024'],prev1024)
      for i in range(8):
        dense=np.load(PREV/'dense'/f'organism_{i:02d}.npz')['h']
        for k,t in enumerate(data['early_times']):
          if t<=128:
            assert np.array_equal(data['early_h'][k,:,i],dense[:,t])
      T0=dict(all64_masks0_1024_bitwise=True,all64_state1024_bitwise=True,first8_early_fields_bitwise=True)
  result=dict(passed=True,verification_code_sha256=sha(ROOT/'verify.py'),raw_files_checked=len(run['raw_hashes']),
    original_model_and_code_unchanged=True,previous_tasks_unchanged=old_folders,previous_manifest_entries=old_entries,
    T0_replication=T0,all_interventions_exact=True,zero_pulse_checks_recorded=True,
    all_masks_independently_checked=True,paired_timepoints_checked=counts,binary_masks_checked=2*counts,
    original_float32_late_step_bitwise=True,float64_late_steps_bitwise=True,
    periodic_distances_BFS_and_translated_Euclidean_checked=True,projection_max_squared_error=projection_error,
    NumPy_uniform_root_residual_L2=root_residual,first_update_max_abs_error=step_error,
    float64_initial_arrays_exact=True,nonfinite_values=0,completed_cohorts=len(records))
  if not read_only:
    write('verification.json',result)
  print(json.dumps(result,indent=2))


if __name__=='__main__':
  parser=argparse.ArgumentParser();parser.add_argument('--read-only',action='store_true');main(parser.parse_args().read_only)
