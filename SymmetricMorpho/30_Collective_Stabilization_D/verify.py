"""Independent algebraic checks of saved inputs; no chained rollouts."""
import argparse
import csv
import json
import numpy as np
import torch
from prepare import ROOT,OLD,SOURCE,DATA,CHECKPOINT,RAW,sha,write,check_manifest

def main(read_only=False):
  plan=json.loads((ROOT/'plan.json').read_text());run=json.loads((ROOT/'run.json').read_text())
  audit=json.loads((ROOT/'audit.json').read_text());assert run['complete'] and audit['passed']
  assert sha(ROOT/'plan.json')==run['plan_sha256'] and sha(ROOT/'experiment.py')==run['experiment_code_sha256']
  assert sha(ROOT/'restart_authorization.json')==run['restart_authorization_sha256']
  for name,digest in run['raw_hashes'].items():
    assert sha(ROOT/name)==digest
  assert sha(SOURCE/'runs/R1/best.pt')==CHECKPOINT and sha(DATA/'raw_full.npz')==RAW
  for name,digest in plan['task29_hashes'].items():
    assert sha(OLD/name)==digest
  assert sha(ROOT/'directions.npz')==sha(OLD/'directions.npz') and sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  f=np.load(ROOT/'full_trajectories.npz');r=np.load(ROOT/'replay_trajectories.npz');b=np.load(ROOT/'frozen_reference.npz');m=np.load(ROOT/'metrics.npz')
  old=np.load(OLD/'local_trajectories.npz');om=np.load(OLD/'metrics.npz');source=np.load(DATA/'raw_full.npz')
  h=f['h'];logits=f['logits'];rh=r['h'];initial=source['h'][24:32,48];target=source['target_mask']
  assert h.shape==(8,13,65,24,24,16) and rh.shape==(8,13,65,16) and np.isfinite(h).all() and np.isfinite(rh).all()
  assert np.array_equal(initial,h[:,0,0]) and np.array_equal(target,f['target_mask'])
  assert ((source['logits'][24:32,48]>0)==target).all() and not f['theta'].any()
  assert np.array_equal(b['h'],old['h'][:,3]) and np.array_equal(b['logits'],old['logits'][:,3])
  assert np.array_equal(b['R'],om['R'][:,3]) and np.array_equal(b['d_pair'],om['d_pair'][:,3])
  assert np.array_equal(m['R'][0],om['R'][:,3]) and np.array_equal(m['strong_sync'][0],om['strong_sync'][:,3])
  assert np.array_equal(h[:,:,0,23,20],old['h'][:,3,:,0]) and np.array_equal(rh[:,:,0],old['h'][:,3,:,0])
  impulses=h[:,:,0,23,20]-h[:,0,None,0,23,20]
  assert np.array_equal(impulses,old['actual_impulses'][:,3]) and np.array_equal(impulses,f['actual_impulses'])
  outside=h[:,:,0].copy();outside[:,:,23,20]=initial[:,None,23,20]
  assert np.array_equal(outside,np.repeat(initial[:,None],13,axis=1))
  nr=[22,0,23,23];nc=[20,20,21,19]
  neighbors=np.stack([h[:,0,:,row,col] for row,col in zip(nr,nc)],axis=2)
  assert np.array_equal(neighbors,r['control_neighbors'])
  ctrl_error=float(np.max(abs(rh[:,0]-h[:,0,:,23,20])));assert ctrl_error<5e-5
  assert np.max(abs(rh[:,:,1]-h[:,:,1,23,20]))<2e-6
  assert np.array_equal(r['primary_control_h'],h[:,0,:,23,20])
  weights={k:v.numpy().astype('float64') for k,v in torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True).items()}
  W1,b1=weights['update.0.weight'],weights['update.0.bias'];W2,b2=weights['update.2.weight'],weights['update.2.bias']
  def update(x,n,s,e,w):
    lap=.25*((e+w)+(n+s))-x
    gx=np.broadcast_to(.5*(e-w),x.shape);gy=np.broadcast_to(.5*(n-s),x.shape)
    perception=np.concatenate((x,lap,gx,gy),axis=-1)
    delta=np.maximum(perception@W1.T+b1,0)@W2.T+b2
    return 4*np.tanh((x+.2*delta[...,:16])/4)
  full_error=readout_error=0.
  # Each slice is an independently read saved input; never chain predicted outputs.
  for i in range(8):
    for k in range(13):
      x=h[i,k,:-1].astype('float64')
      predicted=update(x,np.roll(x,1,axis=1),np.roll(x,-1,axis=1),np.roll(x,-1,axis=2),np.roll(x,1,axis=2))
      full_error=max(full_error,float(np.max(abs(predicted-h[i,k,1:]))))
      expected_logit=h[i,k].astype('float64')@weights['readout.weight'].reshape(16)+weights['readout.bias'][0]
      readout_error=max(readout_error,float(np.max(abs(expected_logit-logits[i,k]))))
  assert full_error<5e-6 and readout_error<1e-5
  n,s,e,w=[neighbors[:,:-1,j].astype('float64')[:,None] for j in range(4)]
  pred=update(rh[:,:,:-1].astype('float64'),n,s,e,w)
  replay_error=float(np.max(abs(pred-rh[:,:,1:])));assert replay_error<5e-6
  replay_readout_error=float(np.max(abs(rh.astype('float64')@weights['readout.weight'].reshape(16)+weights['readout.bias'][0]-r['logits'])))
  assert replay_readout_error<1e-5
  central=m['central_h'];control=central[:,:,0];D0=np.linalg.norm(impulses[:,1:].astype('float64'),axis=-1)
  dist=np.linalg.norm(central[:,:,1:]-control[:,:,None],axis=-1);ratio=dist/D0[None,:,:,None]
  assert np.allclose(ratio,m['R'],atol=1e-12,rtol=1e-12)
  assert np.array_equal((m['R'][...,49:]<.01).all(-1),m['strong_sync'])
  assert np.array_equal(central[1,:,0],h[:,0,:,23,20]) and np.array_equal(central[2],h[:,:,:,23,20])
  assert np.allclose(m['drift'],np.linalg.norm(central-initial[:,23,20][None,:,None,None],axis=-1),atol=1e-12,rtol=1e-12)
  assert np.allclose(m['control_step'],np.linalg.norm(np.diff(control,axis=2),axis=-1),atol=1e-12,rtol=1e-12)
  mask=logits>0;target_error=(mask!=target).sum(axis=(-2,-1));pair_error=(mask[:,1:]!=mask[:,0,None]).sum(axis=(-2,-1))
  assert np.array_equal(target_error,m['target_error']) and np.array_equal(pair_error,m['pair_error'])
  assert np.allclose((m['shell_L2']**2).sum(-1),m['whole_grid_L2']**2,atol=1e-12,rtol=1e-12)
  assert np.allclose(m['whole_grid_L2'][:,:,0],D0,atol=1e-12,rtol=1e-12)
  assert np.allclose(m['shell_L2'][...,0],dist[2],atol=1e-12,rtol=1e-12)
  assert not m['direct_neighbor_L2'][:,:,0].any()
  rr,cc=np.indices((24,24));radius=np.maximum(np.minimum((rr-23)%24,(23-rr)%24),np.minimum((cc-20)%24,(20-cc)%24))
  masks=[radius==0,radius==1,(radius>=2)&(radius<=3),(radius>=4)&(radius<=6),radius>=7]
  counts=np.array([select.sum() for select in masks]);assert np.array_equal(counts,m['shell_cell_counts'])
  assert np.allclose(m['shell_RMS'],m['shell_L2']/np.sqrt(counts*16),atol=1e-12,rtol=1e-12)
  assert np.allclose(m['whole_grid_RMS'],m['whole_grid_L2']/96,atol=1e-12,rtol=1e-12)
  delta=plan['log_ratio_delta'];R=m['R']
  expected_ratios=np.stack([np.log10((R[2,...,-1]+delta)/(R[0,...,-1]+delta)),np.log10((R[2,...,-1]+delta)/(R[1,...,-1]+delta)),
    np.log10((R[1,...,-1]+delta)/(R[0,...,-1]+delta))],axis=-1)
  assert np.allclose(m['paired_log_ratios'],expected_ratios,atol=1e-12,rtol=1e-12)
  # Recompute all spatial differences independently in small blocks.
  for i in range(8):
    for k in range(12):
      diff=h[i,k+1].astype('float64')-h[i,0].astype('float64')
      assert np.allclose(np.sqrt((diff**2).sum(axis=(1,2,3))),m['whole_grid_L2'][i,k],atol=1e-12,rtol=1e-12)
      for j,select in enumerate(masks):
        assert np.allclose(np.sqrt((diff[:,select]**2).sum(axis=(1,2))),m['shell_L2'][i,k,:,j],atol=1e-12,rtol=1e-12)
      for j,(row,col) in enumerate(zip(nr,nc)):
        assert np.allclose(np.linalg.norm(diff[:,row,col],axis=-1),m['direct_neighbor_L2'][i,k,:,j],atol=1e-12,rtol=1e-12)
  names=[c['name'] for c in plan['conditions'][1:]]
  for file in ['individual_results.tsv','aggregate_results.tsv']:
    with (ROOT/file).open(encoding='utf-8') as stream:
      rows=list(csv.DictReader(stream,delimiter='\t'))
    assert len(rows)==(288 if file.startswith('individual') else 36)
    for row in rows:
      a=plan['modes'].index(row['mode']);k=names.index(row['condition'])
      if 'organism' in row:
        i=int(row['organism'])-24
        assert np.isclose(float(row['R64']),m['R'][a,i,k,-1],atol=1e-12,rtol=1e-12)
        assert (row['strong_sync']=='True')==bool(m['strong_sync'][a,i,k])
      else:
        assert int(row['n'])==8 and int(row['strong_sync_count'])==int(m['strong_sync'][a,:,k].sum())
  result=dict(passed=True,full_stored_transitions_checked=104*64,replay_stored_transitions_checked=104*64,
    independently_evaluated_full_cell_transitions=104*64*576,full_numpy_transition_max_abs=full_error,
    replay_numpy_transition_max_abs=replay_error,readout_max_abs=readout_error,replay_readout_max_abs=replay_readout_error,replay_control_all65_max_abs=ctrl_error,
    Task29_Frozen_R_byte_identical=True,Task29_impulses_byte_identical=True,full_initial_only_D_changed=True,
    temporal_neighbor_indices_checked=True,all_masks_all_times_checked=True,paired_metrics_and_tables_pass=True,
    no_new_rollouts=True,no_training=True,source_hashes_pass=True,approved_restart_disclosed=True)
  if not read_only:
    write('verification.json',result)
  print(json.dumps(result,indent=2))

if __name__=='__main__':
  parser=argparse.ArgumentParser();parser.add_argument('--read-only',action='store_true')
  main(parser.parse_args().read_only)
