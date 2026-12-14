"""Independent algebraic checks on stored states; never launch another rollout."""
import argparse
import csv
import json
import numpy as np
import torch
from prepare import ROOT,OLD,SOURCE,sha,write,CHECKPOINT,BASIS,RAW

def main(read_only=False):
  plan=json.loads((ROOT/'plan.json').read_text());run=json.loads((ROOT/'run.json').read_text())
  assert run['complete'] and sha(ROOT/'local_trajectories.npz')==run['raw_sha256']
  assert sha(ROOT/'plan.json')==run['plan_sha256']
  assert sha(SOURCE/'runs/R1/best.pt')==CHECKPOINT and sha(OLD/'pca_basis.npz')==BASIS and sha(OLD/'raw_full.npz')==RAW
  assert sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  raw=np.load(ROOT/'local_trajectories.npz');source=np.load(OLD/'raw_full.npz');dirs=np.load(ROOT/'directions.npz');basis=np.load(OLD/'pca_basis.npz')
  source_h=source['h']
  assert raw['h'].shape==(8,12,13,65,16) and np.array_equal(raw['organism_ids'],np.arange(24,32))
  assert not raw['theta'].any() and np.isfinite(raw['h']).all()
  assert ((source['logits'][:,48]>0)==source['target_mask']).all()
  for j,p in enumerate(plan['positions']):
    row,col=-p['v']%24,p['u']%24
    assert bool(source['target_mask'][row,col])==p['black_target']
    for dr in range(-1,2):
      for dc in range(-1,2):
        assert np.array_equal(raw['frozen_patches'][:,j,dr+1,dc+1],source_h[24:32,48,(row+dr)%24,(col+dc)%24])
  assert np.array_equal(raw['initial_centers'],raw['h'][:,:,0,0])
  assert np.array_equal(raw['initial_centers'],raw['frozen_patches'][:,:,1,1])
  assert np.max(abs(raw['full_grid_reference_centers']-raw['local_reference_centers']))<2e-6
  w=basis['readout_w'];P=w/np.linalg.norm(w);pc=basis['eigenvectors'][:,1];o=pc-(pc@P)*P
  rr=np.random.default_rng(290029).standard_normal(16);rr-=rr@P*P
  for name,d in [('P',P),('O2',o/np.linalg.norm(o)),('OR',rr/np.linalg.norm(rr))]:
    # Recomputed float64 dot products can differ across BLAS platforms.
    # The original saved direction bytes remain protected by the plan hash.
    assert np.allclose(d,dirs[name],atol=2e-14,rtol=0) and abs(np.linalg.norm(d)-1)<1e-12
  assert sha(ROOT/'directions.npz')==plan['directions_sha256']
  h=raw['h'];actual=h[:,:,:,0]-h[:,:,0,None,0]
  assert np.array_equal(actual,raw['actual_impulses'])
  for c in plan['conditions'][1:]:
    k=c['condition'];expected=h[:,:,0,0]+np.float32(c['sign']*c['epsilon'])*dirs[c['family']].astype('float32')
    assert np.array_equal(expected,h[:,:,k,0])
    assert np.max(abs(np.linalg.norm(actual[:,:,k],axis=-1)-c['epsilon']))<2e-6
  state=torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True)
  weights={k:v.numpy().astype('float64') for k,v in state.items()}
  W1=weights['update.0.weight'];b1=weights['update.0.bias'];W2=weights['update.2.weight'];b2=weights['update.2.bias']
  # Feed each saved input independently, not the output of another verification step.
  patch=raw['frozen_patches'].astype('float64');E=patch[:,:,1,2];W=patch[:,:,1,0];N=patch[:,:,0,1];S=patch[:,:,2,1]
  x=h[:,:,:,:-1].astype('float64');shape=x.shape
  lap=.25*((E+W)+(N+S))[:,:,None,None]-x
  gx=np.broadcast_to((.5*(E-W))[:,:,None,None],shape);gy=np.broadcast_to((.5*(N-S))[:,:,None,None],shape)
  perception=np.concatenate((x,lap,gx,gy),axis=-1)
  pre=perception@W1.T+b1;delta=np.maximum(pre,0)@W2.T+b2
  expected=4*np.tanh((x+.2*delta[...,:16])/4)
  transition_error=float(np.max(abs(expected-h[:,:,:,1:])))
  assert transition_error<5e-6
  logit_error=float(np.max(abs(h.astype('float64')@weights['readout.weight'].reshape(16)+weights['readout.bias'][0]-raw['logits'])))
  assert logit_error<1e-5
  Jerrors=[]
  for i in range(8):
    for j in range(12):
      for t in range(2):
        gate=raw['Jacobian_hidden_preactivations'][i,j,t]>0
        D=W2[:16]@(gate[:,None]*(W1[:,:16]-W1[:,16:32]))
        J=(1-(raw['Jacobian_fn_values'][i,j,t].astype('float64')/4)**2)[:,None]*(np.eye(16)+.2*D)
        Jerrors.append(float(np.max(abs(J-raw['Jacobians'][i,j,t]))))
  assert max(Jerrors)<5e-6
  m=np.load(ROOT/'metrics.npz');d=np.linalg.norm(h[:,:,1:].astype('float64')-h[:,:,0,None].astype('float64'),axis=-1)
  R=d/d[...,0,None];sync=(R[...,49:]<.01).all(-1)
  assert np.allclose(d,m['d_pair'],atol=1e-13,rtol=1e-12) and np.allclose(R,m['R'],atol=1e-13,rtol=1e-12) and np.array_equal(sync,m['strong_sync'])
  assert np.allclose(m['drift'],np.linalg.norm(h.astype('float64')-raw['initial_centers'][:,:,None,None],axis=-1),atol=1e-13,rtol=1e-12)
  assert np.allclose(m['control_step'],np.linalg.norm(np.diff(h[:,:,0].astype('float64'),axis=2),axis=-1),atol=1e-13,rtol=1e-12)
  assert np.array_equal(m['binary'],raw['logits']>0)
  assert np.array_equal(m['delta_logit'],raw['logits'][:,:,1:].astype('float64')-raw['logits'][:,:,0,None].astype('float64'))
  assert np.array_equal(m['same_binary_R64_ge_001'],(m['binary'][:,:,1:,-1]==m['binary'][:,:,0,None,-1])&(R[...,-1]>=.01))
  with (ROOT/'organism_results.tsv').open(encoding='utf-8') as f:
    rows=list(csv.DictReader(f,delimiter='\t'))
  assert len(rows)==1152
  for row in rows:
    i=int(row['organism'])-24;j='ABCDEFGHIJKL'.index(row['site']);k=[c['name'] for c in plan['conditions'][1:]].index(row['condition'])
    assert np.isclose(float(row['R64']),R[i,j,k,-1],atol=1e-13,rtol=1e-12) and (row['strong_sync']=='True')==bool(sync[i,j,k])
  summary=json.loads((ROOT/'summary.json').read_text())
  assert summary['strong_sync_total']==int(sync.sum()) and summary['same_binary_R64_ge_001_total']==int(m['same_binary_R64_ge_001'].sum())
  with (ROOT/'aggregate_results.tsv').open(encoding='utf-8') as f:
    for row in csv.DictReader(f,delimiter='\t'):
      j='ABCDEFGHIJKL'.index(row['site']);k=[c['name'] for c in plan['conditions'][1:]].index(row['condition'])
      assert int(row['n'])==8 and int(row['strong_sync_count'])==int(sync[:,j,k].sum())
      assert np.isclose(float(row['R64_mean']),R[:,j,k,-1].mean(),atol=1e-13,rtol=1e-12)
  # Check code indentation without interpreting continuations as scope levels.
  assert all('\t' not in p.read_text(encoding='utf-8') for p in ROOT.glob('*.py'))
  result=dict(passed=True,stored_transition_count=8*12*13*64,independent_numpy_transition_max_abs=transition_error,
    analytic_Jacobian_max_abs=max(Jerrors),stored_readout_max_abs=logit_error,source_hashes_pass=True,
    all_source_patches_exact=True,all_initial_impulses_exact=True,all_R_close_and_sync_exact=True,
    float64_metric_atol=1e-13,float64_metric_rtol=1e-12,recomputed_direction_atol=2e-14,saved_direction_sha_exact=True,
    organism_and_aggregate_tables_pass=True,no_new_rollouts=True,no_new_autograd=True)
  if not read_only:
    write('verification.json',result)
  print(json.dumps(result,indent=2))

if __name__=='__main__':
  parser=argparse.ArgumentParser();parser.add_argument('--read-only',action='store_true')
  main(parser.parse_args().read_only)
