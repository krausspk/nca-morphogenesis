"""Independent algebra on stored inputs; no new chained model rollouts."""
import argparse
import csv
import json
import numpy as np
import torch
from prepare import ROOT,SOURCE,LATE,EARLY,EXPECTED,sha,write

def main(read_only=False):
  plan=json.loads((ROOT/'plan.json').read_text());run=json.loads((ROOT/'run.json').read_text());audit=json.loads((ROOT/'audit.json').read_text())
  assert run['complete'] and audit['passed'] and sha(ROOT/'plan.json')==run['plan_sha256'] and sha(ROOT/'experiment.py')==run['experiment_sha256']
  for name,digest in plan['source_hashes'].items():
    assert sha(ROOT.parent/name)==digest
  for name,digest in run['raw_hashes'].items():
    assert sha(ROOT/name)==digest
  assert sha(ROOT/'model.py')==sha(SOURCE/'model.py') and sha(ROOT/'directions.npz')==sha(EARLY/'directions.npz')
  init=np.load(ROOT/'initial_states.npz');original=init['h'];D=init['initial_D'];actual=init['actual_impulses'];target=init['target'];late=np.load(LATE/'checkpoints/state_0010000.npz')
  assert np.array_equal(original,late['h'][:8]) and np.array_equal(target,late['target']) and ((init['initial_logits']>0)==target).all()
  assert np.array_equal(init['organism_ids'],np.arange(8)) and np.array_equal(init['data_seeds'],np.arange(310000,310008))
  assert np.array_equal(D-D[:,0,None],actual);norm=np.linalg.norm(actual[:,1:].astype('float64'),axis=-1)
  dirs=np.load(ROOT/'directions.npz')
  for c in plan['conditions'][1:]:
    expected=original[:,23,20]+np.float32(c['sign']*c['epsilon'])*dirs[c['family']].astype('float32')
    assert np.array_equal(expected,D[:,c['condition']])
  weights={k:v.numpy().astype('float64') for k,v in torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True).items()}
  W1,b1=weights['update.0.weight'],weights['update.0.bias'];W2,b2=weights['update.2.weight'],weights['update.2.bias'];w=weights['readout.weight'].reshape(16);b=weights['readout.bias'][0]
  def fn(x,n,s,e,ww):
    lap=.25*((e+ww)+(n+s))-x;gx=np.broadcast_to(.5*(e-ww),x.shape);gy=np.broadcast_to(.5*(n-s),x.shape)
    pre=np.concatenate((x,lap,gx,gy),axis=-1)@W1.T+b1;delta=np.maximum(pre,0)@W2.T+b2
    return 4*np.tanh((x+.2*delta[...,:16])/4)
  def fullfn(x):
    return fn(x,np.roll(x,1,-3),np.roll(x,-1,-3),np.roll(x,-1,-2),np.roll(x,1,-2))
  nb=np.stack([original[:,22,20],original[:,0,20],original[:,23,21],original[:,23,19]],axis=1).astype('float64')
  results=[];cached_primary=None;all_metrics={};immediate_O=immediate_P=0.
  for label in ['primary_256','precision64_256','primary_1024','precision64_1024']:
    path=ROOT/(label+'.npz')
    if not path.exists():
      continue
    z=np.load(path);raw={k:z[k] for k in z.files};metrics=np.load(ROOT/(label+'_metrics.npz'));ids=raw['condition_ids'];h=raw['h'].astype('float64');ll=raw['logits'];times=raw['tau']
    tolerance=5e-6 if label.startswith('primary') else 1e-11
    assert np.isfinite(h).all() and np.max(abs(h[1,:,0]-h[2,:,0]))<(5e-5 if label.startswith('primary') else 1e-10)
    if label.endswith('256'):
      assert np.array_equal(h[:,:,:,0],np.repeat(D[None].astype('float64'),3,axis=0))
      assert np.max(abs(h[:,:,:,1]-h[2:3,:,:,1]))<tolerance
      f=raw['full_snapshot_h'][0].copy();f[:,:,23,20]=original[:,None,23,20]
      assert np.array_equal(f,np.repeat(original[:,None],13,axis=1))
      for c in plan['conditions'][1:]:
        change=ll[0,:,c['condition'],0].astype('float64')-ll[0,:,0,0].astype('float64')
        if c['family']=='P':
          immediate_P=max(immediate_P,float(abs(change-c['sign']*c['epsilon']*np.linalg.norm(w)).max()))
        else:
          immediate_O=max(immediate_O,float(abs(change).max()))
      assert immediate_O<1e-5 and immediate_P<1e-5
    if label.startswith('primary') and label.endswith('256'):
      cached_primary=dict(h=raw['h'][:,:,:,-1].copy(),full=raw['endpoint_full_h'].copy(),steps=raw['central_step'][:,:,:,-32:].copy(),grid=raw['whole_grid_step_RMS'][:,:,-32:].copy())
    if label=='primary_1024':
      assert np.array_equal(raw['h'][:,:,:,0],cached_primary['h'][:,:,ids]) and np.array_equal(raw['full_snapshot_h'][0],cached_primary['full'][:,ids])
    n,s,e,ww=[nb[:,j,None,None] for j in range(4)]
    predicted=fn(h[0,:,:,:-1],n,s,e,ww);frozen_error=float(abs(predicted-h[0,:,:,1:]).max());assert frozen_error<tolerance
    n,s,e,ww=[raw['control_neighbors'][:,:-1,j].astype('float64')[:,None] for j in range(4)]
    predicted=fn(h[1,:,:,:-1],n,s,e,ww);replay_error=float(abs(predicted-h[1,:,:,1:]).max());assert replay_error<tolerance
    logit_error=float(abs(h@w+b-ll).max());assert logit_error<max(1e-5,tolerance)
    snapshots=raw['full_snapshot_h'];st=raw['full_snapshot_times'];full_error=0.
    for j in range(len(st)-1):
      if st[j+1]==st[j]+1:
        error=float(abs(fullfn(snapshots[j].astype('float64'))-snapshots[j+1]).max());full_error=max(full_error,error);assert error<tolerance
    endpoint_error=float(abs(fullfn(raw['endpoint_full_h'].astype('float64'))-raw['endpoint_full_next']).max());assert endpoint_error<tolerance
    pair=np.linalg.norm(h[:,:,1:]-h[:,:,0,None],axis=-1);R=pair/norm[:,ids[1:]-1][None,:,:,None]
    assert np.allclose(pair,metrics['d_pair'],atol=1e-12,rtol=1e-12) and np.allclose(R,metrics['R'],atol=1e-12,rtol=1e-12)
    masks=np.unpackbits(raw['packed_masks'],axis=-1).reshape(3,8,len(ids),len(times),24,24).astype(bool)
    assert np.array_equal(masks[:,:,:,:,23,20],ll>0)
    assert np.array_equal(((masks!=target).sum(axis=(-2,-1))),metrics['target_errors'])
    # Static/replayed exterior is independently checked against its prescribed source.
    exterior=np.ones((24,24),bool);exterior[23,20]=False
    assert (masks[0][...,exterior]==target[exterior]).all()
    assert np.array_equal(masks[1][...,exterior],np.repeat(masks[2,:,0][...,exterior][:,None],len(ids),axis=1))
    for j,time in enumerate(st):
      index=int(time-times[0]);snapshot=snapshots[j]
      assert np.array_equal((snapshot.astype('float64')@w+b>0),masks[2,:,:,index])
      diff=snapshot[:,1:].astype('float64')-snapshot[:,0,None].astype('float64')
      norm_full=np.sqrt((diff**2).sum(axis=(-3,-2,-1)))
      assert np.allclose(norm_full,metrics['whole_L2'][2,:,:,index],atol=1e-12,rtol=1e-12)
    if label.startswith('primary'):
      maps=raw['full_pair_L2_maps'];norms=np.sqrt((maps.astype('float64')**2).sum(axis=(-2,-1)))
      assert np.allclose(norms,metrics['whole_L2'][2],atol=1e-10,rtol=1e-6)
    all_metrics[label]=dict(R=R,ids=ids)
    results.append(dict(stage=label,local_FROZEN_error=frozen_error,local_REPLAY_error=replay_error,full_stored_adjacent_step_error=full_error,
      endpoint_full_error=endpoint_error,readout_error=logit_error,packed_masks_all_times_checked=True))
  decision=json.loads((ROOT/'extension_decision.json').read_text());selected=[]
  for k in plan['extension_candidates']:
    if (cached_primary['steps'][:,:,k]>1e-6).any() or (cached_primary['grid'][:,k]>1e-7).any():
      selected.append(k)
  assert selected==decision['extended_condition_ids']==run['extended_condition_ids']
  fixed=np.load(ROOT/'fixed_analysis.npz');jerr32=[];jerr64=[];root_res=[]
  for i in range(8):
    n,s,e,ww=nb[i]
    for name,points in [('Jacobians32',original[:,23,20]),('Jacobians64',original[:,23,20]),('root_Jacobians64',fixed['roots64'])]:
      x=points[i].astype('float64');per=np.r_[x,.25*((e+ww)+(n+s))-x,.5*(e-ww),.5*(n-s)]
      gate=(W1@per+b1)>0;y=fn(x,n,s,e,ww)
      J=(1-(y/4)**2)[:,None]*(np.eye(16)+.2*(W2[:16]@(gate[:,None]*(W1[:,:16]-W1[:,16:32]))))
      err=float(abs(J-fixed[name][i]).max());(jerr32 if name=='Jacobians32' else jerr64).append(err)
      assert err<(5e-6 if name=='Jacobians32' else 1e-11)
    root_res.append(float(np.linalg.norm(fn(fixed['roots64'][i],n,s,e,ww)-fixed['roots64'][i])))
  assert max(root_res)<1e-10 and np.max(np.linalg.norm(fixed['roots64']-original[:,23,20],axis=-1))<1e-3
  assert np.allclose(fullfn(original.astype('float64')),fixed['reference_next64'],atol=1e-12,rtol=1e-12)
  with (ROOT/'individual_results.tsv').open(encoding='utf-8') as stream:
    rows=list(csv.DictReader(stream,delimiter='\t'))
  for row in rows:
    label=('primary' if row['precision']=='float32' else 'precision64')+'_'+row['horizon'];data=all_metrics[label]
    a=plan['modes'].index(row['mode']);i=int(row['organism']);j=list(data['ids'][1:]).index(int(row['condition_id']));r=data['R'][a,i,j]
    assert np.isclose(float(row['R_end']),r[-1],atol=1e-12,rtol=1e-12) and (row['strong_sync']=='True')==bool((r[-64:]<.01).all())
  result=dict(passed=True,verification_code_sha256=sha(ROOT/'verify.py'),stages=results,source_hashes_pass=True,
    Task31_late_states_exact=True,Task30_directions_byte_identical=True,initial_pulse_modes_exact=True,
    selected_extension_rule_exact=True,all_mask_bits_and_target_errors_checked=True,whole_tissue_norms_checked=True,
    analytic_Jacobian_max_error32=max(jerr32),analytic_Jacobian_max_error64=max(jerr64),root_residual_numpy_max=max(root_res),
    tables_and_normalization_checked=True,no_new_rollouts=True,no_training=True)
  result.update(immediate_O_max_abs=immediate_O,immediate_P_expected_error_max=immediate_P)
  if not read_only:
    write('verification.json',result)
  print(json.dumps(result,indent=2))

if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('--read-only',action='store_true');main(p.parse_args().read_only)
