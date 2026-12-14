"""Check observation logs, original initialization, survival and compact arrays."""
import argparse
import csv
import hashlib
import json
import numpy as np
import torch
from prepare import ROOT,SOURCE,EXPECTED,sha,write

def main(read_only=False,check_rng=False):
  plan=json.loads((ROOT/'plan.json').read_text());run=json.loads((ROOT/'run.json').read_text());audit=json.loads((ROOT/'audit.json').read_text())
  assert run['complete'] and run['last_time']==100000 and audit['passed']
  assert sha(ROOT/'plan.json')==run['plan_sha256'] and sha(ROOT/'experiment.py')==run['code_sha256']
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  selected=json.loads((SOURCE/'selection.json').read_text())['runs']['R1']
  assert selected['update']==2500 and selected['sha256']==EXPECTED
  assert all(sha(ROOT/name)==digest==sha(SOURCE/name) for name,digest in plan['source_hashes'].items())
  parts=[np.load(p) for p in sorted((ROOT/'traces').glob('part_*.npz'))]
  t=np.concatenate([p['t'] for p in parts]);errors=np.concatenate([p['errors'] for p in parts]);margins=np.concatenate([p['min_margin'] for p in parts]);locations=np.concatenate([p['min_location'] for p in parts])
  assert np.array_equal(t,np.arange(100001)) and errors.shape==(100001,64)
  assert ((errors>=0)&(errors<=576)).all() and np.isfinite(margins).all() and ((locations>=0)&(locations<576)).all()
  life=json.loads((ROOT/'lifetimes_raw.json').read_text());org=json.loads((ROOT/'organisms.json').read_text());s=json.loads((ROOT/'summary.json').read_text())
  assert len(life)==len(org)==64 and s['formed']==64 and s['events']==0
  assert [r['data_seed'] for r in org]==list(range(310000,310064)) and len({r['canonical_h0_sha256'] for r in org})==64
  for i,r in enumerate(life):
    count=0;confirmed=-1
    for j,err in enumerate(errors[:,i]):
      count=count+1 if err==0 else 0
      if count==16:
        confirmed=j;break
    assert confirmed==r['confirmation'] and confirmed-15==r['formation_start']
    later=np.flatnonzero(errors[confirmed+1:,i]>0)
    assert not len(later) and r['first_error']==-1 and r['event'] is False
    assert r['lifetime_or_censor']==100000-confirmed
    assert margins[confirmed:,i].min()>0
  with (ROOT/'kaplan_meier.tsv').open(encoding='utf-8') as stream:
    km=list(csv.DictReader(stream,delimiter='\t'))
  assert all(float(row['survival'])==1 for row in km) and sum(int(row['censored']) for row in km)==64
  assert s['median_survival'] is None and not s['conditional_hidden_analysis_applicable']
  snap0=np.load(ROOT/'checkpoints'/'state_0000000.npz');h0=snap0['h'];target=snap0['target']
  assert h0.shape==(64,24,24,16) and target.sum()==20 and not target[0,0] and target[23,0]
  for i,r in enumerate(org):
    assert hashlib.sha256(h0[i].tobytes()).hexdigest()==r['canonical_h0_sha256']
    row,col=divmod(r['absolute_seed_position'],24);absolute=np.roll(h0[i],(row,col),(0,1))
    assert hashlib.sha256(absolute.tobytes()).hexdigest()==r['absolute_h0_sha256']
  if check_rng:
    from model import initial
    for i,r in enumerate(org):
      state,theta,pos=initial(1,'cuda','fixed',torch.Generator(device='cuda').manual_seed(r['data_seed']))
      assert int(pos[0])==r['absolute_seed_position'] and not bool(theta.any())
      assert hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()==r['absolute_h0_sha256']
  weights={k:v.numpy().astype('float64') for k,v in torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True).items()}
  w=weights['readout.weight'].reshape(16);b=weights['readout.bias'][0]
  def update(x):
    n,s,e,ww=np.roll(x,1,1),np.roll(x,-1,1),np.roll(x,-1,2),np.roll(x,1,2)
    perception=np.concatenate([x,.25*((e+ww)+(n+s))-x,.5*(e-ww),.5*(n-s)],axis=-1)
    delta=np.maximum(perception@weights['update.0.weight'].T+weights['update.0.bias'],0)@weights['update.2.weight'].T+weights['update.2.bias']
    return 4*np.tanh((x+.2*delta[...,:16])/4)
  h1=np.load(ROOT/'checkpoints'/'state_0000001.npz')['h'];h2=np.load(ROOT/'checkpoints'/'state_0000002.npz')['h']
  rule_error=max(float(abs(update(h0.astype('float64'))-h1).max()),float(abs(update(h1.astype('float64'))-h2).max()))
  assert rule_error<5e-6
  readout_error=0.
  for path in (ROOT/'checkpoints').glob('state_*.npz'):
    snap=np.load(path);time=int(snap['t']);ll=snap['logits'];hh=snap['h']
    readout_error=max(readout_error,float(abs(hh.astype('float64')@w+b-ll).max()))
    counts=((ll>0)!=target).sum(axis=(1,2));margin=(ll*(target*2-1)).reshape(64,576)
    assert np.array_equal(counts,errors[time]) and np.array_equal(margin.min(1),margins[time]) and np.array_equal(margin.argmin(1),locations[time])
  assert readout_error<1e-5
  windows=np.load(ROOT/'life_windows.npz');early=windows['early'];assert np.isfinite(early).all() and np.isnan(windows['late']).all()
  assert ((early.astype('float64')@w+b>0)==target).all()
  hidden=np.load(ROOT/'hidden_summaries.npz');ht=hidden['t'];assert ht[0]==0 and ht[-1]==100000 and np.all(np.diff(ht)>0)
  assert hidden['step_RMS'].shape==(len(ht),64,3) and np.isfinite(hidden['step_RMS']).all()
  assert (hidden['step_RMS']>=0).all() and np.allclose(hidden['step_RMS'][-1].mean(0),s['hidden_final_step_RMS_mean'],atol=1e-16,rtol=1e-6)
  spatial=np.load(ROOT/'spatial_summary.npz');last=np.load(ROOT/'checkpoints'/'state_0100000.npz');ref=np.load(ROOT/'checkpoints'/'state_0000064.npz')
  expected=np.sqrt(((last['h'].astype('float64')-ref['h'].astype('float64'))**2).mean(-1))
  assert np.allclose(expected,spatial['drift_RMS_from64'],atol=1e-12,rtol=1e-12)
  assert not spatial['first_error_count'].any()
  result=dict(passed=True,original_checkpoint_sha256=EXPECTED,all100001_times_all64_logs_complete=True,
    formation_and_censoring_independently_recomputed=True,all64_initial_bytes_checked=True,CUDA_RNG_reproduction='passed' if check_rng else 'not_requested',
    verification_code_sha256=sha(ROOT/'verify.py'),
    archived_absolute_vs_canonical_h0_exact=True,independent_numpy_first2_updates_max_abs=rule_error,
    all_checkpoint_readouts_max_abs=readout_error,all_checkpoint_masks_and_margins_match_trace=True,
    early_windows_intact=True,no_events=True,no_failure_aligned_PCA=True,spatial_drift_checked=True,
    no_new_rollouts=True,independent_unit='64 initial organisms, not6.4million timepoints')
  if not read_only:
    write('verification.json',result)
  print(json.dumps(result,indent=2))

if __name__=='__main__':
  parser=argparse.ArgumentParser();parser.add_argument('--read-only',action='store_true');parser.add_argument('--check-rng',action='store_true')
  main(**vars(parser.parse_args()))
