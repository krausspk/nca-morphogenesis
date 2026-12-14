"""Independent Task40 audits: sources, projectors, all masks, pulse norms, and controls."""
import time,csv,platform
import numpy as np
from scipy.sparse import load_npz
from common import *
def read(name):
  with (ROOT/name).open() as f:return list(csv.DictReader(f))
def main():
  start=time.time();errors=[]
  for name,digest in PLAN['sources'].items():assert sha(PROJECT/name)==digest,name
  for task,digest in PLAN['previous_manifests'].items():assert sha(PROJECT/task/'manifest.sha256')==digest,task
  J=load_npz(T35/'F0_jacobian.npz');p=np.load(ROOT/'projectors.npz');W,F,target=arrays();checks={};rng=np.random.default_rng(400004);X=rng.normal(size=(9216,12))
  for label in ['P11','P45']:
    Q=p[label+'_Q'];D=p[label+'_D'];PX=Q@(D@X);idem=float(np.linalg.norm(Q@(D@PX)-PX)/np.linalg.norm(PX));comm=float(np.linalg.norm(J@PX-Q@(D@(J@X)))/np.linalg.norm(J@PX));assert max(idem,comm)<1e-7;checks[label]=dict(rank=Q.shape[1],idempotency_relative=idem,commutation_relative=comm)
  natural=np.load(ROOT/'natural_series.npz');assert np.nanmin(natural['P11_orthogonal_overlap'])>=-1e-12 and np.nanmax(natural['P11_orthogonal_overlap'])<=1+1e-12
  for label in ['P11','P45']:
    rhs=natural[label+'_RMS']**2+natural[label+'_remainder_RMS']**2+natural[label+'_cross_RMS2'];assert np.allclose(rhs,natural['RMS']**2,rtol=1e-11,atol=1e-28)
  states=np.load(ROOT/'natural_selected_states.npz');dupl=[]
  for t,h in zip(states['times'],states['states']):
    x=(h-F).reshape(8,9216).T;px=p['P11_Q']@(p['P11_D']@x);assert np.allclose(np.linalg.norm(px,axis=0)/96,natural['P11_RMS'][t],rtol=1e-12,atol=1e-20)
    dupl.append(float(np.max(abs(np.sqrt(np.mean((h-F)**2,axis=(1,2,3)))-natural['RMS'][t]))))
  nmeta=json.loads((ROOT/'natural_results.json').read_text());assert all(r['bitwise'] for r in nmeta['checkpoint_checks']);assert len(nmeta['onsets'])==8
  d=np.load(ROOT/'directions.npz');assert np.allclose(np.linalg.norm(d['unit_L2'],axis=1),1,atol=1e-15);assert np.allclose(np.mean(d['unit_component_RMS']**2,axis=1),1,atol=1e-15)
  verified_trials=0;verified_masks=0
  if (ROOT/'screen_trials.csv').exists():
    rows=read('screen_trials.csv');byid={int(r['trial']):r for r in rows};model=model_for();weight=model.readout.weight.numpy().reshape(16);bias=model.readout.bias.item()
    for file in sorted((ROOT/'screen_batches').glob('batch_*.npz')):
      z=np.load(file);masks=np.unpackbits(z['packed_masks'],axis=-1,count=576,bitorder='big').astype(bool);err=np.count_nonzero(masks!=target.reshape(1,1,576),axis=-1);assert np.array_equal(err,z['errors']);stats=z['stats'];good=(stats[:,:,0]<=1e-10)&(stats[:,:,1]<=1e-8);windows=np.lib.stride_tricks.sliding_window_view(good,32,axis=0).all(-1);first=np.where(windows.any(0),windows.argmax(0)+31,-1);lastbad=np.where(err>0,np.arange(1025)[:,None],-1).max(0)
      assert np.all((stats[:,:,2]<=0)|(err==0));assert np.all((err==0)|(stats[:,:,2]<=0))
      for i,trial in enumerate(z['trial_ids']):
        r=byid[int(trial)];site=int(r['site']);amp=float(r['amplitude']);direction=int(r['direction']);pulse=F.reshape(576,16)[site]+amp*d['unit_component_RMS'][direction];expected=target.ravel().copy();expected[site]=(pulse@weight+bias)>0;assert np.array_equal(masks[0,i],expected)
        assert abs(stats[0,i,0]-amp/24)<1e-13;assert int(r['max_Hamming'])==err[:,i].max();assert int(r['integrated_Hamming'])==err[:,i].sum();assert int(r['last_incorrect'])==lastbad[i];assert int(r['first_micro_return'])==first[i];assert (r['micro_return_at_end']=='True')==bool(good[-32:,i].all());verified_trials+=1
      verified_masks+=int(np.prod(err.shape))
    assert verified_trials==len(rows)
    assert verified_trials==json.loads((ROOT/'pilot.json').read_text())['selected']['trials']
    assert len(set((int(r['site']),float(r['amplitude']),int(r['direction'])) for r in rows))==9216
    reported=read('screen_counts.csv')
    for r in reported:
      group=[x for x in rows if float(x['amplitude'])==float(r['amplitude'])]
      assert int(r['trials'])==len(group)
      assert int(r['damage_trials'])==sum(x['damaged']=='True' for x in group)
      assert int(r['damaged_recovered'])==sum(x['damaged']=='True' and x['final_correct']=='True' for x in group)
      assert int(r['micro_return_at1024'])==sum(x['micro_return_at_end']=='True' for x in group)
  causal_checks={}
  if (ROOT/'causal_records.json').exists():
    rr=json.loads((ROOT/'causal_records.json').read_text());z=np.load(ROOT/'causal_trials.npz');initial=z['initial_h'];masks=np.unpackbits(z['packed_masks'],axis=-1,count=576,bitorder='big').astype(bool);err=np.count_nonzero(masks!=target.ravel(),axis=-1);assert np.array_equal(err,z['errors']);rw=np.load(T36/'modes.npz')['readout_w'];bias=model_for().readout.bias.item();assert np.array_equal(initial@rw+bias>0,masks[0].reshape(len(rr),24,24))
    for case in sorted(set(r['case'] for r in rr)):
      ids={r['arm']:i for i,r in enumerate(rr) if r['case']==case};base=ids['baseline'];sham=ids['sham'];assert np.array_equal(initial[base],initial[sham]);assert np.array_equal(z['stats'][:,base],z['stats'][:,sham]);assert np.array_equal(masks[:,base],masks[:,sham]);full=initial[base]-initial[ids['remove_full']];norm=np.linalg.norm(full);after=(initial[ids['remove_full']]-F).reshape(-1);assert np.linalg.norm(p['P11_D']@after)<1e-10*max(1,norm)
      assert all(np.array_equal(masks[:,i],masks[:,base]) for i in ids.values()),'Report claims identical binary histories'
      for arm,i in ids.items():
        change=initial[base]-initial[i]
        if arm.startswith(('random','support','complement')):assert np.isclose(np.linalg.norm(change),norm,rtol=1e-10,atol=1e-13)
        if arm.startswith('support'):assert np.allclose(np.linalg.norm(change,axis=-1),np.linalg.norm(full,axis=-1),rtol=1e-9,atol=1e-13)
        if arm.startswith('complement'):assert np.linalg.norm(p['P11_D']@change.reshape(-1))<1e-7*norm+1e-13
        assert rr[i]['direct_mask_changes']==np.count_nonzero(masks[0,i]!=masks[0,base]);assert rr[i]['integrated_Hamming']==err[:,i].sum()
    causal_checks=dict(cases=len(set(r['case'] for r in rr)),arms=len(rr),sham_exact=True,norm_support_complement_controls_verified=True)
  extensions={}
  if (ROOT/'screen_extensions.npz').exists():
    z=np.load(ROOT/'screen_extensions.npz');masks=np.unpackbits(z['packed_masks'],axis=-1,count=576,bitorder='big').astype(bool);err=np.count_nonzero(masks!=target.ravel(),axis=-1);assert np.array_equal(err,z['errors']);rr=read('screen_extensions.csv')
    for i,r in enumerate(rr):
      good=(z['stats'][:,i,0]<=1e-10)&(z['stats'][:,i,1]<=1e-8);win=np.lib.stride_tricks.sliding_window_view(good,32).all(-1);assert int(r['first_micro_return'])==np.flatnonzero(win)[0]+31+1024;assert not err[:,i].any()
    extensions=dict(trials=len(rr),window=[1024,4096],all_masks_verified=True,all_micro_returns_verified=True)
  linear=np.load(ROOT/'linear_maps.npz');expected=(p['P11_D'].reshape(11,576,16)**2).sum((0,2))/16;assert np.allclose(expected,linear['P11_excitation'].ravel(),rtol=1e-12,atol=1e-25)
  small=read('small_signal.csv');assert len(small)==32;smallmax=max(float(r['relative_logit_error']) for r in small);assert smallmax<1e-3
  result=dict(status='passed',source_hashes_unchanged=True,previous_manifest_hashes_unchanged=True,projectors=checks,natural_checkpoints_bitwise=True,oblique_cross_term_identity_verified=True,unit_directions_and_cell_RMS_verified=True,screen_trials=verified_trials,screen_masks=verified_masks,causal=causal_checks,seconds=time.time()-start,environment=dict(numpy=np.__version__,torch=torch.__version__,host=platform.node()),scope='all recorded masks and scalar endpoints; low-rank identities independently recomputed; no extra scientific cohort')
  result.update(extensions=extensions,small_signal_max_relative_logit_error=smallmax,counts_independently_checked=True,excitation_map_lowrank_identity_verified=True)
  write('verification.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
