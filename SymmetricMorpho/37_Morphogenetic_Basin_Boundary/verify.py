"""Independent input, full scalar/mask, root-return, rerun and figure-data audit."""
import argparse
import json
import numpy as np
import torch
from common import *

def main(final=False):
  torch.set_num_threads(2)
  p=json.loads((ROOT/'plan.json').read_text());started=json.loads((ROOT/'STARTED.json').read_text())
  assert sha(ROOT/'plan.json')==started['plan_sha256']
  for n,h in started['code'].items():
    assert sha(ROOT/n)==h,n
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED==p['checkpoint_sha256']
  assert sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  for n,h in p['sources'].items():
    assert sha(PREV/n)==h,n
  old_count=0
  for folder,h in p['previous_manifests'].items():
    path=PROJECT/folder/'manifest.sha256';assert sha(path)==h
    for line in path.read_text().splitlines():
      expected,name=line.split('  ',1)
      assert sha(path.parent/name)==expected,(folder,name)
      old_count+=1
  W,F,target=roots();m=model_for();w={k:v.numpy().copy() for k,v in m.state_dict().items()}
  residuals={}
  for name,h in [('W',W),('F0',F)]:
    d=G(m,torch.from_numpy(h[None])).numpy()[0]-h
    residuals[name]=dict(rms=float(np.sqrt(np.mean(d*d))),infinity=float(abs(d).max()))
    assert residuals[name]['rms']<1e-12
  assert not (m.logits(torch.from_numpy(W))>0).any()
  assert np.array_equal(m.logits(torch.from_numpy(F)).numpy()>0,target)
  rows=json.loads((ROOT/'all_runs.json').read_text());coarse=json.loads((ROOT/'coarse.json').read_text())
  assert len(coarse)==101 and np.array_equal(np.array([r['alpha'] for r in coarse]),np.linspace(0,1,101))
  outcomes={};initial_errors=[];mask_count=0;strict_changes=[]
  for r in rows:
    z=np.load(ROOT/'trajectories'/f"{r['id']}.npz");a=z['metrics'];init=z['initial'];end=z['final'];masks=np.unpackbits(z['packed_masks'],axis=1).astype(bool).reshape(-1,24,24)
    assert len(a)==r['horizon']+1==len(masks) and 31<=r['horizon']<=10000
    alpha=r['alpha'];assert np.array_equal(init,(1-alpha)*W+alpha*F)
    logits=m.logits(torch.from_numpy(init)).numpy()
    assert np.array_equal(masks[0],logits>0)
    assert np.array_equal(masks[-1],m.logits(torch.from_numpy(end)).numpy()>0)
    assert np.array_equal(a[:,4],masks.sum((1,2)))
    assert np.array_equal(a[:,5],(masks!=target).sum((1,2)))
    assert np.array_equal(a[1:,10],(masks[1:]!=masks[:-1]).sum((1,2))) and a[0,10]==0
    for k,root in enumerate([W,F]):
      for index,h in [(0,init),(-1,end)]:
        d=h-root
        assert abs(np.sqrt(np.mean(d*d))-a[index,k])<1e-12
        assert abs(abs(d).max()-a[index,k+2])<1e-12
    result='unresolved'
    for k,name in enumerate(['W','F0']):
      if ((a[-32:,k]<=1e-10)&(a[-32:,k+2]<=1e-8)).all():
        result=name
      for tol,(rms,inf) in [('loose',(1e-9,1e-7)),('primary',(1e-10,1e-8)),('strict',(1e-11,1e-9))]:
        assert (name in r['sensitivity'][tol])==bool(((a[-32:,k]<=rms)&(a[-32:,k+2]<=inf)).all())
    if r['outcome']=='shifted_F_candidate':
      d=z['tail_states']-np.roll(F,r['shift'],(0,1))
      assert (np.sqrt(np.mean(d*d,(1,2,3)))<=1e-10).all() and (abs(d).max((1,2,3))<=1e-8).all()
      result=r['outcome']
    if r['outcome']=='other_stationary_candidate':
      assert ((a[-32:,6]<=1e-10)&(a[-32:,11]<=1e-8)).all()
      result=r['outcome']
    assert result==r['outcome'],r['id']
    if r['horizon']<10000:
      assert result in ['W','F0']
      good=(a[:,0]<=1e-10)&(a[:,2]<=1e-8)|(a[:,1]<=1e-10)&(a[:,3]<=1e-8)
      windows=np.convolve(good.astype(int),np.ones(32,dtype=int),'valid')
      assert np.flatnonzero(windows==32)[0]+31==r['horizon']
    for k,name in enumerate(['W','F0']):
      wrong=np.flatnonzero(a[:,4+k]!=0)
      persistent=int(wrong[-1]+1) if len(wrong) and wrong[-1]<len(a)-1 else (0 if not len(wrong) else None)
      assert persistent==r['first_persistent_mask'][name]
    original=G(m,torch.from_numpy(init[None])).numpy()[0]
    alternative=numpy_G(init,w)
    error=float(abs(original-alternative).max());assert error<1e-12
    assert abs(np.sqrt(np.mean((original-init)**2))-a[0,6])<1e-12
    assert abs(abs(original-init).max()-a[0,11])<1e-12
    initial_errors.append(error);outcomes[result]=outcomes.get(result,0)+1;mask_count+=len(a)
    if result in ['W','F0'] and result not in r['sensitivity']['strict']:
      strict_changes.append(r['id'])
  assert coarse[0]['outcome']=='W' and coarse[-1]['outcome']=='F0'
  for r,root in [(coarse[0],W),(coarse[-1],F)]:
    z=np.load(ROOT/'trajectories'/f"{r['id']}.npz")
    assert np.array_equal(z['initial'],root)
    assert abs(z['final']-root).max()<1e-10
  pair=json.loads((ROOT/'pair_complete.json').read_text());assert pair['completed']
  z=np.load(ROOT/'figure_data.npz');assert sha(ROOT/'figure_data.npz')==pair['figure_data_sha256']
  sep=float(np.sqrt(np.mean((z['initial'][1]-z['initial'][0])**2)))
  assert abs(sep-pair['separation_rms'])<1e-15 and abs(sep-pair['predicted_separation_rms'])<1e-14
  assert int(np.count_nonzero((m.logits(torch.from_numpy(z['initial'])).numpy()>0)[0]!=(m.logits(torch.from_numpy(z['initial'])).numpy()>0)[1]))==pair['initial_different_pixels']
  for j,id in enumerate(pair['selected_ids']):
    assert np.array_equal(z['initial'][j],np.load(ROOT/'trajectories'/f'{id}.npz')['initial'])
  attempts=json.loads((ROOT/'robustness_attempts.json').read_text());assert attempts[-1]['passed']
  robust=np.load(ROOT/f"robustness_attempt_{pair['robustness_attempt']:02d}.npz")
  assert np.array_equal(z['metrics'],robust['metrics']) and np.array_equal(z['packed_masks'],robust['packed_masks'])
  for k,t in enumerate(z['snapshot_times']):
    indices=np.flatnonzero(robust['checkpoint_times']==t)
    if len(indices):
      assert np.array_equal(z['snapshot_h'][k],robust['checkpoints'][indices[0]])
    packed=np.packbits((m.logits(torch.from_numpy(z['snapshot_h'][k])).numpy()>0).reshape(2,576),axis=1)
    assert np.array_equal(packed,z['packed_masks'][t])
    assert np.allclose(z['snapshot_logits'][k],m.logits(torch.from_numpy(z['snapshot_h'][k])).numpy(),rtol=0,atol=1e-13)
  # Independent original-rule propagation to every displayed snapshot, not only masks.
  h=torch.from_numpy(z['initial'].copy())
  for t in range(int(z['snapshot_times'][-1])+1):
    indices=np.flatnonzero(z['snapshot_times']==t)
    if len(indices):
      assert np.array_equal(h.numpy(),z['snapshot_h'][indices[0]])
    h=G(m,h)
  fullmask=np.unpackbits(z['packed_masks'],axis=-1).reshape(-1,2,24,24)
  div=np.flatnonzero((fullmask[:,0]!=fullmask[:,1]).any((1,2)))
  assert pair['first_mask_divergence']==(int(div[0]) if len(div) else None)
  if final:
    for name in ['ERGEBNISSE.md','README.md','summary.json','alpha_scan.tsv','refinement.tsv','paper_figures/captions.md']:
      assert (ROOT/name).stat().st_size>0
    for layout in ['A','B']:
      for ext in ['pdf','svg','png']:
        assert (ROOT/f'paper_figures/Fig_basin_boundary_{layout}.{ext}').stat().st_size>0
    link=json.loads((ROOT/'paper_figures/figure_provenance.json').read_text())
    assert link['figure_data_sha256']==sha(ROOT/'figure_data.npz')
  report=dict(passed=True,verification_code_sha256=sha(ROOT/'verify.py'),previous_manifest_entries_verified=old_count,root_residuals=residuals,coarse_runs=101,all_runs=len(rows),outcomes=outcomes,scalar_mask_frames_checked=mask_count,source_numpy_original_one_step_max_abs=max(initial_errors),all_first_primary_stop_windows_checked=True,strict_tolerance_not_met_at_primary_stop=strict_changes,endpoint_controls_passed=True,independent_replay_passed=True,figure_data_linkage_checked=True,final_deliverables_checked=final,resources=safe())
  write('verification.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':
  parser=argparse.ArgumentParser();parser.add_argument('--final',action='store_true')
  main(parser.parse_args().final)
