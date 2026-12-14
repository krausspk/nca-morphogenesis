"""Independent ensemble, toroidal-mask, endpoint, precision and figure audit."""
import argparse
from collections import Counter
import numpy as np
import torch
from common import *
from scipy.spatial.distance import pdist,squareform

def numpy_G(h,w):
  e,v=np.roll(h,-1,axis=-2),np.roll(h,1,axis=-2);n,s=np.roll(h,1,axis=-3),np.roll(h,-1,axis=-3)
  p=np.concatenate((h,.25*((e+v)+(n+s))-h,.5*(e-v),.5*(n-s)),axis=-1)
  u=np.maximum(0,p@w['update.0.weight'].T+w['update.0.bias'])@w['update.2.weight'][:16].T+w['update.2.bias'][:16]
  return 4*np.tanh((h+.2*u)/4)

def main(final=False):
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  plan=json.loads((ROOT/'plan.json').read_text());records=json.loads((ROOT/'runs_plan.json').read_text());rows=json.loads((ROOT/'runs_analysis.json').read_text());marker=json.loads((ROOT/'SCREEN_STARTED.json').read_text())
  assert len(records)==len(rows)==1120 and len({r['id'] for r in records})==1120
  assert sha(ROOT/'plan.json')==marker['plan_sha256'] and sha(ROOT/'screen.py')==marker['code_sha256'] and sha(ROOT/'common.py')==marker['common_sha256']
  assert sha(ROOT/'runs_plan.json')==plan['records_sha256']
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED and sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  for name,h in plan['sources'].items():
    assert sha(PROJECT/name)==h,name
  old=0
  for folder,h in plan['previous_manifests'].items():
    p=PROJECT/folder/'manifest.sha256';assert sha(p)==h
    for line in p.read_text().splitlines():
      expected,name=line.split('  ',1);assert sha(p.parent/name)==expected,(folder,name);old+=1
  starts=np.load(ROOT/'starts.npz')['h'];assert starts.shape==(1120,24,24,16) and starts.dtype==np.float32
  stats=json.loads((ROOT/'initial_statistics.json').read_text())
  for i,r in enumerate(records):
    assert np.array_equal(starts[i],generate(r)),r['id']
    x=starts[i].astype(np.float64);s=stats[i]
    assert s['id']==r['id'] and abs(x.mean()-s['mean'])<1e-14 and abs(x.var()-s['variance'])<1e-13
    assert float((abs(x)>4).mean())==s['fraction_outside4']
  counts=Counter((r['family'],r['sigma']) for r in records)
  for family,sigmas,n in [('gaussian',[.05,.1,.2,.5,1,2,3,4],64),('uniform',[.5,1,2],32),('laplace',[.5,1,2],32),('spatial1',[.5,1,2],32),('spatial2',[.5,1,2],32),('channel',[.5,1,2],32),('clipped',[2,4],16),('W_gaussian',[.5,1,2],32)]:
    for sigma in sigmas:
      assert counts[family,sigma]==n
  # Analytical periodic filtering check: shifting the noise shifts only the realization.
  filter_checks=[]
  z=np.random.default_rng(999).standard_normal((24,24))
  for ell in [1,2]:
    k=kernel(ell);assert abs(k.sum()-1)<1e-14
    f=lambda a:np.fft.ifft2(np.fft.fft2(a)*np.fft.fft2(k)).real/np.sqrt((k*k).sum())
    error=float(abs(f(np.roll(z,(5,7),(0,1)))-np.roll(f(z),(5,7),(0,1))).max());assert error<1e-12
    filter_checks.append(dict(ell=ell,filter_variance=float((k*k).sum()),theoretical_neighbor_correlation=float((k*np.roll(k,1,0)).sum()/(k*k).sum()),shift_equivariance_error=error))
  W,F,target=roots();m=model_for();weights={k:v.numpy().copy() for k,v in m.state_dict().items()};rootres={}
  for name,h in [('W',W),('F0',F)]:
    d=G(m,torch.from_numpy(h[None])).numpy()[0]-h;rootres[name]=float(np.sqrt(np.mean(d*d)));assert rootres[name]<1e-12
  alltargets=np.array([np.roll(target,(dr,dc),(0,1)) for dr in range(24) for dc in range(24)])
  # Every shift is tested without assuming an origin or rotation/reflection equivalence.
  for k,mask in enumerate(alltargets):
    exact=np.flatnonzero((alltargets==mask).all((1,2)));assert k in exact
  for dr,dc in [(0,0),(23,23),(5,17),(13,1)]:
    h=np.roll(F,(dr,dc),(0,1));rms,inf,shift=periodic_rms(h,F);assert rms==inf==0 and shift==[dr,dc]
  from catalog import load_screen,shape_info
  synth=shape_info(target|np.roll(target,(12,12),(0,1)))
  assert synth['multiple_complete_template_cover'] and synth['union_missing_pixels']==0
  missing=target.copy();missing[tuple(np.argwhere(target)[0])]=False
  assert shape_info(missing)['fragment'] and not shape_info(missing)['contains_complete_F']
  data=load_screen();assert len(data['final'])==1120;canonical_checks={};maskchecks=0
  for i,r in enumerate(rows):
    assert r['id']==records[i]['id'];s=r['screen'];tail=data['tail_metrics'][:,i];mask=np.unpackbits(data['tail_masks'][-1,i]).reshape(24,24).astype(bool)
    assert r['screen_horizon'] in [1024,4096] and int(data['horizon'][i])==r['screen_horizon']
    assert int(mask.sum())==s['black'] and np.array_equal(tail[:,0],np.unpackbits(data['tail_masks'][:,i],axis=-1).sum(-1))
    assert np.array_equal(tail[1:,3],np.unpackbits(data['tail_masks'][1:,i]^data['tail_masks'][:-1,i],axis=-1).sum(-1))
    stationary=bool(((tail[:,1]<=1e-6)&(tail[:,4]<=1e-4)).all());known=bool(not mask.any() and ((tail[:,2]<=1e-5)&(tail[:,5]<=1e-3)).all())
    exact=bool((alltargets==mask).all((1,2)).any());expected='W' if known else ('exact_F_mask' if exact else ('stationary_nonwhite' if stationary and mask.any() else ('stationary_white_other' if stationary else 'unresolved')))
    assert expected==s['category'] and stationary==s['stationary']
    if r['screen_horizon']==1024:
      assert stationary or known
    key=s['canonical_key'];align=s['alignment_shift'];assert np.packbits(np.roll(mask,align,(0,1))).tobytes().hex()==key
    raw=np.packbits(mask).tobytes()
    if raw not in canonical_checks:
      best=min(np.packbits(np.roll(mask,(dr,dc),(0,1))).tobytes() for dr in range(24) for dc in range(24));assert best.hex()==key;canonical_checks[raw]=key
    overlap=(alltargets&mask).sum((1,2));assert int(overlap.max())==s['best_overlap'];assert exact==s['exact_F']
    contained=np.flatnonzero(overlap==20);union=alltargets[contained].any(0) if len(contained) else np.zeros((24,24),bool)
    assert bool(contained.size)==s['contains_complete_F'] and bool(mask.any() and np.array_equal(union,mask))==s['union_equals_mask']
    assert len(contained)==len(s['contained_F_placements']) and int((mask&~union).sum())==s['union_missing_pixels']
    initial=np.unpackbits(data['packed_masks'][0,i]).reshape(24,24);assert int(initial.sum())==r['initial_black']
    maskchecks+=32
  # Endpoints are checked with the original GPUfloat32 arithmetic in their original batch shapes.
  gpu_errors=[]
  if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32=False;m32=model_for(torch.float32,'cuda:0');ww=torch.tensor(W,dtype=torch.float32,device='cuda:0')
    for p in sorted((ROOT/'screen').glob('b*.npz')):
      a=np.load(p);h=torch.tensor(a['final'],device='cuda:0');nxt=G(m32,h);d=nxt-h;dw=h-ww
      vals=torch.stack((d.square().mean((1,2,3)).sqrt(),d.abs().amax((1,2,3)),dw.square().mean((1,2,3)).sqrt(),dw.abs().amax((1,2,3))),dim=1).cpu().numpy()
      ref=a['tail_metrics'][-1][:,[1,4,2,5]];error=float(abs(vals-ref).max());assert error<1e-6
      assert np.array_equal(np.packbits((m32.logits(h)>0).cpu().numpy().reshape(len(h),576),axis=1),a['tail_masks'][-1]);gpu_errors.append(error)
  c=np.load(ROOT/'confirmations.npz');confirmed=json.loads((ROOT/'confirmed_catalog.json').read_text());assert len(confirmed)<=48
  assert sha(ROOT/'confirmations.npz')==json.loads((ROOT/'confirmation_complete.json').read_text())['archive_sha256']
  max_numpy=0.;confirmed_masks=0
  for j,id in enumerate(c['ids']):
    assert np.array_equal(c['initial'][j],starts[int(id[1:])].astype(np.float64))
  for t in range(32):
    h=c['tail_states'][t];nxt=G(m,torch.from_numpy(h)).numpy();d=nxt-h;dw=h-W
    vals=np.stack((np.sqrt(np.mean(d*d,(1,2,3))),abs(d).max((1,2,3)),np.sqrt(np.mean(dw*dw,(1,2,3))),abs(dw).max((1,2,3))),axis=1)
    assert abs(vals-c['tail_metrics'][t][:,[1,4,2,5]]).max()<1e-12
    packed=np.packbits((m.logits(torch.from_numpy(h)).numpy()>0).reshape(len(h),576),axis=1);assert np.array_equal(packed,c['tail_masks'][t]);confirmed_masks+=len(h)
  for k,h in enumerate(c['states']):
    if k in [0,1,6,11,14]:
      original=G(m,torch.from_numpy(h)).numpy();alternative=numpy_G(h,weights);error=float(abs(original-alternative).max());assert error<1e-12;max_numpy=max(max_numpy,error)
    packed=np.packbits((m.logits(torch.from_numpy(h)).numpy()>0).reshape(len(h),576),axis=1);assert np.array_equal(packed,c['packed_masks'][k])
  for j,r in enumerate(confirmed):
    q=r['confirmation'];a=c['tail_metrics'][:,j];mask=np.unpackbits(c['tail_masks'][-1,j]).reshape(24,24).astype(bool)
    stationary=bool(((a[:,1]<=1e-10)&(a[:,4]<=1e-8)).all());known=bool(not mask.any() and ((a[:,2]<=1e-10)&(a[:,5]<=1e-8)).all());exact=bool((alltargets==mask).all((1,2)).any())
    assert stationary==q['stationary'] and exact==q['exact_F'] and (q['known_root']=='W')==known
    if q['F_root_full32_match']:
      delta=c['tail_states'][:,j]-np.roll(F,q['F_shift'],(0,1));assert (np.sqrt(np.mean(delta*delta,(1,2,3)))<=1e-10).all() and (abs(delta).max((1,2,3))<=1e-8).all()
  selection=json.loads((ROOT/'confirmation_selection.json').read_text());assert set(selection['baseline_ids'])<=set(c['ids'])
  if sum(r['screen']['black']>0 for r in rows)>=8:
    assert sum(rows[int(id[1:])]['screen']['black']>0 for id in c['ids'])>=8
  f=np.load(ROOT/'figure_data.npz');fs=json.loads((ROOT/'figure_selection.json').read_text());assert sha(ROOT/'figure_data.npz')==fs['figure_data_sha256']
  D=squareform(pdist(f['point_h'].reshape(len(f['point_h']),-1)))/96;assert abs(D-f['distance_matrix']).max()<1e-12
  for xy,record in zip(f['mds_both'],fs['MDS_runs']):
    dist=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1);stress=float(np.sqrt(((D-dist)**2).sum()/(D*D).sum()));assert abs(stress-record['normalized_stress'])<1e-12
  for j,id in enumerate(f['selected_ids']):
    k=list(c['ids']).index(id);assert np.array_equal(f['trajectory_h'][:,j],c['states'][:,k]);assert np.array_equal(f['trajectory_logits'][:,j]>0,np.unpackbits(c['packed_masks'][:,k],axis=-1).reshape(-1,24,24))
  cats=json.loads((ROOT/'morphology_catalog.json').read_text())
  for j,id in enumerate(f['main_class_ids']):
    cat=next(q for q in cats if q['id']==id);mask=np.unpackbits(np.frombuffer(bytes.fromhex(cat['canonical_key']),np.uint8)).reshape(24,24)
    assert np.array_equal(mask,f['main_atlas_masks'][j])
  for i,meta in enumerate(fs['point_metadata']):
    if meta['kind']=='reference':
      expected=W if meta['run']=='W_reference' else F
    else:
      expected=c['states'][TIMES.index(meta['time']),list(c['ids']).index(meta['run'])]
    assert np.array_equal(f['point_h'][i],expected)
  for r in rows:
    if 'precision' in r:
      i=int(r['id'][1:]);j=list(c['ids']).index(r['id']);k=TIMES.index(r['screen_horizon']);mask64=np.unpackbits(c['packed_masks'][k,j]).reshape(24,24);mask32=np.unpackbits(data['tail_masks'][-1,i]).reshape(24,24)
      assert int((mask64!=mask32).sum())==r['precision']['mask_hamming']
  source_keys={}
  for id in plan['Task37_reference_ids']:
    a=np.load(REF/'trajectories'/f'{id}.npz');source_keys[id]={k:list(a[k].shape) for k in a.files};assert a['final'].shape==(24,24,16)
  write('source_array_keys.json',dict(Task35=plan['roots_keys'],Task37=source_keys))
  if final:
    for name in ['ERGEBNISSE.md','README.md','summary.json','runs.tsv','morphology_catalog.tsv','paper_figures/captions.md']:
      assert (ROOT/name).is_file() and (ROOT/name).stat().st_size>0
    for layout in ['A','B']:
      for ext in ['pdf','svg','png']:
        assert (ROOT/f'paper_figures/Fig_seedless_{layout}.{ext}').stat().st_size>0
    assert json.loads((ROOT/'paper_figures/provenance.json').read_text())['figure_data_sha256']==sha(ROOT/'figure_data.npz')
  report=dict(passed=True,code_sha256=sha(ROOT/'verify.py'),old_manifest_entries_unchanged=old,all1120_exact_starts_regenerated=True,all_condition_sizes_verified=True,no_explicit_seed='Only iid draws or translation-equivariant filtering/channelmixing; generation source and exact seeds audited, no location selection or rejection',filter_checks=filter_checks,root_residual_RMS=rootres,translation_controls=576,synthetic_two_F_union_and_fragment_controls=True,screen_final32_mask_frames=maskchecks,screen_GPU_endpoint_metric_max_abs=max(gpu_errors) if gpu_errors else None,screen_GPU_endpoint_masks_exact=bool(gpu_errors),confirmed_final32_mask_frames=confirmed_masks,NumPy_original_one_step_max_abs=max_numpy,confirmed_initial_arrays_exact=True,precision_replays=len(confirmed),figures_linked_to_actual_states=True,joint_MDS_distances_and_stress_checked=True,source_keys_inspected=True,final_deliverables_checked=final,resources=safe())
  write('verification.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':
  parser=argparse.ArgumentParser();parser.add_argument('--final',action='store_true');main(parser.parse_args().final)
