# -*- coding: utf-8 -*-
"""Independent audit of spectral coverage, localization, projections and probes."""
import argparse
from collections import deque
import csv
import json
import numpy as np
from scipy import sparse,optimize,linalg
import torch
from common import ROOT,PREV,TASK34,SOURCE,EXPECTED,sha,write,model_for,G


def bfs(target):
  d=np.full((24,24),999,int);queue=deque()
  for r,c in np.argwhere(target):
    d[r,c]=0;queue.append((int(r),int(c)))
  while queue:
    r,c=queue.popleft()
    for rr,cc in [((r+1)%24,c),((r-1)%24,c),(r,(c+1)%24),(r,(c-1)%24)]:
      if d[rr,cc]>d[r,c]+1:
        d[rr,cc]=d[r,c]+1;queue.append((rr,cc))
  return d


def main(read_only=False,final=False):
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True);m=model_for()
  plan=json.loads((ROOT/'plan.json').read_text());run=json.loads((ROOT/'run.json').read_text());assert run['completed']
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  for name,digest in run['code_hashes'].items():
    assert sha(ROOT/name)==digest
  for name,digest in run['npz_hashes'].items():
    assert sha(ROOT/name)==digest
  assert sha(ROOT/'plan.json')==run['plan_sha256']
  old_entries=0
  from common import PROJECT
  for folder,digest in plan['previous_manifests'].items():
    path=PROJECT/folder/'manifest.sha256';assert sha(path)==digest
    for line in path.read_text(encoding='utf-8').splitlines():
      expected,name=line.split('  ',1);assert sha(path.parent/name)==expected,(folder,name);old_entries+=1
  for folder,key in [(PREV,'Task35_sources'),(TASK34,'Task34_sources')]:
    for name,digest in plan[key].items():
      assert sha(folder/name)==digest
  data=dict(np.load(ROOT/'modes.npz'));target=data['target'];distance=bfs(target)
  assert np.array_equal(target,np.load(PREV/'target.npz')['target']) and target.sum()==20
  assert np.array_equal(distance,data['distance_F']) and (distance==1).sum()==39 and (distance>1).sum()==517
  J=sparse.load_npz(PREV/'F0_jacobian.npz');source=np.load(PREV/'F0_arnoldi128.npz');values=data['eigenvalues'];vectors=data['vectors'];rows=list(csv.DictReader((ROOT/'modes.tsv').open(encoding='utf-8'),delimiter='\t'))
  assert vectors.shape==(45,9216) and vectors.dtype==np.complex128
  dense=np.load(PREV/'F0_dense.npz')['eigenvalues'];rho=float(abs(np.load(PREV/'W_fourier.npz')['eigenvalues']).max())
  assert (abs(dense)>=.98).sum()==11 and (abs(dense)>rho).sum()==45 and (abs(values)>=.98).sum()==11
  ii,jj=optimize.linear_sum_assignment(abs(values[:,None]-dense[None,:]));gaps=abs(values-dense[jj]);assert len(set(jj))==45 and gaps.max()<1e-8
  w=m.readout.weight.detach().numpy()[0];u=w/np.linalg.norm(w);projection_error=0.;eigen_error=0.;metric_error=0.
  for i,(value,v) in enumerate(zip(values,vectors)):
    assert abs(np.linalg.norm(v)-1)<1e-12
    pivot=int(data['phase_pivots'][i]);original=source['eigenvectors'][:,data['source_indices'][i]];original/=np.linalg.norm(original)
    assert pivot==int(np.argmax(abs(original))) and abs(v[pivot].imag)<1e-13 and v[pivot].real>0
    action=J@v;res=float(np.linalg.norm(action-value*v)/(np.linalg.norm(action)+abs(value)))
    eigen_error=max(eigen_error,res);assert res<=1e-9
    z=v.reshape(24,24,16);energy=np.sum(abs(z)**2,axis=-1)
    assert np.allclose(energy,data['energy'][i],atol=1e-15,rtol=1e-13)
    assert abs(energy.sum()-1)<1e-12
    par=z@u;q=z-par[...,None]*u;perr=abs(np.sum(abs(par)**2)+np.sum(abs(q)**2)-1);projection_error=max(projection_error,float(perr));assert perr<1e-12
    assert np.allclose(par,data['readout_parallel'][i],atol=1e-14,rtol=1e-12)
    assert np.allclose(np.linalg.norm(q,axis=-1),data['orthogonal_norm'][i],atol=1e-14,rtol=1e-12)
    assert np.allclose(np.sum(abs(z)**2,axis=(0,1)),data['channel_energy'][i],atol=1e-14,rtol=1e-12)
    C=sum(np.outer(cell,cell.conj()) for cell in z.reshape(576,16))
    assert np.allclose(C,data['covariance'][i],atol=1e-13,rtol=1e-12)
    Neff=1/np.dot(energy.ravel(),energy.ravel());metric_error=max(metric_error,abs(Neff-float(rows[i]['N_eff'])))
    assert abs(Neff-float(rows[i]['N_eff']))<1e-10 and 1-1e-12<=Neff<=576+1e-10
    assert abs(float(rows[i]['energy_black'])-energy[target].sum())<1e-12
    assert abs(float(rows[i]['energy_adjacent'])-energy[distance==1].sum())<1e-12
    assert abs(float(rows[i]['energy_other_white'])-energy[distance>1].sum())<1e-12
    assert abs(float(rows[i]['mean_distance'])-np.sum(energy*distance))<1e-12
    for d in [0,1,2,3,4,6,8]:
      assert abs(float(rows[i][f'within_d{d}'])-energy[distance<=d].sum())<1e-12
    for fraction,label in [(.5,'d50'),(.9,'d90'),(.95,'d95')]:
      expected=min(d for d in np.unique(distance) if energy[distance<=d].sum()>=fraction)
      assert int(rows[i][label])==expected
    if abs(value.imag)>1e-10:
      j=int(np.argmin(abs(values-value.conjugate())));assert j!=i and abs(values[j]-value.conjugate())<1e-8
      assert np.allclose(data['energy'][i],data['energy'][j],atol=1e-12,rtol=1e-9)
      assert rows[i]['unit']==rows[j]['unit']
    else:
      assert value.real>0 and rows[i]['temporal_behavior']=='decay without oscillation' and not rows[i]['period_updates']
  units=json.loads((ROOT/'units.json').read_text());assert len(units)==35 and sum(u['primary'] for u in units)==9
  rank_sum=0;subspace_error=0.
  for i,item in enumerate(units):
    ids=item['members'];A=np.column_stack([p for j in ids for p in [vectors[j].real,vectors[j].imag] if np.linalg.norm(p)>1e-12])
    Q,s,_=np.linalg.svd(A,full_matrices=False);rank=int((s>1e-12*s[0]).sum());Q=Q[:,:rank];rank_sum+=rank
    e=np.sum(Q.reshape(576,16,rank)**2,axis=(1,2))/rank
    err=float(abs(e.reshape(24,24)-data['unit_projector_energy'][i]).max());subspace_error=max(subspace_error,err);assert err<1e-12
  assert rank_sum==45
  clusters=json.loads((ROOT/'clusters.json').read_text())
  for i,c in enumerate(clusters):
    A=np.column_stack([p for j in c['members'] for p in [vectors[j].real,vectors[j].imag] if np.linalg.norm(p)>1e-12]);Q,s,_=np.linalg.svd(A,full_matrices=False);rank=c['rank']
    e=np.sum(Q[:,:rank].reshape(24,24,16,rank)**2,axis=(2,3))/rank
    assert np.allclose(e,data['cluster_projector_energy'][i],atol=1e-12)
  for vector in data['W_vectors']:
    e=np.sum(abs(vector)**2,axis=-1);assert abs(e-1/576).max()<1e-14 and abs(1/(e*e).sum()-576)<1e-9
  roots=np.load(PREV/'roots.npz');assert np.array_equal(data['F_root'],roots['F'][0]) and np.array_equal(data['W_root'],roots['W'])
  stationary=np.sum((roots['F'][0]-roots['W'])**2,axis=-1);stationary/=stationary.sum()
  assert np.allclose(stationary,data['stationary_FW_energy'],atol=1e-15,rtol=1e-12)
  reference_pair=np.load(TASK34/'reconstruction64.npz')['h_10000'][:,0]
  reference_energy=np.sum((reference_pair[1]-reference_pair[0])**2,axis=-1);reference_energy/=reference_energy.sum()
  assert np.allclose(reference_energy,data['stationary_Task34_energy'],atol=1e-15,rtol=1e-12)
  with torch.inference_mode():
    root_residual=G(m,torch.from_numpy(roots['F'][0][None]))[0].numpy()-roots['F'][0]
  assert abs(root_residual).max()<1e-10 and np.sqrt(np.mean(root_residual**2))<1e-12
  mode_stats={r['mode_id']:r for r in rows};profile_rows=list(csv.DictReader((ROOT/'spatial_profiles.tsv').open(encoding='utf-8'),delimiter='\t'))
  for row in profile_rows:
    i=int(row['mode_id'][1:]);d=int(row['distance']);mask=distance==d;e=data['energy'][i]
    assert int(row['cells'])==mask.sum() and abs(float(row['shell_total_energy'])-e[mask].sum())<1e-12
    assert abs(float(row['shell_mean_energy_per_cell'])-e[mask].mean())<1e-12
  total_masks=0;demo_results=[]
  for record in json.loads((ROOT/'demonstrations.json').read_text()):
    demo=dict(np.load(ROOT/record['file']));amps=demo['amplitudes'];n=len(amps);root=roots['F'][0];control=n
    assert demo['snapshot_h'].shape==(9,n+1,24,24,16) and demo['snapshot_h'].dtype==np.float64
    with torch.inference_mode():
      first=G(m,torch.from_numpy(demo['initial_h'])).numpy()
    assert abs(first-demo['snapshot_h'][1]).max()<1e-12
    assert np.array_equal(demo['initial_h'][n],root) if not record['reuse_Task35'] else np.linalg.norm(demo['initial_h'][n]-root)<1e-12
    B=demo['basis'];dual=demo['dual'];A=demo['coordinate_matrix']
    assert abs(dual@B-np.eye(B.shape[1])).max()<1e-12
    assert np.linalg.norm(J@B-B@A)/np.linalg.norm(J@B)<1e-9
    masks=np.unpackbits(demo['packed_masks'],axis=-1).reshape(513,n+1,24,24).astype(bool)
    assert np.array_equal((masks!=target).sum((2,3)),demo['mask_errors']);total_masks+=513*(n+1)
    assert np.allclose(np.sqrt(np.mean((demo['initial_h'][:n]-root)**2,axis=(1,2,3))),amps,rtol=2e-8)
    lin=(demo['initial_h'][:n]-root).reshape(n,9216).T.copy()
    for t in range(513):
      assert np.allclose(np.sqrt(np.mean(lin*lin,axis=0)),demo['linear_RMS'][t],atol=1e-22,rtol=1e-12)
      if t in demo['snapshot_times']:
        k=list(demo['snapshot_times']).index(t);h=demo['snapshot_h'][k];delta=h-root;paired=h[:n]-h[n]
        assert np.allclose(np.sqrt(np.mean(delta*delta,axis=(1,2,3))),demo['RMS'][t],atol=1e-22,rtol=1e-12)
        assert np.allclose(lin.T.reshape(n,24,24,16),demo['snapshot_linear'][k],atol=1e-20,rtol=1e-12)
        assert np.allclose((dual@paired.reshape(n,9216).T).T,demo['coords_nonlinear'][t],atol=1e-20,rtol=1e-12)
        err=np.sqrt(np.mean((paired-lin.T.reshape(n,24,24,16))**2,axis=(1,2,3)))
        assert np.allclose(err,demo['paired_error_RMS'][t],atol=1e-22,rtol=1e-12)
        with torch.inference_mode():
          actual=m.logits(torch.from_numpy(h)).numpy()>0
        assert np.array_equal(actual,masks[t])
      lin=J@lin
    if record['reuse_Task35']:
      source=np.load(PREV/'F0_relaxation.npz');r=json.loads((PREV/'F0_trials.json').read_text());ids=[x['source_trial'] for x in record['source_matches']]+[r['control_index']]
      dense0=source['dense_h'][0,ids];assert np.array_equal(dense0,demo['initial_h'])
      for match_info in record['checkpoint_matches']:
        assert match_info['max_abs']<1e-12
        time=match_info['t'];src=source['checkpoint_h'][list(source['checkpoint_times']).index(time),ids]
        actual=demo['snapshot_h'][list(demo['snapshot_times']).index(time)]
        assert abs(src-actual).max()<1e-12
    demo_results.append(dict(unit=record['unit'],trials=n,reuse=record['reuse_Task35'],dual_error=record['dual_identity_max_abs'],invariance=record['invariance_relative_error']))
  assert len(run['selected_units'])==3
  final_files=0
  if final:
    for name in ['ERGEBNISSE.md','README.md','plan.json','summary.json','modes.tsv','spatial_profiles.tsv','figure_index.json']:
      assert (ROOT/name).is_file(),name
    figures=json.loads((ROOT/'figure_index.json').read_text());assert len(figures)==17
    for fig in figures:
      assert (ROOT/fig['png']).is_file();final_files+=1
      if fig['svg']:
        assert (ROOT/fig['svg']).is_file();final_files+=1
    assert sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())<512*2**20
  report=dict(passed=True,verification_code_sha256=sha(ROOT/'verify.py'),source_manifests_unchanged_entries=old_entries,
    primary_algebraic=11,primary_real_units=9,secondary_algebraic=45,secondary_real_units=35,secondary_complete=True,
    max_eigenpair_residual=eigen_error,max_dense_match_error=float(gaps.max()),max_projection_identity_error=projection_error,
    max_Neff_recompute_error=metric_error,unit_projector_recompute_max_abs=subspace_error,
    periodic_distances_BFS_checked=True,region_counts=[20,39,517],W_envelopes_uniform=True,
    all513_update_masks_checked=total_masks,demonstrations=demo_results,original_model_unchanged=True,
    no_dense_recalculation=True,complete_deliverable_primary_arrays=True,final_deliverables_checked=final,figure_files_checked=final_files)
  if not read_only:
    write('verification.json',report)
  print(json.dumps(report,indent=2))


if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('--read-only',action='store_true');p.add_argument('--final',action='store_true');args=p.parse_args();main(args.read_only,args.final)
