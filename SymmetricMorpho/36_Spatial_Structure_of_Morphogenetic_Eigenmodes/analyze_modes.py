# -*- coding: utf-8 -*-
"""Reuse verified Task35 eigenpairs: localization, real subspaces and readout."""
import csv
import json
import platform
import time
import traceback
import numpy as np
import scipy
from scipy import sparse,linalg,optimize
import torch
from common import ROOT,PREV,TASK34,SOURCE,EXPECTED,sha,write,model_for,G,phase_fix,distances,spatial_stats,real_basis,ensure_storage


def table(name,rows):
  with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');out.writeheader();out.writerows(rows)


def match(values,reference):
  rows,cols=optimize.linear_sum_assignment(abs(values[:,None]-reference[None,:]))
  assert np.array_equal(rows,np.arange(len(values)))
  return cols,abs(values-reference[cols])


def local_alignment(z,e,d,target):
  flat=z.reshape(576,16);pivot=int(np.argmax(e));reference=flat[pivot]/np.linalg.norm(flat[pivot]);norms=np.linalg.norm(flat,axis=1)
  cosine=np.divide(flat@reference.conj(),norms,out=np.zeros(576,complex),where=norms>1e-30)
  result={}
  for region,mask in [('black',target),('adjacent',d==1),('other_white',d>1)]:
    weights=e.reshape(24,24)[mask];c=cosine.reshape(24,24)[mask];total=weights.sum()
    result[f'coherence_{region}']=float(np.sum(weights*abs(c)**2)/total) if total>0 else None
    result[f'signed_alignment_{region}']=float(np.sum(weights*c.real)/total) if total>0 else None
  return result


def main():
  assert not (ROOT/'MODES_STARTED.json').exists()
  clock=time.perf_counter();storage=ensure_storage();plan=json.loads((ROOT/'plan.json').read_text())
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  for name,digest in plan['Task35_sources'].items():
    assert sha(PREV/name)==digest,name
  for name,digest in plan['Task34_sources'].items():
    assert sha(TASK34/name)==digest,name
  write('MODES_STARTED.json',dict(code_sha256=sha(ROOT/'analyze_modes.py'),plan_sha256=sha(ROOT/'plan.json'),storage=storage))
  write('environment.json',dict(host=platform.node(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,
    actual_output_directory=str(ROOT),storage=storage,dtype='float64/complex128',CPU_threads=2))
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  model=model_for();w=model.readout.weight.detach().numpy()[0];unit=w/np.linalg.norm(w)
  roots=np.load(PREV/'roots.npz');F=roots['F'][0];W=roots['W'];target=np.load(PREV/'target.npz')['target'];d=distances(target)
  assert target.sum()==20 and (d==1).sum()==39 and (d>1).sum()==517
  J=sparse.load_npz(PREV/'F0_jacobian.npz');source=np.load(PREV/'F0_arnoldi128.npz');dense=np.load(PREV/'F0_dense.npz')['eigenvalues']
  indices=np.flatnonzero(abs(source['eigenvalues'])>plan['secondary_threshold']);values=source['eigenvalues'][indices]
  vectors=[];pivots=[]
  for i in indices:
    z,p=phase_fix(source['eigenvectors'][:,i]);vectors.append(z);pivots.append(p)
  vectors=np.stack(vectors);primary=abs(values)>=.98;matched,gaps=match(values,dense)
  residuals=[]
  for value,vector in zip(values,vectors):
    action=J@vector;residuals.append(float(np.linalg.norm(action-value*vector)/(np.linalg.norm(action)+abs(value))))
  assert max(residuals)<=1e-9 and gaps.max()<1e-8
  primary_expected=int((abs(dense)>=.98).sum());secondary_expected=int((abs(dense)>plan['secondary_threshold']).sum())
  complete=len(values)==secondary_expected and int(primary.sum())==primary_expected
  assert primary_expected==11 and int(primary.sum())==11
  # Real interpretation units, preserving every algebraic eigenpair in tables.
  units=[];assigned={};conjugate_error=0.
  for i,value in enumerate(values):
    if i in assigned:
      continue
    if abs(value.imag)<=1e-10:
      members=[i];representative=i;kind='real'
    else:
      j=int(np.argmin(abs(values-value.conjugate())));assert j!=i and abs(values[j]-value.conjugate())<1e-8
      members=sorted([i,j]);representative=i if value.imag>0 else j;kind='complex_pair'
      conjugate_error=max(conjugate_error,float(np.max(abs(abs(vectors[i])**2-abs(vectors[j])**2))))
    label=f'U{len(units):02d}';units.append(dict(id=label,members=members,representative=representative,kind=kind,primary=bool(primary[members].any())))
    for j in members:
      assigned[j]=label
  # Descriptive reference maps: stationary displacement, not an eigenvector.
  stationary=F-W;stationary_energy=np.sum(stationary**2,axis=-1);stationary_energy/=stationary_energy.sum()
  pair=np.load(TASK34/'reconstruction64.npz')['h_10000'][:,0];s34=np.sum((pair[1]-pair[0])**2,axis=-1);s34/=s34.sum()
  mode_rows=[];profile_rows=[];internal_rows=[];energies=[];readout=[];orth=[];covariances=[];channel=[];cov_evals=[]
  margin=np.where(target,model.logits(torch.from_numpy(F)).detach().numpy(),-model.logits(torch.from_numpy(F)).detach().numpy())
  for i,(value,vector) in enumerate(zip(values,vectors)):
    z=vector.reshape(24,24,16);e=np.sum(abs(z)**2,axis=-1);parallel=z@unit;q=z-parallel[...,None]*unit
    orth_cell=np.linalg.norm(q,axis=-1);par=float(np.sum(abs(parallel)**2));ort=float(np.sum(orth_cell**2))
    assert abs(par+ort-1)<2e-12
    Echan=np.sum(abs(z)**2,axis=(0,1));C=z.reshape(576,16).T@z.reshape(576,16).conj();evals=np.linalg.eigvalsh(C)[::-1]
    assert evals.min()>-1e-12 and abs(evals.sum()-1)<1e-12
    clipped=np.maximum(evals,0);clipped/=clipped.sum();rank=float(np.exp(-np.sum(clipped[clipped>0]*np.log(clipped[clipped>0]))))
    angle=float(np.angle(value));stats=spatial_stats(e,d,target);normcorr=float(np.corrcoef(e.ravel(),stationary_energy.ravel())[0,1])
    row=dict(mode_id=f'M{i:02d}',source_index=int(indices[i]),unit=assigned[i],primary=bool(primary[i]),
      lambda_real=float(value.real),lambda_imag=float(value.imag),modulus=float(abs(value)),phase=angle,
      decay_updates=float(-1/np.log(abs(value))),period_updates=float(2*np.pi/abs(angle)) if abs(angle)>1e-10 else None,
      temporal_behavior='decay without oscillation' if abs(value.imag)<=1e-10 and value.real>0 else ('alternating sign' if abs(value.imag)<=1e-10 else 'damped oscillatory pair'),
      residual=residuals[i],dense_reference_index=int(matched[i]),dense_match_error=float(gaps[i]),phase_pivot=int(pivots[i]),
      **stats,parallel_energy=par,orthogonal_energy=ort,internal_entropy_rank=rank,internal_participation_rank=float(1/np.sum(clipped**2)),
      max_logit_to_margin_ratio_per_unit_L2=float(np.max(abs(z@w)/margin)),
      stationary_energy_Pearson=normcorr,stationary_energy_Bhattacharyya=float(np.sum(np.sqrt(e*stationary_energy))),
      stationary_energy_intersection=float(np.minimum(e,stationary_energy).sum()),**local_alignment(z,e,d,target))
    mode_rows.append(row);energies.append(e);readout.append(parallel);orth.append(orth_cell);covariances.append(C);channel.append(Echan);cov_evals.append(evals)
    for distance in np.unique(d):
      mask=d==distance;total=float(e[mask].sum());profile_rows.append(dict(mode_id=row['mode_id'],unit=row['unit'],distance=int(distance),
        cells=int(mask.sum()),shell_total_energy=total,shell_mean_energy_per_cell=total/int(mask.sum()),
        cumulative_energy=float(e[d<=distance].sum())))
    for a in range(16):
      internal_rows.append(dict(mode_id=row['mode_id'],channel=a,channel_energy=float(Echan[a]),covariance_eigenvalue=float(evals[a])))
  energy=np.stack(energies);read=np.stack(readout);orth=np.stack(orth)
  subspace_energy=[];subspace_rows=[];subspace_meta=[]
  other=np.load(PREV/'F0_arnoldi64.npz');other_values=other['eigenvalues'];other_indices,other_gaps=match(values,other_values)
  assert other_gaps.max()<1e-8
  for item in units:
    ids=item['members'];B,svals=real_basis([vectors[i] for i in ids]);C,_=real_basis([other['eigenvectors'][:,other_indices[i]] for i in ids])
    angles=linalg.subspace_angles(B,C);e=np.sum(B.reshape(24,24,16,-1)**2,axis=(2,3))/B.shape[1]
    subspace_energy.append(e);subspace_rows.append(dict(unit=item['id'],members=','.join(f'M{i:02d}' for i in ids),kind=item['kind'],
      rank=B.shape[1],primary=item['primary'],max_principal_angle_rad=float(angles.max()),basis_condition=float(svals[0]/svals[B.shape[1]-1]),
      **spatial_stats(e,d,target)))
    subspace_meta.append(dict(**item,real_rank=B.shape[1],principal_angles=angles.tolist()))
  # Near eigenvalue clusters are closed under conjugacy; interpret their projector.
  adjacency=abs(values[:,None]-values[None,:])<=plan['near_cluster_threshold'];seen=set();clusters=[];cluster_energy=[]
  for i in range(len(values)):
    if i in seen:
      continue
    ids={i};stack=[i]
    while stack:
      j=stack.pop()
      for k in np.flatnonzero(adjacency[j]):
        if int(k) not in ids:
          ids.add(int(k));stack.append(int(k))
    if len(ids)<2:
      continue
    if all(assigned[j]==assigned[i] for j in ids):
      continue
    for j in list(ids):
      ids.update(next(u['members'] for u in units if u['id']==assigned[j]))
    ids=sorted(ids)
    if any(set(ids)==set(c['members']) for c in clusters):
      continue
    seen.update(ids);B,svals=real_basis([vectors[j] for j in ids]);C,_=real_basis([other['eigenvectors'][:,other_indices[j]] for j in ids])
    angles=linalg.subspace_angles(B,C);e=np.sum(B.reshape(24,24,16,-1)**2,axis=(2,3))/B.shape[1]
    clusters.append(dict(cluster_id=f'C{len(clusters):02d}',members=ids,rank=B.shape[1],max_principal_angle_rad=float(angles.max()),
      basis_condition=float(svals[0]/svals[B.shape[1]-1]),statistics=spatial_stats(e,d,target)))
    cluster_energy.append(e)
  # Homogeneous Fourier controls are complex envelopes, not standing-wave snapshots.
  wf=np.load(PREV/'W_fourier.npz');rho=wf['rho'].copy();rho[0,0]=-1;ny,nx=np.unravel_index(np.argmax(rho),rho.shape)
  r,c=np.indices((24,24));W_vectors=[];W_stats=[]
  for label,yy,xx in [('W_uniform',0,0),('W_slow_nonuniform',int(ny),int(nx))]:
    z=wf['eigenvectors'][yy,xx,:,0];v=np.exp(2j*np.pi*(xx*c-yy*r)/24)[...,None]*z;v,_=phase_fix(v.ravel())
    v=v.reshape(24,24,16);e=np.sum(abs(v)**2,axis=-1);assert abs(e-1/576).max()<1e-14
    W_vectors.append(v);W_stats.append(dict(label=label,nx=xx,ny=yy,**spatial_stats(e,d,target)))
  table('modes.tsv',mode_rows);table('spatial_profiles.tsv',profile_rows);table('channels.tsv',internal_rows);table('subspaces.tsv',subspace_rows)
  np.savez_compressed(ROOT/'modes.npz',eigenvalues=values,vectors=vectors,source_indices=indices,primary=primary,residuals=residuals,
    energy=energy,amplitude=np.sqrt(energy),readout_parallel=read,orthogonal_norm=orth,channel_energy=channel,
    covariance=covariances,covariance_eigenvalues=cov_evals,phase_pivots=pivots,
    unit_projector_energy=subspace_energy,cluster_projector_energy=np.stack(cluster_energy) if clusters else np.empty((0,24,24)),
    W_vectors=W_vectors,stationary_FW_energy=stationary_energy,stationary_Task34_energy=s34,target=target,distance_F=d,readout_w=w,
    F_root=F,W_root=W,dense_eigenvalues=dense,W_all_eigenvalues=wf['eigenvalues'],readout_margin=margin)
  write('units.json',subspace_meta);write('clusters.json',clusters)
  primary_units=[u for u in units if u['primary']];primary_rows=[mode_rows[u['representative']] for u in primary_units]
  write('modes_summary.json',dict(primary_algebraic=int(primary.sum()),primary_real_units=len(primary_units),secondary_algebraic=len(values),
    secondary_real_units=len(units),expected_primary=primary_expected,expected_secondary=secondary_expected,secondary_complete=complete,
    W_rho=plan['secondary_threshold'],maximum_eigenpair_residual=max(residuals),maximum_dense_match_error=float(gaps.max()),
    conjugate_envelope_max_abs=conjugate_error,near_clusters=clusters,W_controls=W_stats,
    stationary_FW=spatial_stats(stationary_energy,d,target),stationary_Task34=spatial_stats(s34,d,target),
    stationary_reference_max_energy_difference=float(abs(stationary_energy-s34).max()),
    primary_Neff_range=[min(x['N_eff'] for x in primary_rows),max(x['N_eff'] for x in primary_rows)],
    primary_parallel_range=[min(x['parallel_energy'] for x in primary_rows),max(x['parallel_energy'] for x in primary_rows)],
    primary_energy_within4_range=[min(x['within_d4'] for x in primary_rows),max(x['within_d4'] for x in primary_rows)],
    primary_units=primary_units,elapsed_seconds=time.perf_counter()-clock,code_sha256=sha(ROOT/'analyze_modes.py')))
  ensure_storage();print('Mode analysis completed',len(values),'algebraic modes;',len(primary_units),'primary realunits',flush=True)


if __name__=='__main__':
  try:
    main()
  except Exception:
    write('modes_failure.json',dict(traceback=traceback.format_exc()));raise
