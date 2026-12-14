"""Source-only individuality, residual covariance and prespecified block tests."""
import csv
import json
import time
import numpy as np
from prepare import ROOT,SOURCE,sha,write

def tsv(name,rows):
  with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def cosine(a,b,axis=-1):
  dot=np.sum(a*b,axis=axis);den=np.sqrt(np.sum(a*a,axis=axis)*np.sum(b*b,axis=axis))
  return np.divide(dot,den,out=np.full_like(dot,np.nan,dtype='float64'),where=den>0)
def S(a,b):
  den=float(np.sqrt(np.sum(a*a)*np.sum(b*b)))
  return float(np.sum(a*b)/den) if den>0 else None
def eig(c):
  values,axes=np.linalg.eigh((c+c.T)/2);order=np.argsort(values)[::-1];values=values[order];axes=axes[:,order]
  minimum=float(values.min());assert minimum>=-1e-10*max(1.,float(values.max()))
  values=np.maximum(values,0)
  for k in range(16):
    j=np.argmax(abs(axes[:,k]));axes[:,k]*=1 if axes[j,k]>=0 else -1
  total=values.sum();info=dict(trace=float(total),participation_ratio=float(total*total/(values@values)) if total>0 else None,
    min_raw_eigenvalue=minimum,near_degenerate_pairs=[[k+1,k+2] for k in range(15) if values[k]-values[k+1]<=1e-6*values[0]])
  return values,axes,info

def main():
  assert not (ROOT/'results.json').exists(),'No automatic repeated analysis'
  start=time.perf_counter();plan=json.loads((ROOT/'plan.json').read_text())
  for name,value in plan['source_hashes'].items():
    assert sha(SOURCE/name)==value
  audit25=json.loads((SOURCE/'audit.json').read_text());sim25=json.loads((SOURCE/'simulation.json').read_text());org=json.loads((SOURCE/'organisms.json').read_text())
  assert audit25['passed'] and audit25['variant']=='B' and audit25['geometry_all576_seeds'] and audit25['target_count']==20
  assert sim25['complete'] and sim25['rollouts']==32 and sim25['max_time']==48 and sim25['theta_bitwise_frozen_all_steps'] and sim25['nca_weights_bitwise_unchanged']
  raw=np.load(SOURCE/'raw_full.npz');basis=np.load(SOURCE/'pca_basis.npz')
  assert raw['h'].shape==(32,49,24,24,16) and raw['logits'].shape==(32,49,24,24)
  assert np.array_equal(raw['times'],np.arange(49)) and np.array_equal(raw['data_seeds'],np.arange(251000,251032))
  assert all(o['organism']==i and o['seed_position']==int(raw['seed_positions'][i]) and o['data_seed']==251000+i and o['phi']==o['sigma']==0 for i,o in enumerate(org))
  h=raw['h'].reshape(32,49,576,16).astype('float64');ll=raw['logits'].reshape(32,49,576).astype('float64');target=raw['target_mask'].ravel();ti=raw['target_indices']
  assert np.isfinite(h).all() and np.isfinite(ll).all() and target.sum()==20 and not target[0] and target[552]
  coords=raw['target_rowcol'];assert np.array_equal((coords[0]%24)*24+coords[1]%24,ti) and np.array_equal(np.flatnonzero(target),np.sort(ti))
  w=raw['readout_w'].astype('float64');b=float(raw['readout_b']);wnorm=np.linalg.norm(w);parallel=w/wnorm;Eglobal=basis['eigenvectors']
  assert np.array_equal(w,basis['readout_w']) and b==float(basis['readout_b']) and np.allclose(Eglobal.T@Eglobal,np.eye(16),atol=1e-12)
  linear_error=float(np.max(abs(h@w+b-ll)));assert linear_error<2e-5
  exact48=((ll[:,-1]>0)==target).all(1);initial_noise=h[:,0].copy();initial_noise[:,0,:4]-=2
  # Canonical alignment is confirmed; deliberately no second translation applied.
  initial_hashes=[]
  for i,p in enumerate(raw['seed_positions']):
    absolute=np.roll(raw['h'][i,0],(int(p)//24,int(p)%24),axis=(0,1))
    import hashlib
    value=hashlib.sha256(absolute.tobytes()).hexdigest();assert value==str(raw['h0_sha256'][i]);initial_hashes.append(value)
  write('audit.json',dict(passed=True,source_hashes=plan['source_hashes'],checkpoint_sha256=audit25['checkpoint_sha256'],source_shape=[32,49,24,24,16],
    already_canonical_no_extra_translation=True,seed_not_F=True,F_cells=20,exact48_count=int(exact48.sum()),exceptions=np.flatnonzero(~exact48).tolist(),
    unique_initial_states=len(set(initial_hashes)),seed_marked_channel_mean=float(h[:,0,0,:4].mean()),demarked_noise_sd=float(initial_noise.std()),
    max_linear_readout_error=linear_error,source_theta_frozen=sim25['theta_bitwise_frozen_all_steps'],source_weights_unchanged=sim25['nca_weights_bitwise_unchanged'],
    plan_sha256=sha(ROOT/'plan.json'),no_rollout=True))
  assert exact48.all(),'Finished-F analysis stopped: explicit mask exceptions saved in audit.json'
  u,v=np.meshgrid(np.arange(-6,7),np.arange(-6,7));uv=np.stack((u.ravel(),v.ravel()),1);localidx=(-uv[:,1]%24)*24+uv[:,0]%24
  localmask=np.zeros(576,bool);localmask[localidx]=True
  regions={'F':target,'seed':np.arange(576)==0,'local_background':localmask&~target,'full_grid':np.ones(576,bool)}
  assert [int(mask.sum()) for mask in regions.values()]==[20,1,149,576]
  m=h.mean(0);e=h-m[None];V=np.sum(e*e,axis=-1).mean(0);RMS=np.sqrt(V)
  aa,bb=np.triu_indices(32,1);assert len(aa)==496
  sf=m[-1,target];ca,cb=np.triu_indices(20,1);spatial_norm=float(np.sqrt(np.mean(np.sum((sf[ca]-sf[cb])**2,axis=-1))))
  assert spatial_norm>0
  pair_mean=np.empty((49,576));pair_rms=np.empty((49,576));rt=[];individual=[]
  for t in range(49):
    distances=np.sqrt(np.sum((h[aa,t]-h[bb,t])**2,axis=-1));pair_mean[t]=distances.mean(0);pair_rms[t]=np.sqrt((distances**2).mean(0))
    assert np.allclose(pair_rms[t]**2,2*32/31*V[t],atol=1e-13)
    for name,mask in regions.items():
      ncell=int(mask.sum());er=e[:,t,mask];nrms=np.sqrt(np.mean(np.sum(er*er,axis=-1),axis=1));logres=ll[:,t,mask]-ll[:,t,mask].mean(0)
      rr=float(np.sqrt(V[t,mask].mean()));pr=float(np.sqrt((distances[:,mask]**2).mean()));pm=float(distances[:,mask].mean())
      floor=float(np.sqrt(np.mean(np.sum((np.finfo(np.float32).eps*np.maximum(1,abs(h[:,t,mask])))**2,axis=-1))))
      row=dict(region=name,time=t,n_organisms=32,n_cells=ncell,n_pairs=496,mean_V=float(V[t,mask].mean()),rms_residual=rr,
        mean_cell_RMS=float(RMS[t,mask].mean()),pair_mean_euclidean=pm,pair_RMS_distance=pr,
        individual_RMS_mean=float(nrms.mean()),individual_RMS_sd=float(nrms.std(ddof=1)),
        logit_population_RMS=float(np.sqrt(np.mean(logres**2))),
        pairRMS_over_fixed_F_spatial_RMS=pr/spatial_norm,float32_ULP_RMS_proxy=floor,numerically_small=bool(rr<=10*floor))
      rt.append(row)
      for n in range(32):
        individual.append(dict(organism=n,region=name,time=t,n_cells=ncell,residual_RMS=float(nrms[n]),
          logit_residual_RMS=float(np.sqrt(np.mean(logres[n]**2)))))
  # Residual PCA explicitly removes the mean at EACH POSITION before covariance.
  pca_rows=[];pca_info={};pca_arrays={};global_rows=[]
  for name in ('F','local_background'):
    mask=regions[name];er=e[:,-1,mask];flat=er.reshape(-1,16);cov=flat.T@flat/len(flat);values,axes,info=eig(cov)
    scores=er@axes;gscore=er@Eglobal;rv=float(parallel@cov@parallel);orth=float(np.trace(cov)-rv)
    fit=h[:24,-1,mask];fm=fit.mean(0);fr=fit-fm;fc=fr.reshape(-1,16);fitcov=fc.T@fc/len(fc);fv,fe,fi=eig(fitcov)
    held=h[24:,-1,mask]-fm;heldscore=held@fe;held_energy=(held*held).sum()
    transfer=float(np.sum(heldscore[...,:3]**2)/held_energy) if held_energy>0 else None
    info.update(cells=int(mask.sum()),population_observations=len(flat),readout_parallel_variance=rv,orthogonal_variance=orth,
      readout_parallel_fraction=rv/info['trace'],parallel_RMS=float(np.sqrt(max(rv,0))),orthogonal_RMS=float(np.sqrt(max(orth,0))),
      expected_logit_population_RMS=float(wnorm*np.sqrt(max(rv,0))),original_split24_fit=fi,heldout8_energy_PC1_3=transfer)
    pca_info[name]=info
    pca_arrays[name+'_covariance']=cov;pca_arrays[name+'_eigenvalues']=values;pca_arrays[name+'_axes']=axes;pca_arrays[name+'_scores']=scores
    pca_arrays[name+'_indices']=np.flatnonzero(mask);pca_arrays[name+'_global_scores']=gscore
    pca_arrays[name+'_fit24_position_means']=fm;pca_arrays[name+'_fit24_axes']=fe;pca_arrays[name+'_fit24_eigenvalues']=fv
    pca_arrays[name+'_heldout8_scores_fit24']=heldscore
    for k in range(16):
      pca_rows.append(dict(region=name,pc=k+1,eigenvalue=float(values[k]),variance_fraction=float(values[k]/values.sum()),cumulative_variance=float(values[:k+1].sum()/values.sum()),
        trace=info['trace'],PR=info['participation_ratio'],readout_loading=float(w@axes[:,k])))
      gv=float(np.mean(gscore[...,k]**2));global_rows.append(dict(region=name,global_PC=k+1,residual_variance=gv,fraction=gv/info['trace']))
  np.savez_compressed(ROOT/'residual_pca.npz',**pca_arrays)
  # Shared whole-organism permutations across endpoints, never cells/channels.
  rng=np.random.default_rng(280028);perms=np.stack([rng.permutation(32) for _ in range(999)])
  memory=[];memory_ind=[];pair_memory=[];null_arrays={};jackknife_rows=[]
  for name in ('F','seed','local_background'):
    mask=regions[name];A=e[:,0,mask];af=A.reshape(32,-1);ga=af@af.T;da=ga[aa,aa]+ga[bb,bb]-2*ga[aa,bb]
    for t in (1,2,6,16,32,48):
      B=e[:,t,mask];bf=B.reshape(32,-1);C=af@bf.T;gb=bf@bf.T;den=np.sqrt(np.sum(af*af)*np.sum(bf*bf));score=S(af,bf)
      assert den>0 and score is not None
      null=C[np.arange(32)[None,:],perms].sum(1)/den
      p2=float((1+np.count_nonzero(abs(null)>=abs(score)))/1000);p1=float((1+np.count_nonzero(null>=score))/1000)
      delta=float(score-null.mean());zscore=delta/float(null.std(ddof=1)) if null.std(ddof=1)>0 else None
      allcos=cosine(A,B,axis=-1);orgcos=cosine(af,bf,axis=-1)
      for n in range(32):
        memory_ind.append(dict(region=name,time=t,organism=n,n_cells=int(mask.sum()),field_cosine=float(orgcos[n]) if np.isfinite(orgcos[n]) else None,
          mean_cell16D_cosine=float(np.nanmean(allcos[n])) if np.isfinite(allcos[n]).any() else None,
          normalized_covariance_contribution=float(32*np.sum(A[n]*B[n])/den)))
      # Pair differences cancel common means, but pairs remain dependent.
      numerator=C[aa,aa]+C[bb,bb]-C[aa,bb]-C[bb,aa];db=gb[aa,aa]+gb[bb,bb]-2*gb[aa,bb]
      paircos=np.divide(numerator,np.sqrt(np.maximum(da*db,0)),out=np.full(496,np.nan),where=da*db>0)
      cellcos=cosine(A[aa]-A[bb],B[aa]-B[bb],axis=-1)
      for k,(n1,n2) in enumerate(zip(aa,bb)):
        pair_memory.append(dict(region=name,time=t,organism_A=int(n1),organism_B=int(n2),field_difference_cosine=float(paircos[k]),mean_cell_difference_cosine=float(np.nanmean(cellcos[k]))))
      leave=np.array([np.nanmean(paircos[(aa!=n)&(bb!=n)]) for n in range(32)])
      jk=float(np.sqrt(31/32*np.sum((leave-leave.mean())**2)))
      for n in range(32):
        jackknife_rows.append(dict(region=name,time=t,omitted_organism=n,pair_mean_leave_one_out=float(leave[n])))
      # Block-permuted pair direction null, not an independent496-pair test.
      pa=perms[:,aa];pb=perms[:,bb]
      pn=C[aa[None,:],pa]+C[bb[None,:],pb]-C[aa[None,:],pb]-C[bb[None,:],pa]
      pd=gb[pa,pa]+gb[pb,pb]-2*gb[pa,pb]
      pden=np.sqrt(np.maximum(da[None,:]*pd,0));pnull=np.divide(pn,pden,out=np.full_like(pn,np.nan),where=pden>0)
      pnullmean=np.nanmean(pnull,axis=1)
      regionrow=next(v for v in rt if v['region']==name and v['time']==t)
      memory.append(dict(region=name,time=t,primary=bool(name=='F' and t==48),n_organisms=32,n_cells=int(mask.sum()),permutations=999,
        S_observed=score,null_mean=float(null.mean()),null_sd=float(null.std(ddof=1)),difference_from_null=delta,standardized_effect=zscore,
        percentile_signed=float((100*np.count_nonzero(null<=score))/999),p_two_sided=p2,p_positive_one_sided=p1,
        null_q025=float(np.quantile(null,.025)),null_q975=float(np.quantile(null,.975)),end_residual_RMS=regionrow['rms_residual'],numerically_small=regionrow['numerically_small'],
        organism_field_cosine_mean=float(np.nanmean(orgcos)),organism_field_cosine_sd=float(np.nanstd(orgcos,ddof=1)),
        pair_field_cosine_mean=float(np.nanmean(paircos)),pair_field_cosine_sd_descriptive=float(np.nanstd(paircos,ddof=1)),pair_mean_organism_jackknife_SE=jk,
        pair_null_mean=float(pnullmean.mean()),pair_null_q025=float(np.quantile(pnullmean,.025)),pair_null_q975=float(np.quantile(pnullmean,.975))))
      null_arrays[name+'_t'+str(t)+'_S_null']=null;null_arrays[name+'_t'+str(t)+'_pair_mean_null']=pnullmean
  brng=np.random.default_rng(280029);boots=[];A=e[:,0,regions['F']];B=e[:,-1,regions['F']]
  for _ in range(1000):
    ids=brng.integers(32,size=32);aa0=A[ids];bb0=B[ids];aa0=aa0-aa0.mean(0);bb0=bb0-bb0.mean(0)
    boots.append(S(aa0,bb0))
  assert all(x is not None for x in boots)
  np.savez_compressed(ROOT/'memory_nulls.npz',permutations=perms,bootstrap_F48=np.array(boots),**null_arrays)
  # Source-fixed example0 vs1; no selection by magnitude.
  exdiff=h[0]-h[1];exnorm=np.linalg.norm(exdiff,axis=-1);exlogit=ll[0]-ll[1]
  pair_examples=[]
  for t in plan['pair_times']:
    for name,mask in regions.items():
      pair_examples.append(dict(organism_A=0,organism_B=1,region=name,time=t,n_cells=int(mask.sum()),
        mean_distance=float(exnorm[t,mask].mean()),RMS_distance=float(np.sqrt(np.mean(exnorm[t,mask]**2))),
        logit_difference_RMS=float(np.sqrt(np.mean(exlogit[t,mask]**2))),visible_pixel_difference=int(np.count_nonzero((ll[0,t,mask]>0)!=(ll[1,t,mask]>0)))))
  endhash=[__import__('hashlib').sha256(raw['h'][n,-1].tobytes()).hexdigest() for n in range(32)]
  np.savez_compressed(ROOT/'aggregates.npz',position_mean=m,position_V=V,position_RMS=RMS,pair_mean_euclidean=pair_mean,pair_RMS=pair_rms,
    residual_initial=e[:,0],residual_final=e[:,-1],target_mask=target,local_indices=localidx,local_uv=uv,global_axes=Eglobal,
    example_pair_difference_norm=exnorm,example_pair_logit_difference=exlogit,
    original_logit48=ll[:,-1],original_black48=ll[:,-1]>0,example_pair_black=ll[:2]>0)
  # Fixed per-position values, preserving same-position definition.
  positions=[]
  for t in plan['map_times']:
    for j in range(576):
      rr,cc=divmod(j,24);uu=(cc+12)%24-12;vv=-((rr+12)%24-12)
      positions.append(dict(time=t,u=uu,v=vv,F=bool(target[j]),in_local=bool(localmask[j]),V=float(V[t,j]),RMS=float(RMS[t,j]),
        pair_mean_euclidean=float(pair_mean[t,j]),pair_RMS=float(pair_rms[t,j])))
  for name,rows in (('region_time.tsv',rt),('individual_residuals.tsv',individual),('position_time.tsv',positions),('residual_eigenvalues.tsv',pca_rows),('global_basis_residual_variance.tsv',global_rows),
    ('memory_tests.tsv',memory),('memory_organisms.tsv',memory_ind),('memory_pairs.tsv',pair_memory),('pair_jackknife.tsv',jackknife_rows),('example_pair.tsv',pair_examples)):
    tsv(name,rows)
  endrows=[v for v in rt if v['time']==48];tsv('summary.tsv',endrows)
  primary=next(v for v in memory if v['primary']);primary['bootstrap_CI025']=float(np.quantile(boots,.025));primary['bootstrap_CI975']=float(np.quantile(boots,.975))
  write('results.json',dict(complete=True,source_hashes=plan['source_hashes'],plan_sha256=sha(ROOT/'plan.json'),exact_final_masks=int(exact48.sum()),
    unique_final_h_fields=len(set(endhash)),fixed_spatial_F_RMS_denominator=spatial_norm,final_region_stats=endrows,residual_PCA=pca_info,primary_memory=primary,memory_tests=memory,
    mean_centering_max_abs=float(abs(e.mean(0)).max()),no_rollouts=True,no_interventions=True,no_neural_fits=True,elapsed_seconds=time.perf_counter()-start))
  print(json.dumps(dict(final=endrows,primary=primary,pca=pca_info),indent=2))

if __name__=='__main__':
  main()
