# -*- coding: utf-8 -*-
"""Paired finite causal response and autonomous background, from stored data."""
import csv
import json
import math
import hashlib
import numpy as np
import torch
from prepare import ROOT,SOURCE,write

def table(name,rows,fields=None):
  with (ROOT/name).open('w',encoding='utf-8',newline='') as stream:
    out=csv.DictWriter(stream,fieldnames=fields or list(rows[0]),delimiter='\t');out.writeheader();out.writerows(rows)

def valid_stats(values):
  x=np.asarray(values);x=x[np.isfinite(x)]
  return dict(mean=float(x.mean()),median=float(np.median(x)),q05=float(np.quantile(x,.05)),q95=float(np.quantile(x,.95))) if len(x) else dict(mean='',median='',q05='',q95='')

def main():
  plan=json.loads((ROOT/'plan.json').read_text());run=json.loads((ROOT/'run.json').read_text());assert run['complete']
  def cached(name):
    z=np.load(ROOT/name);return {k:z[k] for k in z.files}
  s=cached('summaries.npz');v=cached('visibility.npz');arr=cached('arrivals.npz');init=cached('initial_states.npz')
  target=init['target'];t=s['t'];black=v['black_counts'];target_errors=v['seeded_target_errors'];packed=v['packed_masks']
  weights=torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True);w=weights['readout.weight'].numpy().reshape(16).astype('float64')
  b=float(weights['readout.bias'][0]);Dmaps=np.empty((64,129,24,24),dtype='float32');Lmaps=np.empty_like(Dmaps);white_counts=[]
  for i in range(64):
    dense=np.load(ROOT/'dense'/f'organism_{i:02d}.npz');h=dense['h'];logits=dense['logits']
    delta=h[1].astype('float64')-h[0].astype('float64');D=np.linalg.norm(delta,axis=-1);dl=delta@w
    Dmaps[i]=D;Lmaps[i]=dl
    bothwhite=(logits[0]<=0)&(logits[1]<=0)
    white_counts.append(((D>=1e-3)&bothwhite).sum((1,2)))
  snapshot_times=plan['snapshot_times'];late_maps=[];late_logits=[];late_white=[]
  for time in snapshot_times:
    snap=np.load(ROOT/'checkpoints'/f'state_{time:05d}.npz');h=snap['h'];ll=snap['logits'];delta=h[1].astype('float64')-h[0].astype('float64')
    D=np.linalg.norm(delta,axis=-1);dl=delta@w
    late_maps.append(D);late_logits.append(dl);late_white.append(((D>=1e-3)&(ll[0]<=0)&(ll[1]<=0)).sum((1,2)))
  np.savez_compressed(ROOT/'influence_maps.npz',dense_D=Dmaps,dense_delta_logit=Lmaps,t=np.arange(129),late_t=np.array(snapshot_times),late_D=np.array(late_maps),late_delta_logit=np.array(late_logits),
    white_both_hidden_counts=np.array(white_counts).T,late_white_both_hidden_counts=np.array(late_white))
  episodes=[];organisms=[]
  for i in range(64):
    nblack=black[:,0,i];sblack=black[:,1,i];exact=np.flatnonzero(target_errors[:,i]==0)
    confirmations=np.flatnonzero(np.convolve((target_errors[:,i]==0).astype(int),np.ones(16,dtype=int),'valid')==16)
    first_seed=np.flatnonzero(sblack>0);first_bg=np.flatnonzero(nblack>0)
    first_mismatch=arr['binary'][i];visible=first_mismatch[first_mismatch>=0]
    if nblack.any():
      bits=np.unpackbits(packed[:,0,i],axis=-1).astype('int8');changes=np.diff(np.pad(bits,((1,1),(0,0))),axis=0)
      starts,sc=np.where(changes==1);stops,ec=np.where(changes==-1)
      for cell in np.unique(sc):
        begins=starts[sc==cell];ends=stops[ec==cell]-1
        for start,end in zip(begins,ends):
          row,col=divmod(int(cell),24)
          episodes.append(dict(organism=i,row=row,col=col,u=(col+12)%24-12,v=(-row+12)%24-12,start=int(start),last_black=int(end),duration=int(end-start+1),right_limited=bool(end==10000)))
    organisms.append(dict(organism=i,data_seed=330000+i,NO_SEED_first_black=int(first_bg[0]) if len(first_bg) else -1,
      NO_SEED_max_black=int(nblack.max()),NO_SEED_black_times=int((nblack>0).sum()),SEED_first_black=int(first_seed[0]) if len(first_seed) else -1,
      SEED_first_binary_mismatch=int(visible.min()) if len(visible) else -1,SEED_first_exact_F=int(exact[0]) if len(exact) else -1,
      SEED_confirmation=int(confirmations[0]+15) if len(confirmations) else -1,SEED_final_F_error=int(target_errors[-1,i]),
      NO_SEED_final_variance=float(s['variance'][-1,0,i]),NO_SEED_final_step_component_RMS=float(s['step_component_RMS'][-1,0,i]),
      final_hidden_cells_eta1e6=int(s['hidden_cell_counts'][-1,i,0]),final_hidden_cells_eta1e3=int(s['hidden_cell_counts'][-1,i,1]),
      final_hidden_cells_eta01=int(s['hidden_cell_counts'][-1,i,2]),final_white_both_hidden_eta1e3=int(late_white[-1][i]),
      final_orthogonal_energy_fraction=float(s['orthogonal_energy_fraction'][-1,i])))
  table('organism_results.tsv',organisms);table('NO_SEED_black_episodes.tsv',episodes,['organism','row','col','u','v','start','last_black','duration','right_limited'])
  background_rows=[];pair_rows=[];radial_rows=[]
  for j,time in enumerate(t):
    for branch,name in enumerate(plan['branches']):
      for i in range(64):
        row=dict(t=int(time),branch=name,organism=i,spatial_variance=float(s['variance'][j,branch,i]),step_mean_cell_L2=float(s['step_mean_L2'][j,branch,i]),
          step_max_cell_L2=float(s['step_max_L2'][j,branch,i]),step_component_RMS=float(s['step_component_RMS'][j,branch,i]),
          drift_from_h0_component_RMS=float(s['drift0_component_RMS'][j,branch,i]),mean_vector_drift_from_h0_L2=float(s['mean_vector_drift0'][j,branch,i]),
          black_count=int(black[time,branch,i]),white_margin_min=float(s['white_margin_quantiles'][j,branch,i,0]),white_margin_median=float(s['white_margin_quantiles'][j,branch,i,2]),
          cov_east=float(s['neighbor_covariance'][j,branch,i,0]),cov_north=float(s['neighbor_covariance'][j,branch,i,1]),
          corr_east=float(s['neighbor_correlation'][j,branch,i,0]) if np.isfinite(s['neighbor_correlation'][j,branch,i,0]) else '',
          corr_north=float(s['neighbor_correlation'][j,branch,i,1]) if np.isfinite(s['neighbor_correlation'][j,branch,i,1]) else '')
        background_rows.append(row)
    for i in range(64):
      pair_rows.append(dict(t=int(time),organism=i,whole_L2=float(s['paired_whole_L2'][j,i]),component_RMS=float(s['paired_component_RMS'][j,i]),
        orthogonal_energy_fraction=float(s['orthogonal_energy_fraction'][j,i]),hidden_cells_eta1e6=int(s['hidden_cell_counts'][j,i,0]),hidden_cells_eta1e3=int(s['hidden_cell_counts'][j,i,1]),hidden_cells_eta01=int(s['hidden_cell_counts'][j,i,2]),
        logit_cells_eta1e6=int(s['logit_cell_counts'][j,i,0]),logit_cells_eta1e3=int(s['logit_cell_counts'][j,i,1]),logit_cells_eta01=int(s['logit_cell_counts'][j,i,2]),
        binary_mismatch_count=int(s['binary_mismatch_count'][j,i]),template_logit_contrast=float(s['template_logit_contrast'][j,i]),hidden_template_correlation=float(s['hidden_template_correlation'][j,i])))
    for d in range(25):
      row=dict(t=int(time),distance=d,shell_cells=int((arr['distance']==d).sum()),n=64)
      for q,name in enumerate(['shell_mean','shell_median','shell_q90']):
        values=s['radial_D'][j,:,d,q];row[name+'_cohort_mean']=float(values.mean());row[name+'_cohort_SD']=float(values.std(ddof=1));row[name+'_cohort_q05']=float(np.quantile(values,.05));row[name+'_cohort_q95']=float(np.quantile(values,.95))
      radial_rows.append(row)
  table('background_individual_time.tsv',background_rows);table('paired_individual_time.tsv',pair_rows);table('radial_summary.tsv',radial_rows)
  cohort=[]
  for j,time in enumerate(t):
    for branch,name in enumerate(plan['branches']):
      row=dict(t=int(time),branch=name,n=64)
      for key in ['variance','step_mean_L2','step_max_L2','step_component_RMS','drift0_component_RMS','mean_vector_drift0']:
        values=s[key][j,branch];row[key+'_mean']=float(values.mean());row[key+'_SD']=float(values.std(ddof=1));row[key+'_min']=float(values.min());row[key+'_max']=float(values.max())
      row['spatial_mean_vector_L2_mean']=float(np.linalg.norm(s['mu'][j,branch],axis=-1).mean());row['white_margin_minimum_across_pairs']=float(s['white_margin_quantiles'][j,branch,:,0].min())
      cohort.append(row)
  table('background_cohort_time.tsv',cohort)
  write('units.json',dict(cell_hidden_effect='16D Euclidean L2 of paired hidden vector',whole_hidden_effect='L2 over576x16 components; RMS=wholeL2/96',
    spatial_variance='mean squared deviation from per-channel spatialmean, over576x16',one_update='at t>=1 means h(t)-h(t-1); t0 is undefined placeholder0',
    logit='w dot h+b; delta_logit=w dot delta_h in float64',arrival='integer update index, -1 not reached by10000',orthogonal_fraction='orthogonal squaredL2 /total squaredL2',
    correlations='dimensionless, undefined ifspatialvariance<1e-12; not a correlationlength'))
  fronts=np.full((2,3,64,25),-1,dtype='int32');arrival_rows=[]
  for family,key in enumerate(['hidden','logit']):
    for q in range(3):
      for d in range(25):
        mask=arr['distance']==d
        # Extract after selecting threshold to retain organism-first axis.
        values=arr[key][q][:,mask].astype('float64');values[values<0]=np.inf;k=(values.shape[1]+1)//2-1
        front=np.partition(values,k,axis=1)[:,k];finite=np.isfinite(front);front_int=np.where(finite,front,-1).astype('int32');fronts[family,q,:,d]=front_int
        stats=valid_stats(front[finite]);arrival_rows.append(dict(family=key,threshold=plan[key+'_thresholds'][q] if key=='hidden' else plan['logit_thresholds'][q],distance=d,shell_cells=int(mask.sum()),n=64,reached_count=int(finite.sum()),reached_fraction=float(finite.mean()),
          median_time_if_reached=stats['median'],q05_if_reached=stats['q05'],q95_if_reached=stats['q95'],earliest_possible=d,censor_horizon=10000))
  np.savez_compressed(ROOT/'arrival_summary.npz',front=fronts,hidden_cell_reached_fraction=(arr['hidden']>=0).mean(1),logit_cell_reached_fraction=(arr['logit']>=0).mean(1),
    exact_hidden=arr['exact_hidden'],binary=arr['binary'],distance=arr['distance'])
  table('arrival_front_summary.tsv',arrival_rows)
  vectors=s['first_neighbor_vectors'];response=np.linalg.norm(vectors,axis=-1);contrasts=[response[:,0]-response[:,1],response[:,2]-response[:,3],response[:,:2].mean(1)-response[:,2:].mean(1)]
  tests=[]
  for name,diff in zip(['plus_u_minus_minus_u','plus_v_minus_minus_v','horizontal_mean_minus_vertical_mean'],contrasts):
    positive=int((diff>1e-12).sum());negative=int((diff<-1e-12).sum());n=positive+negative
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(positive,negative)+1))/(2**n)) if n else 1.
    tests.append(dict(contrast=name,t=1,distance=1,n_pairs=64,n_non_tied=n,positive=positive,negative=negative,mean_difference=float(diff.mean()),median_difference=float(np.median(diff)),SD=float(diff.std(ddof=1)),sign_test_p=p))
  order=np.argsort([x['sign_test_p'] for x in tests]);running=0.
  for rank,index in enumerate(order):
    running=max(running,min(1.,(3-rank)*tests[index]['sign_test_p']));tests[index]['Holm_p']=running
  first_index=int(np.flatnonzero(t==1)[0]);table('anisotropy_tests.tsv',tests)
  table('first_neighbor_responses.tsv',[dict(organism=i,**{ray:float(response[i,j]) for j,ray in enumerate(['plus_u','minus_u','plus_v','minus_v'])},
    **{'delta_logit_'+ray:float(s['ray_delta_logit'][first_index,i,j,0]) for j,ray in enumerate(['plus_u','minus_u','plus_v','minus_v'])}) for i in range(64)])
  late=np.load(ROOT/'late_precision.npz');h=late['h'].astype('float64');residual_rows=[]
  for branch,name in enumerate(plan['branches']):
    for i in range(64):
      d32=late['next32'][branch,i].astype('float64')-h[branch,i];d64=late['next64'][branch,i]-h[branch,i]
      residual_rows.append(dict(branch=name,organism=i,D32_mean_cell_L2=float(np.linalg.norm(d32,axis=-1).mean()),D32_max_cell_L2=float(np.linalg.norm(d32,axis=-1).max()),D32_component_RMS=float(np.sqrt((d32**2).mean())),
        D64_mean_cell_L2=float(np.linalg.norm(d64,axis=-1).mean()),D64_max_cell_L2=float(np.linalg.norm(d64,axis=-1).max()),D64_component_RMS=float(np.sqrt((d64**2).mean()))))
  table('late_precision_residuals.tsv',residual_rows)
  pairwise=np.zeros((64,64));endpoint=h[0]
  for i in range(64):
    pairwise[i]=np.sqrt(((endpoint-endpoint[i])**2).mean((1,2,3)))
  np.savez_compressed(ROOT/'NO_SEED_endpoint_variation.npz',pairwise_component_RMS=pairwise,spatial_mean=endpoint.mean((1,2)))
  pairs=pairwise[np.triu_indices(64,1)];unique=len({hashlib.sha256(late['h'][0,i].tobytes()).hexdigest() for i in range(64)})
  first_seed=[x['SEED_first_black'] for x in organisms];Ftimes=[x['SEED_first_exact_F'] for x in organisms if x['SEED_first_exact_F']>=0]
  summary=dict(pairs=64,NO_SEED_max_black=int(black[:,0].max()),NO_SEED_black_episodes=len(episodes),NO_SEED_black_realizations=int((black[:,0]>0).any(0).sum()),
    SEED_final_exact_F=int((target_errors[-1]==0).sum()),SEED_never_exact_count=64-len(Ftimes),SEED_confirmed_count=sum(r['SEED_confirmation']>=0 for r in organisms),
    first_seeded_black_range=[min(first_seed),max(first_seed)],first_exact_F_range=[min(Ftimes),max(Ftimes)] if Ftimes else None,
    outside_cone_max_abs=max(x['max_hidden_abs'] for x in json.loads((ROOT/'causal_cone.json').read_text())),
    NO_SEED_final_spatial_variance_range=[float(s['variance'][-1,0].min()),float(s['variance'][-1,0].max())],
    NO_SEED_final_step_RMS_range=[float(s['step_component_RMS'][-1,0].min()),float(s['step_component_RMS'][-1,0].max())],
    NO_SEED_endpoint_unique_bytes=unique,NO_SEED_endpoint_pair_RMS_range=[float(pairs.min()),float(pairs.max())],
    final_hidden_counts_by_threshold_mean=s['hidden_cell_counts'][-1].mean(0).tolist(),final_hidden_counts_by_threshold_min=s['hidden_cell_counts'][-1].min(0).tolist(),
    final_orthogonal_energy_fraction_range=[float(s['orthogonal_energy_fraction'][-1].min()),float(s['orthogonal_energy_fraction'][-1].max())],
    final_white_both_hidden_count_range=[int(np.min(late_white[-1])),int(np.max(late_white[-1]))],
    first_neighbor_D_mean=response.mean(0).tolist(),anisotropy_tests=tests,homogeneous_probe=json.loads((ROOT/'homogeneous_probe.json').read_text()),
    no_missing_pairs=True,finite_intervention_not_information_theory=True)
  write('summary.json',summary)
  from figures import figures
  figures(s,v,arr,fronts,summary)
  print(json.dumps(summary,indent=2))

if __name__=='__main__':
  main()
