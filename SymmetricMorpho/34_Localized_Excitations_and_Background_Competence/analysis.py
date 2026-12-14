# -*- coding: utf-8 -*-
"""Task34 descriptive analysis; cells are nested within paired organisms."""
import csv
import argparse
import json
import warnings
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm
from common import ROOT,PREV,geometry,write


def table(name,rows):
  if not rows:
    return
  with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');out.writeheader();out.writerows(rows)


def wilson(k,n):
  z=norm.ppf(.975);p=k/n;den=1+z*z/n
  mid=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
  return [float(mid-half),float(mid+half)]


def fit_decay(x,y,kind):
  x=np.asarray(x);y=np.asarray(y);ly=np.log(y)
  if kind=='exponential':
    slope,intercept=np.polyfit(x,ly,1)
    if slope>=0:
      return None
    pred=intercept+slope*x;pars=dict(A=float(np.exp(intercept)),xi=float(-1/slope))
  elif kind=='power':
    slope,intercept=np.polyfit(np.log1p(x),ly,1)
    if slope>=0:
      return None
    pred=intercept+slope*np.log1p(x);pars=dict(A=float(np.exp(intercept)),p=float(-slope))
  else:
    slope,intercept=np.polyfit(x,ly,1)
    xi=np.clip(-1/min(slope,-1e-5),.05,1000)
    def prediction(q):
      return np.logaddexp(q[0]-x/np.exp(q[1]),q[2])
    result=least_squares(lambda q:prediction(q)-ly,[intercept,np.log(xi),np.log(y.min()*.1)],
      bounds=([-60,-7,-80],[60,10,20]),max_nfev=1500)
    if not result.success:
      return None
    pred=prediction(result.x);pars=dict(A=float(np.exp(result.x[0])),xi=float(np.exp(result.x[1])),offset=float(np.exp(result.x[2])))
  residual=ly-pred;sse=float(residual@residual);sst=float(((ly-ly.mean())**2).sum())
  return dict(**pars,log_RMSE=float(np.sqrt(sse/len(x))),log_R2=1-sse/sst if sst>0 else None,
    log_residuals=residual.tolist(),predicted_D=np.exp(pred).tolist())


def profiles(D,dist):
  xs=np.unique(dist);means=[];medians=[];q10=[];q90=[];counts=[]
  for d in xs:
    v=D[:,dist==d];counts.append(v.shape[1]);means.append(v.mean(1));medians.append(np.median(v,axis=1))
    q10.append(np.quantile(v,.1,axis=1));q90.append(np.quantile(v,.9,axis=1))
  return dict(distance=xs,count=np.array(counts),mean=np.array(means).T,median=np.array(medians).T,
    q10=np.array(q10).T,q90=np.array(q90).T)


def main(spatial_only=False):
  ref=dict(np.load(ROOT/'reference.npz'));recon=dict(np.load(ROOT/'reconstruction64.npz'))
  target=ref['target'];geom=geometry(target);np.savez_compressed(ROOT/'geometry.npz',**geom,target=target)
  hs=ref['hstar'];bg=ref['seedless_endpoint'].astype(float);seed=ref['seeded_endpoint'].astype(float)
  bg64=recon['h_10000'][0];seed64=recon['h_10000'][1]
  import torch
  from common import model_for,uniform_map
  model=model_for(torch.float64);w=model.readout.weight.detach().numpy()[0];bias=float(model.readout.bias[0]);unit=w/np.linalg.norm(w)
  floor_basis32=max(float(np.linalg.norm(bg-hs,axis=-1).max()),float(np.linalg.norm(ref['bg_next64']-bg,axis=-1).max()))
  hs64=bg64.mean((0,1,2));floor_basis64=max(float(np.linalg.norm(bg64-hs64,axis=-1).max()),
    float(np.linalg.norm(recon['next10000'][0]-bg64,axis=-1).max()),np.finfo(float).eps*np.linalg.norm(hs64))
  rng=np.random.default_rng(340100);boot=rng.integers(0,64,(2000,64))
  maps={};profile_rows=[];cell_rows=[];energy_rows=[];white_rows=[];fit_rows=[];fit_full=[];fit_uncertainty=[]
  for label,a,b,floor_basis in [('paired_f32',seed,bg,floor_basis32),('common_f32',seed,hs,floor_basis32),
    ('paired_f64',seed64,bg64,floor_basis64),('common_f64',seed64,hs,floor_basis64)]:
    delta=a-b;D=np.linalg.norm(delta,axis=-1);parallel=delta@unit;orth=np.linalg.norm(delta-parallel[...,None]*unit,axis=-1)
    dl=delta@w
    assert np.allclose(D**2,parallel**2+orth**2,atol=2e-12,rtol=2e-13)
    maps[label+'_D']=D;maps[label+'_dl']=dl;maps[label+'_orth']=orth
    for i in range(len(D)):
      for r,c in np.ndindex(24,24):
        cell_rows.append(dict(reference=label,organism=i,row=r,col=c,u=(c+12)%24-12,v=-((r+12)%24-12),
          target_black=int(target[r,c]),distance_F_Manhattan=int(geom['F_manhattan'][r,c]),
          distance_F_Euclidean=float(geom['F_euclidean'][r,c]),distance_seed_Manhattan=int(geom['seed_manhattan'][r,c]),
          D_L2=D[i,r,c],delta_logit=dl[i,r,c],orthogonal_L2=orth[i,r,c]))
    local_boot=boot if len(D)==64 else np.random.default_rng(340100).integers(0,len(D),(2000,len(D)))
    for metric,dist in geom.items():
      p=profiles(D,dist)
      for j,d in enumerate(p['distance']):
        for i in range(len(D)):
          profile_rows.append(dict(reference=label,metric=metric,organism=i,distance=d,cells_in_shell=int(p['count'][j]),
            mean_D=p['mean'][i,j],median_D=p['median'][i,j],q10_D=p['q10'][i,j],q90_D=p['q90'][i,j]))
      if metric=='seed_manhattan':
        continue
      for statistic in ['median','mean']:
        y=np.mean(p[statistic],axis=0)
        for factor in [1,10,100]:
          for minimum in [1,2,3]:
            use=(p['distance']>=minimum)&(y>factor*floor_basis)
            x=p['distance'][use];yy=y[use]
            for kind in ['exponential','power','exponential_offset']:
              fit=fit_decay(x,yy,kind) if len(x)>=5 else None
              meta=dict(reference=label,metric=metric,statistic=statistic,floor_factor=factor,floor_L2=factor*floor_basis,
                minimum_distance=minimum,model=kind,usable_shells=int(len(x)),
                excluded_distances=','.join(map(str,p['distance'][~use])),fit_min=float(x.min()) if len(x) else None,
                fit_max=float(x.max()) if len(x) else None)
              fit_rows.append(dict(**meta,A=fit.get('A') if fit else None,xi=fit.get('xi') if fit else None,
                p=fit.get('p') if fit else None,offset=fit.get('offset') if fit else None,
                log_RMSE=fit.get('log_RMSE') if fit else None,log_R2=fit.get('log_R2') if fit else None))
              if factor==10 and minimum==1 and statistic=='median':
                fit_full.append(dict(**meta,fit=fit,x=x.tolist(),D=yy.tolist()))
                if kind=='exponential' and fit:
                  individuals=[fit_decay(x,row[use],kind) for row in p[statistic]]
                  xis=np.array([f['xi'] for f in individuals if f]);boot_y=p[statistic][local_boot].mean(1)
                  boot_xi=np.array([fit_decay(x,row[use],kind)['xi'] for row in boot_y])
                  fit_uncertainty.append(dict(reference=label,metric=metric,xi_run_mean=float(xis.mean()),
                    xi_run_SD=float(xis.std(ddof=1)),xi_run_min=float(xis.min()),xi_run_max=float(xis.max()),
                    xi_bootstrap95=np.quantile(boot_xi,[.025,.975]).tolist(),n=len(xis)))
    dist=geom['F_manhattan'];total=(D**2).sum((1,2))
    for d in np.unique(dist):
      frac=(D[:,dist<=d]**2).sum(1)/total
      ci=np.quantile(frac[local_boot].mean(1),[.025,.975])
      energy_rows.append(dict(reference=label,distance=int(d),cells_within=int((dist<=d).sum()),
        mean_fraction=float(frac.mean()),SD=float(frac.std(ddof=1)),CI95_low=ci[0],CI95_high=ci[1]))
    regions={'all_white':~target,'adjacent_white':dist==1,'remote_white_dge4':dist>=4,'remote_white_dge8':dist>=8}
    for region,mask in regions.items():
      for threshold in [.1,.01,.001,1e-6]:
        values=(D[:,mask]>=threshold).mean(1);ci=np.quantile(values[local_boot].mean(1),[.025,.975])
        white_rows.append(dict(reference=label,region=region,cells=int(mask.sum()),threshold_L2=threshold,
          mean_fraction=float(values.mean()),SD=float(values.std(ddof=1)),CI95_low=ci[0],CI95_high=ci[1]))
  np.savez_compressed(ROOT/'localization_maps.npz',**maps)
  table('per_cell_localization.tsv',cell_rows);table('spatial_profiles.tsv',profile_rows)
  table('energy_localization.tsv',energy_rows);table('white_thresholds.tsv',white_rows);table('decay_fits.tsv',fit_rows)
  write('decay_primary.json',fit_full);write('decay_uncertainty.json',fit_uncertainty)
  root=json.loads((ROOT/'root.json').read_text())
  remote_rows=[]
  for precision,seed_field,bg_field in [('float32',seed,bg),('float64',seed64,bg64)]:
    for label,reference in [('paired',bg_field),('hstar',hs),('root',ref['root'])]:
      D=np.linalg.norm(seed_field-reference,axis=-1)
      for region,mask in [('adjacent_d1',geom['F_manhattan']==1),('remote_dge4',geom['F_manhattan']>=4),('remote_dge8',geom['F_manhattan']>=8)]:
        for i in range(len(D)):
          values=D[i,mask]
          remote_rows.append(dict(precision=precision,reference=label,region=region,organism=i,cells=int(mask.sum()),
            min_L2=float(values.min()),median_L2=float(np.median(values)),mean_L2=float(values.mean()),
            q90_L2=float(np.quantile(values,.9)),max_L2=float(values.max())))
  table('remote_distances.tsv',remote_rows)
  late_rows=[]
  for t in [512,1024,4096,8192,9999,10000]:
    ck=np.load(PREV/'checkpoints'/f'state_{t:05d}.npz')['h'].astype(float)
    for branch in range(2):
      drift=np.sqrt(np.mean((ck[branch]-ref['seedless_endpoint' if branch==0 else 'seeded_endpoint'])**2,axis=(1,2,3)))
      for i,value in enumerate(drift):
        late_rows.append(dict(precision='float32',branch=branch,organism=i,time=t,component_RMS_to_t10000=value))
  table('late_checkpoint_drift.tsv',late_rows)
  model32=model_for(torch.float32)
  with torch.inference_mode():
    full32=torch.from_numpy(np.stack((ref['seedless_endpoint'],ref['seeded_endpoint']))).reshape(128,24,24,16)
    next32,_=model32.step(full32,full32.new_zeros(128,24,24))
    local_residual32=np.sqrt(np.mean((next32.numpy().astype(float)-full32.numpy().astype(float))**2,axis=(1,2,3))).reshape(2,64)
  archived_late=dict(np.load(PREV/'late_precision.npz'))
  assert np.array_equal(archived_late['h'],np.stack((ref['seedless_endpoint'],ref['seeded_endpoint'])))
  residual32=np.sqrt(np.mean((archived_late['next32'].astype(float)-archived_late['h'].astype(float))**2,axis=(2,3,4)))
  bg_spatial=np.mean((bg-bg.mean((1,2))[:,None,None,:])**2,axis=(1,2,3))
  a_summary=dict(hstar_components=hs.tolist(),hstar_L2=float(np.linalg.norm(hs)),hstar_logit=float(hs@w+bias),
    spatial_component_variance_range=[float(bg_spatial.min()),float(bg_spatial.max())],
    between_run_mean_component_RMS=float(np.sqrt(np.mean((bg.mean((1,2))-hs)**2))),
    hstar_uniform_float64_residual_L2=float(np.linalg.norm(ref['hstar_uniform_step_residual'])),
    float32_seedless_step_RMS_range=residual32[0].tolist(),float32_seeded_step_RMS_range=residual32[1].tolist(),
    residual32_source='Task33 late_precision.npz originalTorch2.5.1 CPU, byte-bound by unchanged Task33 manifest',
    local_torch28_seeded_one_step_RMS_range=[float(local_residual32[1].min()),float(local_residual32[1].max())],
    float64_one_step_RMS_range=np.sqrt(np.mean((ref['bg_next64']-bg)**2,axis=(1,2,3))).tolist(),
    floor_basis32_L2=floor_basis32,floor_basis64_L2=floor_basis64,primary_floor32_L2=10*floor_basis32,
    primary_floor64_L2=10*floor_basis64,root=root,
    reconstruction64_seedless_step_RMS=float(np.sqrt(np.mean((recon['next10000'][0]-bg64)**2))),
    reconstruction64_seeded_step_RMS=float(np.sqrt(np.mean((recon['next10000'][1]-seed64)**2))),
    reconstruction64_seeded_change9999_10000_RMS=float(np.sqrt(np.mean((recon['h_9999'][1]-seed64)**2))),
    seed32_64_component_RMS=np.sqrt(np.mean((seed[:8]-seed64)**2,axis=(1,2,3))).tolist(),
    seedless32_64_component_RMS=np.sqrt(np.mean((bg[:8]-bg64)**2,axis=(1,2,3))).tolist(),
    paired_maps32_64_max_D_difference=float(abs(maps['paired_f32_D'][:8]-maps['paired_f64_D']).max()))
  write('spatial_summary.json',dict(reference=a_summary,primary_decay=fit_full,decay_uncertainty=fit_uncertainty))
  rays=[]
  for label in ['paired_f32','paired_f64']:
    for direction in ['+u','-u','+v','-v']:
      for distance in range(12):
        r,c={'+u':(0,distance),'-u':(0,-distance),'+v':(-distance,0),'-v':(distance,0)}[direction]
        values=maps[label+'_D'][:,r%24,c%24]
        rays.append(dict(reference=label,direction=direction,seed_distance=distance,
          distance_F_Manhattan=int(geom['F_manhattan'][r%24,c%24]),target_black=int(target[r%24,c%24]),
          mean_D=float(values.mean()),SD=float(values.std(ddof=1)),min_D=float(values.min()),max_D=float(values.max())))
  table('directional_profiles.tsv',rays)
  if spatial_only:
    print(json.dumps(a_summary,indent=2))
    return
  # Per-run delayed-seed outcomes and finite-time field comparisons.
  rows=[];cohort_summary=[];field_rows=[];spread_rows=[];time_rows=[];ordinary1024=np.load(PREV/'checkpoints/state_01024.npz')['h'][1]
  records=json.loads((ROOT/'cohort_records.json').read_text())
  for rec in records:
    data=dict(np.load(ROOT/'cohorts'/f"{rec['name']}.npz"));n=rec['n'];first=data['first_correct'];confirm=data['confirmation']
    formed1024=(first>=0)&(first<=1024);formed=(first>=0)
    uniform=rec['cohort']=='deterministic uniform controls'
    for k,tau in enumerate(data['early_times']):
      delta=data['early_h'][k,1].astype(float)-data['early_h'][k,0].astype(float)
      dd=np.linalg.norm(delta,axis=-1)
      for j,organism in enumerate(rec['ids'][:len(dd)]):
        appreciable=dd[j]>=.001
        spread_rows.append(dict(cohort=rec['name'],organism=organism,tau=int(tau),total_energy=float((dd[j]**2).sum()),
          maximum_cell_L2=float(dd[j].max()),cells_Dge001=int(appreciable.sum()),
          max_seed_distance_Dge001=int(geom['seed_manhattan'][appreciable].max()) if appreciable.any() else None))
    sampled_times=list(range(129))+[256,512,1024,2048,4096,8192,10000]
    for tau in sampled_times:
      valid=data['horizon']>=tau
      if tau>=len(data['errors']) or not valid.any():
        continue
      time_rows.append(dict(cohort=rec['name'],tau=tau,observed_n=int(valid.sum()),
        mean_energy=float(data['energy'][tau,valid].mean()),SD_energy=float(data['energy'][tau,valid].std(ddof=1)) if valid.sum()>1 else None,
        mean_Hamming=float(data['errors'][tau,valid].mean()),mean_FP=float(data['false_positive'][tau,valid].mean()),
        mean_FN=float(data['false_negative'][tau,valid].mean()),minimum_correct_margin=float(data['min_correct_margin'][tau,valid].min())))
    for j,organism in enumerate(rec['ids']):
      horizon=int(data['horizon'][j]);valid=slice(0,horizon+1)
      rows.append(dict(cohort=rec['name'],age=rec['age'],protocol=rec['protocol'],dtype=rec['dtype'],organism=organism,
        first_correct=int(first[j]) if formed[j] else None,confirmation_complete=int(confirm[j]) if confirm[j]>=0 else None,
        uninterrupted_after_confirmation=bool(data['uninterrupted'][j]) if confirm[j]>=0 else None,
        horizon=horizon,final_correct=bool(data['errors'][horizon,j]==0),final_hamming=int(data['errors'][horizon,j]),
        final_false_positive=int(data['false_positive'][horizon,j]),final_false_negative=int(data['false_negative'][horizon,j]),
        final_min_correct_margin=float(data['min_correct_margin'][horizon,j]),
        first_black=int(data['first_black'][j]) if data['first_black'][j]>=0 else None,
        first_black_row=int(data['first_black_rc'][j,0]),first_black_col=int(data['first_black_rc'][j,1]),
        seedless_max_black=int(data['control_black'][valid,j].max()),final_step_RMS=float(data['residual_component_RMS'][1,j])))
      if rec['age']>=0 and not uniform:
        for time_key,tau in [('h_1024',1024),('h_final',horizon)]:
          if time_key=='h_final' and horizon==1024:
            continue
          baseline=ordinary1024[organism] if tau==1024 else seed[organism]
          if rec['dtype']=='torch.float64':
            baseline=recon[f'h_{tau}'][1,organism]
          delta=data[time_key][1,j].astype(float)-baseline
          field_rows.append(dict(cohort=rec['name'],organism=organism,tau=tau,
            exact_F=bool(data['errors'][tau,j]==0),component_RMS=float(np.sqrt(np.mean(delta**2))),
            max_cell_L2=float(np.linalg.norm(delta,axis=-1).max()),
            mean_cell_L2=float(np.linalg.norm(delta,axis=-1).mean()),
            readout_difference_max=float(abs(delta@w).max()),
            final_min_correct_margin=float(data['min_correct_margin'][tau,j])))
    cohort_summary.append(dict(name=rec['name'],n=n,independent_noisy_backgrounds=not uniform,
      successes_by1024=int(formed1024.sum()),successes_by_actual_horizon=int(formed.sum()),
      Wilson95=wilson(int(formed1024.sum()),n) if not uniform else None,
      first_correct_observed_range=[int(first[formed].min()),int(first[formed].max())] if formed.any() else None,
      final_correct=int(sum(bool(data['errors'][int(data['horizon'][j]),j]==0) for j in range(n))),
      horizons=sorted(set(map(int,data['horizon']))),
      confirmation_count=int((confirm>=0).sum()),
      uninterrupted_confirmed=int(((confirm>=0)&data['uninterrupted']).sum()),
      maximum_control_black=int(data['control_black'].max()),post_pulse_range=rec['post_pulse_range'],post_pulse_abs_gt4=rec['post_pulse_abs_gt4']))
  table('per_run_outcomes.tsv',rows);table('mature_field_comparisons.tsv',field_rows)
  table('early_spread.tsv',spread_rows);table('cohort_timeseries.tsv',time_rows)
  write('summary.json',dict(completed=True,reference=a_summary,cohorts=cohort_summary,
    primary_decay=fit_full,decay_uncertainty=fit_uncertainty,
    remote_definition='white cells at minimum toroidal Manhattan distance >=4 or >=8 from fixed20 target cells; adjacent d=1',
    epistemic_status='observation; model fits descriptive, no global stability/uniqueness/attractor or phase-transition proof',
    bootstrap=dict(seed=340100,resamples=2000,unit='independent paired run; microscopic CI not a physical population uncertainty'),
    conditions=json.loads((ROOT/'conditions.json').read_text())))
  print(json.dumps(dict(reference=a_summary,cohorts=cohort_summary),indent=2))


if __name__=='__main__':
  parser=argparse.ArgumentParser();parser.add_argument('--spatial-only',action='store_true');main(parser.parse_args().spatial_only)
