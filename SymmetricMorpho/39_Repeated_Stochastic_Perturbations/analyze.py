"""Phase-aware run summaries, replicate uncertainty and deterministic examples."""
from collections import Counter
import csv
from common import *

def window(good):
  good=np.asarray(good,dtype=bool);raw=np.flatnonzero(good);wrong=np.flatnonzero(~good)
  last=(int(wrong[-1])+1 if len(wrong) else 0) if good[-1] else None
  persistent=last if last is not None and len(good)-last>=32 else None
  ix=np.flatnonzero(np.convolve(np.asarray(good,dtype=np.int16),np.ones(32,dtype=np.int16),'valid')==32)
  if not len(ix):
    return dict(entry=None,confirmation=None,persists=False,first_raw_entry=int(raw[0]) if len(raw) else None,final_persistent_entry=persistent)
  first=int(ix[0]);return dict(entry=first,confirmation=first+31,persists=bool(good[first:].all()),first_raw_entry=int(raw[0]),final_persistent_entry=persistent)

def episodes(damage,offset):
  bad=np.asarray(damage)>0;edge=np.diff(np.r_[False,bad,False].astype(int));starts=np.flatnonzero(edge==1);ends=np.flatnonzero(edge==-1)
  return [dict(start=int(offset+a),last_error=int(offset+b-1),duration=int(b-a),left_censored=bool(a==0 and offset==DRIVE),right_censored=bool(b==len(bad)),return_time=int(offset+b) if b<len(bad) else None) for a,b in zip(starts,ends)]

def phase_stats(f,d):
  return dict(mean_dF=float(f.mean()),quantiles_dF=np.quantile(f,[.05,.5,.95,.99]).tolist(),mean_D=float(d.mean()),quantiles_D=np.quantile(d,[.05,.5,.95,.99]).tolist(),fraction_exact=float((d==0).mean()),max_D=int(d.max()),max_dF=float(f.max()))

def wilson(k,n):
  z=1.959963984540054;p=k/n;den=1+z*z/n;center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
  return [float(center-half),float(center+half)]

def select_examples(rows):
  primary=[r for r in rows if r['kind']=='primary'];groups={}
  for r in primary:
    groups.setdefault((r['P'],r['sigma']),[]).append(r)
  selected=[];alternatives={}
  robust=[r for r in primary if r['drive']['max_D']==0 and r['pulse_max_D']==0 and r['n_pulses']>0 and r['fixed']['outcome']=='F0']
  if robust:
    candidates={key:[r for r in members if r in robust] for key,members in groups.items()};candidates={k:v for k,v in candidates.items() if v}
    key=max(candidates,key=lambda k:(np.median([r['drive']['mean_dF'] for r in candidates[k]]),-k[0],-k[1]));pool=candidates[key];med=float(np.median([r['drive']['mean_dF'] for r in pool]));choice=min(pool,key=lambda r:(abs(r['drive']['mean_dF']-med),r['id']))
    selected.append(dict(role='robust',id=choice['id'],reason='largest eligible conditionmedian microscopicexcursion, nearestmedian run; noordinary orinstantaneous damage'));alternatives['robust']=[r['id'] for r in sorted(robust,key=lambda r:r['id'])]
  regen=[r for r in primary if r['completed_driven_episodes']>0 and r['fixed']['outcome']=='F0']
  if regen:
    pool=sorted(regen,key=lambda r:(r['drive']['max_D'],r['id']));choice=pool[(len(pool)-1)//2]
    if choice['id'] not in [r['id'] for r in selected]:
      selected.append(dict(role='regenerative',id=choice['id'],reason='lower median maxordinary damage among completedepisode plusfixedF0return runs'))
    alternatives['regenerative']=[r['id'] for r in pool]
  fail=[r for r in primary if r['final']['outcome']!='F0']
  if fail:
    priority=['W','translated_F0','other_stationary_candidate','unresolved'];category=next(k for k in priority if any(r['final']['outcome']==k for r in fail));pool=[r for r in fail if r['final']['outcome']==category]
    key=max({(r['P'],r['sigma']) for r in pool},key=lambda k:(sum(r['final']['outcome']!='F0' for r in groups[k])/len(groups[k]),-k[0],-k[1]));pool=[r for r in pool if (r['P'],r['sigma'])==key];med=np.median([r['drive']['max_D'] for r in pool]);choice=min(pool,key=lambda r:(abs(r['drive']['max_D']-med),r['id']))
    selected.append(dict(role='nonreturn',id=choice['id'],reason='knownalternative root priority, highestcondition nonreturn fraction, nearestmedian damage'));alternatives['nonreturn']=[r['id'] for r in sorted(fail,key=lambda r:r['id'])]
  return dict(examples=selected,alternatives=alternatives,illustrative_not_typical=True,selection_code_sha256=sha(ROOT/'analyze.py'))

def main():
  assert (ROOT/'primary_complete.json').exists()
  complete=json.loads((ROOT/'runs_completed.json').read_text());rows=[];all_episodes=[]
  cache={}
  for r in complete:
    if r['batch'] not in cache:
      cache={r['batch']:np.load(ROOT/f'batches/b{r["batch"]:03d}.npz')}
    z=cache[r['batch']];j=r['local_index'];end=r['horizon'];f=z['floats'][:end+1,j];integers=z['integers'][:end+1,j];D=integers[:,0];ev=z['events'];ev=ev[ev[:,0]==j]
    drive=phase_stats(f[1:DRIVE+1,0],D[1:DRIVE+1]);half=phase_stats(f[DRIVE//2+1:DRIVE+1,0],D[DRIVE//2+1:DRIVE+1])
    ep=episodes(D[1:DRIVE+1],1);re=episodes(D[DRIVE:],DRIVE);finished=sum(not e['right_censored'] for e in ep)
    ordinary=np.flatnonzero(D[1:DRIVE+1]>0);pulse=ev[ev[:,5]>0]
    recovery=f[DRIVE:];recD=D[DRIVE:];goodF=(recovery[:,0]<=1e-10)&(recovery[:,1]<=1e-8);goodW=(recovery[:,2]<=1e-10)&(recovery[:,3]<=1e-8)
    ph=window(recD==0);Freturn=window(goodF);Wreturn=window(goodW)
    sensitivity={name:bool(((recovery[-32:,0]<=rms)&(recovery[-32:,1]<=inf)).all()) for name,rms,inf in [('loose',1e-9,1e-7),('primary',1e-10,1e-8),('strict',1e-11,1e-9)]}
    row=dict(**r,drive=drive,drive_second_half=half,n_pulses=len(ev),expected_pulses=DRIVE*r['P'],probability_no_pulse=float((1-r['P'])**DRIVE),first_visible_error=int(ordinary[0]+1) if len(ordinary) else None,first_instantaneous_error=int(pulse[0,1]) if len(pulse) else None,pulse_max_D=int(ev[:,5].max()) if len(ev) else 0,pulse_max_dF=float(ev[:,4].max()) if len(ev) else 0.,realized_mean_injected_squared_norm=float((ev[:,3]**2).sum()/DRIVE),expected_injected_squared_norm=16*r['P']*r['sigma']**2,driven_episode_count=len(ep),completed_driven_episodes=finished,driven_episode_return_fraction=finished/len(ep) if ep else None,driven_episodes=ep,recovery_episodes=re,phenotype_recovery=ph,F0_recovery=Freturn,W_recovery=Wreturn,final_original_phenotype=bool(D[-1]==0),final_D=int(D[-1]),final_dF=float(f[-1,0]),final_dW=float(f[-1,2]),return_sensitivity=sensitivity)
    rows.append(row);all_episodes += [dict(id=r['id'],phase=phase,**e) for phase,es in [('drive',ep),('recovery',re)] for e in es]
  write('runs.json',rows);write('episodes.json',all_episodes);selection=select_examples(rows);write('selection.json',selection)
  rng=np.random.default_rng(3999);boot=rng.integers(0,16,(10000,16));conditions=[]
  for P in [.001,.003,.01,.03,.1,.3,1.]:
    for sigma in [.1,.3,.6,1.,2.,4.]:
      members=sorted([r for r in rows if r['kind']=='primary' and r['P']==P and r['sigma']==sigma],key=lambda r:r['replicate']);n=len(members);assert n==16
      mean=np.array([r['drive']['mean_dF'] for r in members]);exact=np.array([r['drive']['fraction_exact'] for r in members]);returned=sum(r['fixed']['outcome']=='F0' for r in members);final_returned=sum(r['final']['outcome']=='F0' for r in members)
      conditions.append(dict(P=P,sigma=sigma,n=n,mean_driven_dF=float(mean.mean()),median_run_mean_dF=float(np.median(mean)),mean_dF_bootstrap95=np.quantile(mean[boot].mean(1),[.025,.975]).tolist(),mean_fraction_exact=float(exact.mean()),fraction_exact_bootstrap95=np.quantile(exact[boot].mean(1),[.025,.975]).tolist(),confirmed_F0_fixed=returned,confirmed_F0_fixed_fraction=returned/n,confirmed_F0_fixed_Wilson95=wilson(returned,n),confirmed_F0_final=final_returned,confirmed_F0_final_Wilson95=wilson(final_returned,n),final_outcomes=dict(Counter(r['final']['outcome'] for r in members)),zero_pulse_runs=sum(r['n_pulses']==0 for r in members),event_count=sum(r['n_pulses'] for r in members),mean_exact_secondhalf=float(np.mean([r['drive_second_half']['fraction_exact'] for r in members])),mean_dF_secondhalf=float(np.mean([r['drive_second_half']['mean_dF'] for r in members]))))
  save('bootstrap_indices.npz',replicate_indices=boot)
  for c in conditions:
    members=sorted([r for r in rows if r['kind']=='primary' and r['P']==c['P'] and r['sigma']==c['sigma']],key=lambda r:r['replicate'])
    means=np.array([r['drive']['mean_dF'] for r in members]);c['median_run_mean_dF_bootstrap95']=np.quantile(np.median(means[boot],axis=1),[.025,.975]).tolist()
    c['run_phase_quantile_bootstrap95']={}
    for quantity in ['dF','D']:
      values=np.array([r['drive']['quantiles_'+quantity] for r in members])
      c['run_phase_quantile_bootstrap95'][quantity]=dict(estimand='replicate mean of within-run driven quantiles; q=.05,.5,.95,.99',estimate=values.mean(0).tolist(),CI95=np.quantile(values[boot].mean(1),[.025,.975],axis=0).T.tolist())
  write('conditions.json',conditions)
  fields=['id','kind','P','sigma','replicate','horizon','recovery_horizon','n_pulses','mean_dF','fraction_exact','max_D','first_error','driven_episodes','completed_driven_episodes','phenotype_entry','phenotype_confirm','F0_entry','F0_confirm','fixed_outcome','final_outcome','final_D','final_dF']
  with (ROOT/'runs.tsv').open('w',newline='',encoding='utf-8') as stream:
    w=csv.DictWriter(stream,fields,delimiter='\t');w.writeheader()
    for r in rows:
      w.writerow({**{k:r[k] for k in fields[:8]},'mean_dF':r['drive']['mean_dF'],'fraction_exact':r['drive']['fraction_exact'],'max_D':r['drive']['max_D'],'first_error':r['first_visible_error'],'driven_episodes':r['driven_episode_count'],'completed_driven_episodes':r['completed_driven_episodes'],'phenotype_entry':r['phenotype_recovery']['entry'],'phenotype_confirm':r['phenotype_recovery']['confirmation'],'F0_entry':r['F0_recovery']['entry'],'F0_confirm':r['F0_recovery']['confirmation'],'fixed_outcome':r['fixed']['outcome'],'final_outcome':r['final']['outcome'],'final_D':r['final_D'],'final_dF':r['final_dF']})
  write('summary.json',dict(primary_runs=672,controls=8,completed=len(rows),primary_final_outcomes=dict(Counter(r['final']['outcome'] for r in rows if r['kind']=='primary')),primary_fixed_outcomes=dict(Counter(r['fixed']['outcome'] for r in rows if r['kind']=='primary')),final_original_phenotype=sum(r['final_original_phenotype'] for r in rows if r['kind']=='primary'),zero_event_primary_ids=[r['id'] for r in rows if r['kind']=='primary' and r['n_pulses']==0],conditions=conditions,illustrative_selection=selection,resources=safe()))
  print('Analysis',len(rows),'runs; examples',selection['examples'],flush=True)

if __name__=='__main__':
  main()
