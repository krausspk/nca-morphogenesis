"""Task40 numerical summaries from completed archived stages only."""
import csv,time,json
import numpy as np
from scipy.stats import spearmanr
from common import *
def read(name):
  with (ROOT/name).open() as f:return list(csv.DictReader(f))
def num(v):return float(v) if v not in ['',None] else np.nan
def table(name,rows):
  with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def corr(x,y):
  ok=np.isfinite(x)&np.isfinite(y)
  if ok.sum()<3 or np.ptp(x[ok])==0 or np.ptp(y[ok])==0:return None
  return float(spearmanr(x[ok],y[ok]).statistic)
def main():
  result=dict(task=40,stageA={},stageB={},stageC={},new_training=False,manuscript_changed=False)
  n=np.load(ROOT/'natural_series.npz');natural=json.loads((ROOT/'natural_results.json').read_text());audit=json.loads((ROOT/'projector_audit.json').read_text());p=np.load(ROOT/'projectors.npz');maps=np.load(ROOT/'linear_maps.npz');modes=np.load(T36/'modes.npz');spatial=np.load(ROOT/'natural_spatial.npz');floor=natural['floor']
  at=[]
  for t in [27,32,64,128,256,512,1024]:
    row=dict(t=t)
    for key in ['RMS','P11_RMS','P11_remainder_RMS','P45_RMS','P45_remainder_RMS','P11_orthogonal_overlap','P45_orthogonal_overlap','E_relative','P11_cross_RMS2']:
      values=n[key][t];finite=values[np.isfinite(values)];row[key+'_median']=float(np.median(finite)) if len(finite) else None;row[key+'_min']=float(np.min(finite)) if len(finite) else None;row[key+'_max']=float(np.max(finite)) if len(finite) else None
    at.append(row)
  table('natural_at_times.csv',at);prediction=read('prediction_metrics.csv');prediction_summary=[]
  for t in PLAN['A']['prediction_starts']:
    for s in PLAN['A']['prediction_horizons']:
      for label in ['full','P11','P45']:
        a=[num(r['relative_error']) for r in prediction if int(r['t'])==t and int(r['s'])==s and r['prediction']==label];a=np.array(a);a=a[np.isfinite(a)];prediction_summary.append(dict(t=t,s=s,prediction=label,n=len(a),median_relative_error=float(np.median(a)) if len(a) else None,min_relative_error=float(a.min()) if len(a) else None,max_relative_error=float(a.max()) if len(a) else None))
  table('prediction_summary.csv',prediction_summary)
  spatial_rows=[]
  for t in PLAN['A']['spatial_times']:
    for i in range(8):
      actual=spatial[f'actual_{t}'][i].ravel();slow=spatial[f'P11_{t}'][i].ravel();spatial_rows.append(dict(t=t,organism=i,actual_vs_slow=corr(actual,slow),actual_vs_right_envelope=corr(actual,maps['P11_right_leverage'].ravel()),actual_vs_stationary_FW=corr(actual,modes['stationary_FW_energy'].ravel()),slow_vs_stationary_FW=corr(slow,modes['stationary_FW_energy'].ravel())))
  table('natural_spatial_correlations.csv',spatial_rows)
  clean_archive=read('archive_metrics.csv')
  for row in clean_archive:
    if row['ratio_resolvable']!='True':
      for key in list(row):
        if 'relative' in key or 'overlap' in key:row[key]=''
  table('archive_metrics_resolvable.csv',clean_archive)
  unit_evaluations=read('natural_units.csv');unique={};duplicates=0
  for row in unit_evaluations:
    key=(row['t'],row['organism'],row['unit'])
    if key in unique:
      assert np.isclose(float(row['contribution_RMS']),float(unique[key]['contribution_RMS']),rtol=1e-12,atol=1e-25);duplicates+=1
    else:unique[key]=row
  table('natural_unit_contributions.csv',list(unique.values()));result['unit_checkpoint_deduplication']=dict(repeated_identical_archive_evaluations=duplicates,unique_rows=len(unique),rule='retain first identical value for each actual t/run/unit; no extra replicate')
  result['stageA']=dict(floor=floor,checkpoint_all_bitwise=all(r['bitwise'] for r in natural['checkpoint_checks']),formation_range=[min(r['stable_exact_through1024'] for r in natural['onsets']),max(r['stable_exact_through1024'] for r in natural['onsets'])],linear_onset_E01_range=[min(r['linear_onset_E01'] for r in natural['onsets']),max(r['linear_onset_E01'] for r in natural['onsets'])],linear_onset_E05_range=[min(r['linear_onset_E05'] for r in natural['onsets']),max(r['linear_onset_E05'] for r in natural['onsets'])],late_prediction_t512_s128=[r for r in prediction_summary if r['t']==512 and r['s']==128],at_times=at,projector_audit=audit,interpretation='bounded QR overlap is geometric; oblique component norms are not additive fractions')
  result['stageB']['linear_maps']=dict(Task36_unit_envelope_vs_excitation_spearman=corr(modes['unit_projector_energy'][:9].mean(0).ravel(),maps['P11_excitation'].ravel()),Task36_unit_envelope_vs_QR_spearman=corr(modes['unit_projector_energy'][:9].mean(0).ravel(),maps['P11_right_leverage'].ravel()),full_cells=576,readout_horizons=maps['readout_times'].tolist(),output_vs_excitation_spearman=corr(maps['P11_right_leverage'].ravel(),maps['P11_excitation'].ravel()),full_readout_horizon0_identity=bool(np.allclose(maps['readout_susceptibility'][0],np.dot(modes['readout_w'],modes['readout_w'])/16)))
  outmaps={};assoc=[];strata=[];global_rows=[]
  if (ROOT/'screen_trials.csv').exists():
    rows=read('screen_trials.csv');amps=sorted(set(num(r['amplitude']) for r in rows));directions=sorted(set(int(r['direction']) for r in rows));w=modes['readout_w'];W,F,target=arrays();margin=np.where(target,F@w+model_for().readout.bias.item(),-(F@w+model_for().readout.bias.item())).ravel();preds=dict(Task36_unit_envelope=modes['unit_projector_energy'][:9].mean(0).ravel(),right_output=maps['P11_right_leverage'].ravel(),left_leverage=maps['P11_left_leverage'].ravel(),excitation=maps['P11_excitation'].ravel(),distance_F=maps['distance_F'].ravel().astype(float),readout_margin=margin,stationary_FW=maps['stationary_FW_energy'].ravel())
    for amp in amps:
      selected=[r for r in rows if num(r['amplitude'])==amp];site_records={s:[r for r in selected if int(r['site'])==s] for s in range(576)};damage=np.full(576,np.nan);recovery=np.full(576,np.nan);micro=np.full(576,np.nan);slow=np.full(576,np.nan);rootdist=np.full(576,np.nan)
      for site,rr in site_records.items():
        if len(rr)!=len(directions):continue
        damage[site]=np.mean([r['damaged']=='True' for r in rr]);eligible=[int(r['phenotype_recovery_entry']) for r in rr if r['damaged']=='True' and r['final_correct']=='True'];recovery[site]=np.median(eligible) if eligible else np.nan;micro[site]=np.mean([r['micro_return_at_end']!='True' for r in rr]);slow[site]=np.mean([num(r['slow_final_RMS']) for r in rr]);rootdist[site]=np.mean([num(r['RMS_final']) for r in rr])
      for key,values in [('damage_fraction',damage),('conditional_recovery',recovery),('micro_nonreturn_fraction',micro),('final_slow_RMS',slow),('final_RMS',rootdist)]:
        outmaps[f'a{amp:g}_{key}']=values.reshape(24,24)
        for predictor,x in preds.items():assoc.append(dict(amplitude=amp,outcome=key,predictor=predictor,Spearman=corr(x,values),cells=int(np.sum(np.isfinite(values))),inference='descriptive spatial association; no independent-cell pvalue'))
      for kind in ['black','adjacent_white','other_white']:
        for direction in directions:
          rr=[r for r in selected if r['site_class']==kind and int(r['direction'])==direction]
          if not rr:continue
          damaged=[r for r in rr if r['damaged']=='True'];recovered=[r for r in damaged if r['final_correct']=='True'];strata.append(dict(amplitude=amp,site_class=kind,direction=direction,sites=len(rr),damage_fraction=float(len(damaged)/len(rr)),no_damage=len(rr)-len(damaged),conditional_recovery_median=float(np.median([int(r['phenotype_recovery_entry']) for r in recovered])) if recovered else None,damaged_censored=len(damaged)-len(recovered),micro_return_fraction=float(np.mean([r['micro_return_at_end']=='True' for r in rr])),median_final_RMS=float(np.median([num(r['RMS_final']) for r in rr]))))
      damaged=[r for r in selected if r['damaged']=='True'];global_rows.append(dict(amplitude=amp,trials=len(selected),damage_trials=len(damaged),no_damage_trials=len(selected)-len(damaged),damaged_recovered=sum(r['final_correct']=='True' for r in damaged),damaged_censored=sum(r['final_correct']!='True' for r in damaged),micro_return_at1024=sum(r['micro_return_at_end']=='True' for r in selected)))
    table('screen_associations.csv',assoc);table('screen_siteclass_direction.csv',strata);table('screen_counts.csv',global_rows);save('screen_maps.npz',**outmaps);result['stageB']['screen']=dict(status=json.loads((ROOT/'screen_status.json').read_text()),coverage=global_rows,direction_blocks=len(directions),spatial_sites=576,readout='continuous sensitivity is not binary damage probability',no_damage_separate=True)
    if (ROOT/'screen_extensions.csv').exists():result['stageB']['extensions']=read('screen_extensions.csv')
  if (ROOT/'causal_status.json').exists():
    status=json.loads((ROOT/'causal_status.json').read_text());result['stageC']['status']=status
    if status['status']=='complete':
      rr=json.loads((ROOT/'causal_records.json').read_text());effects=[]
      for case in sorted(set(r['case'] for r in rr)):
        records=[r for r in rr if r['case']==case];base=next(r for r in records if r['arm']=='baseline')
        for r in records:
          jointly=base['first_micro_return']>=0 and r['first_micro_return']>=0;effects.append(dict(case=case,trial=r['trial'],stage=r['stage'],arm=r['arm'],pre_Hamming=r['pre_Hamming'],post_Hamming=r['post_Hamming'],direct_mask_changes=r['direct_mask_changes'],intervention_RMS=r['intervention_RMS'],slow_pre_RMS=r['slow_pre_RMS'],slow_post_RMS=r['slow_post_RMS'],linear_E_pre=r['linear_E_pre'],integrated_Hamming=r['integrated_Hamming'],delta_integrated_Hamming=r['integrated_Hamming']-base['integrated_Hamming'],first_micro_return=r['first_micro_return'],baseline_first_micro_return=base['first_micro_return'],micro_return_time_difference=r['first_micro_return']-base['first_micro_return'] if jointly else None,phenotype_recovery_entry=r['phenotype_recovery_entry'],phenotype_censored=r['phenotype_censored']))
      table('causal_effects.csv',effects);summaries=[]
      for stage in sorted(set(r['stage'] for r in rr)):
        for arm in sorted(set(r['arm'] for r in rr)):
          a=[r for r in effects if r['stage']==stage and r['arm']==arm];times=[r['micro_return_time_difference'] for r in a if r['micro_return_time_difference'] is not None];summaries.append(dict(stage=stage,arm=arm,cases=len(a),direct_mask_change_cases=sum(r['direct_mask_changes']>0 for r in a),binary_integral_better=sum(r['delta_integrated_Hamming']<0 for r in a),binary_integral_worse=sum(r['delta_integrated_Hamming']>0 for r in a),binary_integral_same=sum(r['delta_integrated_Hamming']==0 for r in a),jointly_observed_micro_returns=len(times),median_micro_return_time_difference=float(np.median(times)) if times else None,censored_micro_returns=sum(r['first_micro_return']<0 for r in a)))
      table('causal_effect_summary.csv',summaries);result['stageC'].update(summary=summaries,selection=json.loads((ROOT/'causal_selection.json').read_text()),interpretation='intervention-induced mask changes are direct effects, not regeneration; causal state perturbation is not a necessity proof; paired cases/stages not independent')
  write('results.json',result);print('Analysis completed. StageA late t512 s128:',result['stageA']['late_prediction_t512_s128']);print('B',global_rows);print('C',result['stageC'].get('status',{}))
if __name__=='__main__':main()
