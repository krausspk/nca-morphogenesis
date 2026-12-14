"""Prepare morphology-homeostasis figures from Task39 archives only."""
from pathlib import Path
from collections import Counter
import json,csv,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
PROJECT=Path.cwd();SOURCE=PROJECT/'39_Repeated_Stochastic_Perturbations'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name,value):(HERE/name).write_text(json.dumps(value,indent=2)+'\n')
def read(name):return json.loads((SOURCE/name).read_text())
def table(name,rows):
  with (HERE/name).open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
  allrows=read('runs.json');rows=[r for r in allrows if r['kind']=='primary'];conditions=read('conditions.json');episodes=read('episodes.json');selection=read('selection.json');byid={r['id']:r for r in allrows};ids=['r0625','r0368','r0563'];assert [r['id'] for r in selection['examples']]==ids
  source_paths=[SOURCE/name for name in ['runs.json','conditions.json','episodes.json','selection.json','replay_selection.json','verification.json','manifest.sha256','plan.json','bootstrap_indices.npz','pulse_schedules.npz']]+[PROJECT/'35_Fixed_Point_Verification_and_Spectral_Stability/roots.npz',PROJECT/'36_Spatial_Structure_of_Morphogenetic_Eigenmodes/modes.npz',Path('C:/Users/Claus/Desktop/MG1_Figure8_Morphological_Homeostasis_Codex.pdf')]
  arrays={};condition_stats=[];summary_rows=[];batch_checks=[]
  # Read every original batch once; no model evolution or random draws.
  for path in sorted((SOURCE/'batches').glob('*.npz')):
    source_paths.append(path);z=np.load(path);f=z['floats'];integer=z['integers'];events=z['events']
    for j,id0 in enumerate(z['ids']):
      id=str(id0);r=byid[id];limit=r['horizon'];a=f[1:4097,j];d=integer[1:4097,j,0];ev=events[events[:,0]==j];assert len(ev)==r['n_pulses'];assert np.isclose(a[:,0].mean(),r['drive']['mean_dF'],rtol=1e-12,atol=1e-18);assert np.mean(d==0)==r['drive']['fraction_exact'];assert int(d.max())==r['drive']['max_D'];assert int(ev[:,5].max(initial=0))==r['pulse_max_D']
      if id in ids:
        arrays[id+'_RMS']=f[:8193,j,0];arrays[id+'_Hamming']=integer[:8193,j,0];arrays[id+'_events']=ev[:,1:]
      if limit>8192:
        arrays[id+'_extension_RMS']=f[8192:limit+1,j,0];arrays[id+'_extension_step_RMS']=f[8192:limit+1,j,4];arrays[id+'_extension_step_inf']=f[8192:limit+1,j,5]
      batch_checks.append(dict(id=id,mean_RMS=float(a[:,0].mean()),fraction_exact=float(np.mean(d==0)),max_ordinary_error=int(d.max()),max_postpulse_error=int(ev[:,5].max(initial=0)),pulse_count=len(ev)))
  assert len(rows)==672 and len(conditions)==42
  for c in conditions:
    group=sorted([r for r in rows if r['P']==c['P'] and r['sigma']==c['sigma']],key=lambda r:r['replicate']);assert len(group)==16;assert [r['replicate'] for r in group]==list(range(16));assert np.median([r['drive']['mean_dF'] for r in group])==c['median_run_mean_dF'];assert np.mean([r['drive']['fraction_exact'] for r in group])==c['mean_fraction_exact'];assert sum(r['fixed']['outcome']=='F0' for r in group)==c['confirmed_F0_fixed']
    condition_stats.append(dict(P=c['P'],sigma=c['sigma'],ordinary_damage=sum(r['first_visible_error'] is not None for r in group)/16,postpulse_damage=sum(r['first_instantaneous_error'] is not None for r in group)/16,median_max_Hamming=float(np.median([r['drive']['max_D'] for r in group])),completed_episodes=sum(r['completed_driven_episodes'] for r in group),censored_episodes=sum(r['driven_episode_count']-r['completed_driven_episodes'] for r in group)))
  import torch
  checkpoint=PROJECT/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt';source_paths.append(checkpoint);state=torch.load(checkpoint,map_location='cpu',weights_only=True);weight=state['readout.weight'].double().numpy().reshape(16);bias=state['readout.bias'].item();root=np.load(PROJECT/'35_Fixed_Point_Verification_and_Spectral_Stability/roots.npz')['F'][0];target=root@weight+bias>0;arrays.update(target=target,root=root,readout_w=weight,readout_b=bias)
  snapshot_specs={'r0625':[(0,'ordinary'),(0,'pulse_plus'),(1,'ordinary'),(4096,'ordinary'),(8192,'ordinary')],'r0368':[(1952,'ordinary'),(1952,'pulse_plus'),(1953,'ordinary'),(1959,'ordinary'),(8192,'ordinary')],'r0563':[(2766,'ordinary'),(2766,'pulse_plus'),(2767,'ordinary'),(4096,'ordinary'),(8192,'ordinary')]}
  snapshot_metadata={};examples=[]
  for id in ids:
    r=byid[id];path=SOURCE/'selected'/f'{id}_fields.npz';projection=SOURCE/'selected'/f'{id}_projection.npz';source_paths.extend([path,projection]);fields=np.load(path);z=np.load(projection);assert np.allclose(z['floats'][:8193,0],arrays[id+'_RMS'],rtol=1e-12,atol=1e-15);assert np.array_equal(z['integers'][:8193,0],arrays[id+'_Hamming']);masks=[];meta=[]
    for time,kind in snapshot_specs[id]:
      matches=np.flatnonzero((fields['time']==time)&(fields['kind']==kind));h=None
      if len(matches):
        h=fields['h'][matches[0]];mask=h@weight+bias>0
      else:
        assert kind=='ordinary';mask=np.unpackbits(z['packed_masks'][time],count=576).reshape(24,24).astype(bool)
      error=int(np.count_nonzero(mask!=target))
      if kind=='ordinary':assert error==arrays[id+'_Hamming'][time]
      else:
        pulse=z['pulse'][z['pulse'][:,0]==time][0];assert error==int(pulse[4]);before_index=np.flatnonzero((fields['time']==time)&(fields['kind']=='ordinary'))[0];delta=h-fields['h'][before_index];site=np.flatnonzero(np.any(delta!=0,axis=-1).ravel());assert len(site)==1 and site[0]==int(pulse[1]);assert np.isclose(np.linalg.norm(delta),pulse[2],rtol=1e-12)
      masks.append(mask);meta.append(dict(time=time,kind=kind,Hamming=error,source='archived full field' if h is not None else 'archived full binary mask'))
    arrays[id+'_snapshots']=np.array(masks);snapshot_metadata[id]=meta;examples.append(dict(id=id,role=next(e['role'] for e in selection['examples'] if e['id']==id),P=r['P'],sigma=r['sigma'],max_ordinary_error=r['drive']['max_D'],max_postpulse_error=r['pulse_max_D'],fixed_outcome=r['fixed']['outcome'],final_outcome=r['final']['outcome'],horizon_main=8192,horizon_archived=r['horizon']))
  for r in rows:
    summary_rows.append(dict(id=r['id'],P=r['P'],sigma=r['sigma'],replicate=r['replicate'],driven_mean_RMS=r['drive']['mean_dF'],ordinary_exact_fraction=r['drive']['fraction_exact'],max_ordinary_Hamming=r['drive']['max_D'],max_postpulse_Hamming=r['pulse_max_D'],ordinary_damage=r['first_visible_error'] is not None,postpulse_damage=r['first_instantaneous_error'] is not None,driven_episodes=r['driven_episode_count'],completed_driven_episodes=r['completed_driven_episodes'],fixed_F0_return=r['fixed']['outcome']=='F0',fixed_outcome=r['fixed']['outcome'],final_outcome=r['final']['outcome'],recovery_horizon=r['recovery_horizon'],F0_return_entry=r['F0_recovery']['entry'],F0_return_confirmation=r['F0_recovery']['confirmation'],return_censored=r['fixed']['outcome']!='F0',final_exact_phenotype=r['final_original_phenotype'],final_Hamming=r['final_D'],final_RMS=r['final_dF']))
  driven_episodes=[r for r in episodes if r['phase']=='drive'];assert len(driven_episodes)==804;assert sum(not r['right_censored'] for r in driven_episodes)==713
  assert sum(r['first_visible_error'] is not None for r in rows)==138;assert sum(r['first_instantaneous_error'] is not None for r in rows)==131;assert sum(r['first_visible_error'] is None and r['first_instantaneous_error'] is None for r in rows)==528;assert sum(r['completed_driven_episodes']>0 and r['fixed']['outcome']=='F0' for r in rows)==44
  assert Counter(r['fixed']['outcome'] for r in rows)==Counter(F0=570,other_stationary_candidate=97,unresolved=5);assert Counter(r['final']['outcome'] for r in rows)==Counter(F0=570,other_stationary_candidate=102);assert sum(r['final_original_phenotype'] for r in rows)==581
  np.savez_compressed(HERE/'figure_data.npz',**arrays);write('conditions.json',conditions);write('runs.json',rows);write('controls.json',[r for r in allrows if r['kind']!='primary']);write('episodes.json',episodes);write('condition_damage.json',condition_stats);write('snapshot_metadata.json',snapshot_metadata);write('examples.json',examples);table('individual_runs.csv',summary_rows);table('condition_damage.csv',condition_stats);table('batch_checks.csv',batch_checks)
  write('provenance.json',dict(source_project=str(PROJECT),source_hashes={str(p.resolve()):sha(p) for p in source_paths},data_sha256=sha(HERE/'figure_data.npz'),new_simulations=0,new_training=0,primary_common_recovery_horizon=4096,drive_horizon=4096,main_example_horizon=8192,extension_scope='only5 unresolved primary cases through10000 recovery updates; excluded from primary return maps',main_nonreturn_snapshot_8192='archived projection packed mask because no full field at8192 in r0563_fields.npz; no missing morphology data',coordinates='every snapshot uses fixed roll12,12, no state-dependent alignment; all measurements in original absolute grid',exposure='one Bernoulli event per update; one uniform cell,16 iid Gaussian components, before original G; no clipping or angle/readout perturbation',controls='8 deterministic technical identity checks; not additional independent biological replicates'))
  print('All672 primary runs +8 controls,42 conditions and3 exact examples prepared; no new dynamics.')

if __name__=='__main__':
  main()
