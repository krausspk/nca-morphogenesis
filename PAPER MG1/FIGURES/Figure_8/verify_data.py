"""Independent checks of every dose, phase summary, episode, return and export."""
from pathlib import Path
from collections import Counter
import json,hashlib,re
import numpy as np
from scipy.stats import norm
import fitz
from PIL import Image
import matplotlib.pyplot as plt
from plot_figures import field
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
  provenance=read('provenance.json');project=Path(provenance['source_project']);source=project/'39_Repeated_Stochastic_Perturbations';z=np.load(HERE/'figure_data.npz');rows=read('runs.json');allrows=json.loads((source/'runs.json').read_text());byid={r['id']:r for r in allrows};conditions=read('conditions.json');schedules=np.load(source/'pulse_schedules.npz');episode_count=0;event_count=0;checked=0;fixed=Counter();final=Counter()
  for path,digest in provenance['source_hashes'].items():assert sha(path)==digest,path
  for path in sorted((source/'batches').glob('*.npz')):
    raw=np.load(path)
    for j,id0 in enumerate(raw['ids']):
      id=str(id0);r=byid[id];limit=r['horizon'];f=raw['floats'][:limit+1,j];d=raw['integers'][:limit+1,j,0];ev=raw['events'][raw['events'][:,0]==j];rep=r['replicate'];expected=np.flatnonzero(schedules['uniforms'][rep]<r['P']);assert np.array_equal(ev[:,1].astype(int),expected);assert np.all(ev[:,1]<4096);assert np.array_equal(ev[:,2],schedules['sites'][rep,expected]);assert np.allclose(ev[:,3],r['sigma']*np.linalg.norm(schedules['gaussian'][rep,expected],axis=-1),rtol=1e-12,atol=1e-13);event_count+=len(ev);checked+=1
      assert np.isclose(f[1:4097,0].mean(),r['drive']['mean_dF'],rtol=1e-12,atol=1e-18);assert np.mean(d[1:4097]==0)==r['drive']['fraction_exact'];assert d[1:4097].max()==r['drive']['max_D'];assert int(ev[:,5].max(initial=0))==r['pulse_max_D']
      bad=d[1:4097]>0;edges=np.diff(np.r_[False,bad,False].astype(int));starts=np.flatnonzero(edges==1)+1;last=np.flatnonzero(edges==-1);derived=[(int(a),int(b),int(b-a+1),bool(b==4096)) for a,b in zip(starts,last)];stored=[(e['start'],e['last_error'],e['duration'],e['right_censored']) for e in r['driven_episodes']];assert derived==stored,id
      recovery=f[4096:];good=(recovery[:,0]<=1e-10)&(recovery[:,1]<=1e-8);windows=np.lib.stride_tricks.sliding_window_view(good,32).all(-1);hits=np.flatnonzero(windows);entry=int(hits[0]) if len(hits) else None;assert entry==r['F0_recovery']['entry'];assert r['F0_recovery']['confirmation']==(entry+31 if entry is not None else None)
      root_fixed=bool(good[4096-31:4097].all());stationary_fixed=bool((f[8161:8193,4]<=1e-10).all() and (f[8161:8193,5]<=1e-8).all());outcome='F0' if root_fixed else ('other_stationary_candidate' if stationary_fixed else 'unresolved');assert outcome==r['fixed']['outcome'],id
      if r['kind']=='primary':
        fixed[outcome]+=1;final[r['final']['outcome']]+=1;episode_count+=len(derived)
        if limit>8192:
          assert np.array_equal(z[id+'_extension_step_RMS'],f[8192:,4]);assert np.array_equal(z[id+'_extension_RMS'],f[8192:,0]);assert (f[-32:,4]<=1e-10).all() and (f[-32:,5]<=1e-8).all();assert not good[-32:].all()
      if id in ['r0625','r0368','r0563']:
        assert np.array_equal(z[id+'_RMS'],f[:8193,0]);assert np.array_equal(z[id+'_Hamming'],d[:8193]);assert np.array_equal(z[id+'_events'],ev[:,1:])
  assert checked==680 and fixed==Counter(F0=570,other_stationary_candidate=97,unresolved=5);assert final==Counter(F0=570,other_stationary_candidate=102);assert episode_count==804
  # Independent recomputation of archived pointwise Wilson and paired-bootstrap intervals.
  boot=np.load(source/'bootstrap_indices.npz')['replicate_indices'];q=norm.ppf(.975)
  for c in conditions:
    group=sorted([r for r in rows if r['P']==c['P'] and r['sigma']==c['sigma']],key=lambda r:r['replicate']);x=np.array([r['drive']['mean_dF'] for r in group]);y=np.array([r['drive']['fraction_exact'] for r in group]);n=16;k=sum(r['fixed']['outcome']=='F0' for r in group);p=k/n;den=1+q*q/n;center=(p+q*q/(2*n))/den;radius=q*np.sqrt(p*(1-p)/n+q*q/(4*n*n))/den;assert np.allclose([center-radius,center+radius],c['confirmed_F0_fixed_Wilson95'],rtol=1e-12,atol=1e-14)
    assert np.median(x)==c['median_run_mean_dF'] and y.mean()==c['mean_fraction_exact'];assert np.allclose(np.quantile(np.median(x[boot],axis=1),[.025,.975]),c['median_run_mean_dF_bootstrap95'],rtol=1e-12,atol=1e-14);assert np.allclose(np.quantile(y[boot].mean(1),[.025,.975]),c['fraction_exact_bootstrap95'],rtol=1e-12,atol=1e-14)
  # Audit the vector mask drawing itself, including zero rotation and the fixed toroidal cut.
  masks_checked=0
  for id,meta in read('snapshot_metadata.json').items():
    for mask,m in zip(z[id+'_snapshots'],meta):
      assert np.count_nonzero(mask!=z['target'])==m['Hamming'];fig,ax=plt.subplots();field(ax,mask);reconstructed=np.zeros((24,24),bool)
      for patch in ax.patches:
        assert patch.angle==0;x,y=patch.get_xy();w,h=patch.get_width(),patch.get_height();assert h==1;reconstructed[int(y):int(y+h),int(x):int(x+w)]=True
      assert np.array_equal(reconstructed,np.roll(mask,(12,12),(0,1)));plt.close(fig);masks_checked+=1
  assert masks_checked==15
  snapshots=read('snapshot_metadata.json')['r0368'];assert [r['Hamming'] for r in snapshots]==[0,1,1,0,0];assert next(r for r in read('examples.json') if r['role']=='robust')['max_postpulse_error']==0
  figures=[]
  for name in ['Fig_8','Fig_S20','Fig_S21','Fig_S22']:
    doc=fitz.open(str(HERE/(name+'.pdf')));assert len(doc)==1;assert len(doc[0].get_images())==0;assert abs(doc[0].rect.width*25.4/72-180)<.01;assert '<image' not in (HERE/(name+'.svg')).read_text(encoding='utf-8');image=Image.open(HERE/(name+'.png'));assert all(abs(d-360)<.1 for d in image.info['dpi'])
    for block in doc[0].get_text('dict')['blocks']:
      for line in block.get('lines',[]):
        for span in line.get('spans',[]):assert span['bbox'][0]>=-1 and span['bbox'][2]<=doc[0].rect.width+1,(name,span['text'])
    figures.append(dict(name=name,pages=1,width_mm=180,PNG_dpi=360,vector_labels_and_masks=True,sha256=sha(HERE/(name+'.pdf'))))
  latex=project.parent/'PAPER MG1/LATEX';docs={}
  for name,meta in read('document_inputs.json').items():
    old=(latex/name).read_bytes();new=(HERE/'latex_review'/name).read_bytes();assert sha(latex/name)==meta['original_sha256'];assert sha(HERE/'latex_review'/name)==meta['updated_sha256'];prefix,suffix=old.split(b'\\end{document}');assert new.startswith(prefix) and new.endswith(b'\\end{document}'+suffix)
    log=(HERE/'latex_review'/Path(name).with_suffix('.log')).read_text(errors='replace');oldlog=(latex/Path(name).with_suffix('.log')).read_text(errors='replace');pattern=r'Float too large for page by ([0-9.]+)pt';assert re.findall(pattern,log)==re.findall(pattern,oldlog);assert 'undefined references' not in log and 'Error:' not in log;docs[name]=dict(existing_bytes_preserved=True,no_new_float_or_reference_errors=True,existing_float_warnings_pt=re.findall(pattern,oldlog))
  result=dict(passed=True,source_hashes_unchanged=len(provenance['source_hashes']),all680_schedules_and_phase_summaries_checked=True,events_checked=event_count,primary_runs=672,conditions=42,replicates_per_condition=16,primary_fixed_outcomes=dict(fixed),primary_final_outcomes=dict(final),all804_driven_episodes_reconstructed=True,all_return_entries_and_confirmation_windows_checked=True,archived_Wilson_and_paired_bootstrap_intervals_independently_recomputed=True,snapshots_checked=masks_checked,snapshot_vector_geometry_exact=True,regenerative_damage_and_repair_masks_verified=True,robust_postpulse_max_error_zero=True,all_three_examples_use_common_global_horizon=8192,extension_primary_separation_verified=True,figures=figures,documents=docs,new_simulations=0,new_training=0,script_sha256={path.name:sha(path) for path in HERE.glob('*.py')})
  (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
  main()
