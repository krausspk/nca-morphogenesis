"""Complete frequencies, precision differences and deterministic figure subset."""
from collections import Counter
import csv
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist,squareform
from common import *
from catalog import load_screen,canonical

def wilson(k,n):
  z=1.959963984540054;p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;e=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
  return [float(c-e),float(c+e)]

def mds(D,seed):
  rng=np.random.default_rng(seed);X=rng.normal(size=(len(D),2));old=np.inf
  for it in range(500):
    dist=np.linalg.norm(X[:,None]-X[None,:],axis=2);ratio=np.divide(D,dist,out=np.zeros_like(D),where=dist>1e-15)
    B=-ratio;np.fill_diagonal(B,-B.sum(1));Y=B@X/len(X);Y-=Y.mean(0)
    dd=np.linalg.norm(Y[:,None]-Y[None,:],axis=2);stress=float(((D-dd)**2).sum()/max((D*D).sum(),1e-30))
    X=Y
    if np.isfinite(old) and old-stress>=0 and old-stress<=1e-7*max(old,1e-20):
      break
    old=stress
  upper=np.triu_indices(len(D),1)
  return X,dict(seed=seed,iterations=it+1,normalized_stress=float(np.sqrt(stress)),distance_spearman=float(spearmanr(D[upper],dd[upper]).statistic))

def main():
  assert (ROOT/'confirmation_complete.json').exists()
  rows=json.loads((ROOT/'runs_screen.json').read_text());cats=json.loads((ROOT/'catalog_screen.json').read_text());confirmed=json.loads((ROOT/'runs_confirmed.json').read_text());byid={r['id']:r for r in confirmed}
  data=load_screen();z=np.load(ROOT/'confirmations.npz');cids=z['ids'].tolist();starts=np.load(ROOT/'starts.npz')['h'];W,F,target=roots()
  conditions=[]
  for name in dict.fromkeys(r['condition'] for r in rows):
    members=[r for r in rows if r['condition']==name];N=len(members);counts=Counter(r['screen']['category'] for r in members)
    indices=[int(r['id'][1:]) for r in members];initial=data['metrics'][0,indices,0]
    record=dict(condition=name,family=members[0]['family'],sigma=members[0]['sigma'],n=N,counts=dict(counts),intervals={k:wilson(counts.get(k,0),N) for k in ['W','exact_F_mask','stationary_nonwhite','stationary_white_other','unresolved']},initial_nonwhite=int((initial>0).sum()),initial_black_mean=float(initial.mean()),initial_black_min=int(initial.min()),initial_black_max=int(initial.max()),final_black_mean=float(np.mean([r['screen']['black'] for r in members])),exact_F_mask_count=sum(r['screen']['exact_F'] for r in members),fragment_count=sum(r['screen']['fragment'] for r in members),multiple_template_cover_count=sum(r['screen']['multiple_complete_template_cover'] for r in members))
    conditions.append(record)
  for r in rows:
    i=int(r['id'][1:]);initialmask=np.unpackbits(data['packed_masks'][0,i]).reshape(24,24);endmask=np.unpackbits(data['tail_masks'][-1,i]).reshape(24,24)
    r['initial_black']=int(initialmask.sum());r['initial_final_changed_pixels']=int((initialmask!=endmask).sum())
    r['confirmation']=byid.get(r['id'],{}).get('confirmation')
    if r['confirmation']:
      j=cids.index(r['id']);cmask=np.unpackbits(z['tail_masks'][-1,j]).reshape(24,24);k=TIMES.index(r['screen_horizon']);same_h=z['states'][k,j];same_mask=np.unpackbits(z['packed_masks'][k,j]).reshape(24,24)
      r['precision']=dict(mask_hamming=int((endmask!=same_mask).sum()),canonical_mask_same=r['screen']['canonical_key']==canonical(same_mask)[0],category_agree=r['screen']['category']==r['confirmation']['category'],category_comparison='screen atactual horizon vsconfirmation10000, jointly affected byprecision andduration',raw_endpoint_RMS=float(np.sqrt(np.mean((data['final'][i].astype(np.float64)-same_h)**2))),minimum_toroidal_endpoint_RMS=periodic_rms(data['final'][i].astype(np.float64),same_h)[0],final_vs_screen_mask_hamming=int((endmask!=cmask).sum()),float64_continuation_mask_hamming=int((same_mask!=cmask).sum()),screen_horizon=r['screen_horizon'],same_horizon_precision_comparison=True,confirm_horizon=10000)
  paired=[];rng=np.random.default_rng(3888)
  primary=[r for r in rows if r['family']=='gaussian'];base=np.array([r['screen']['black']>0 for r in primary if r['sigma']==.05])
  for sigma in [.1,.2,.5,1,2,3,4]:
    outcomes=np.array([r['screen']['black']>0 for r in primary if r['sigma']==sigma]);d=outcomes.astype(float)-base.astype(float)
    boot=d[rng.integers(0,64,(10000,64))].mean(1)
    paired.append(dict(sigma=sigma,n_pairs=64,nonwhite_rate_difference_vs_baseline=float(d.mean()),bootstrap95=np.quantile(boot,[.025,.975]).tolist(),discordant_up=int(((~base)&outcomes).sum()),discordant_down=int((base&~outcomes).sum())))
  reference_keys=[];ref_masks=[];ref_ids=[]
  for id in json.loads((ROOT/'plan.json').read_text())['Task37_reference_ids']:
    p=np.load(REF/'trajectories'/f'{id}.npz');mask=np.unpackbits(p['packed_masks'][-1]).reshape(24,24).astype(bool);key,shift=canonical(mask)
    if key not in reference_keys:
      reference_keys.append(key);ref_masks.append(np.roll(mask,shift,(0,1)));ref_ids.append(id)
  micro64=[]
  for r in confirmed:
    c=r['confirmation'];j=cids.index(r['id']);h=z['final'][j]
    for k,rep in enumerate(micro64):
      if rep['key']==c['canonical_key']:
        rms,inf,shift=periodic_rms(h,z['final'][rep['index']])
        if rms<=1e-8:
          c['micro_class64']=f'Q{k:03d}';c['micro_representative_RMS']=rms;break
    else:
      micro64.append(dict(key=c['canonical_key'],index=j,id=r['id']));c['micro_class64']=f'Q{len(micro64)-1:03d}';c['micro_representative_RMS']=0.
    matches=[]
    for id in json.loads((ROOT/'plan.json').read_text())['Task37_reference_ids']:
      p=np.load(REF/'trajectories'/f'{id}.npz');mask=np.unpackbits(p['packed_masks'][-1]).reshape(24,24).astype(bool)
      if canonical(mask)[0]==c['canonical_key']:
        rms,inf,shift=periodic_rms(h,p['final']);matches.append(dict(id=id,RMS=rms,infinity=inf,shift=shift,microscopic_match=rms<=1e-10 and inf<=1e-8))
    c['Task37_closest']=min(matches,key=lambda q:q['RMS']) if matches else None
  # One first-ID trajectory per displayed endpoint mask class keeps the joint plot legible.
  display=[]
  for c in cats:
    if c['black']==0 or c['exact_F']:
      display.append(c)
  display+= [c for c in cats if c not in display][:max(0,8-len(display))]
  display=display[:8];selected=[c['representative'] for c in display]
  assert all(id in cids for id in selected),'Displayed frequent classes should have selected confirmation representatives'
  js=[cids.index(id) for id in selected]
  atlas=np.array([np.frombuffer(bytes.fromhex(c['canonical_key']),np.uint8) for c in cats])
  mainmasks=np.array([np.unpackbits(np.frombuffer(bytes.fromhex(c['canonical_key']),np.uint8)).reshape(24,24) for c in display])
  # Main trajectories are explicitly the independent float64 replays, not population frequency estimates.
  field=z['states'][:,js];indices=[TIMES.index(t) for t in [0,1,4,16,64,256,1024,4096,10000]]
  point_h=[];metadata=[]
  for j,id in enumerate(selected):
    for k in indices:
      point_h.append(field[k,j]);metadata.append(dict(run=id,class_id=display[j]['id'],time=TIMES[k],kind='start' if TIMES[k]==0 else ('endpoint' if TIMES[k]==10000 else 'trajectory')))
  point_h.extend([W,F]);metadata += [dict(run='W_reference',class_id='Wref',time=None,kind='reference'),dict(run='F0_reference',class_id='Fref',time=None,kind='reference')]
  H=np.asarray(point_h);X=H.reshape(len(H),-1);D=squareform(pdist(X,metric='euclidean'))/96
  embed=len(cats)>=3 or sum(r['screen']['exact_F'] for r in rows)>=3
  emb=[];coords=[]
  if embed:
    for seed in [3801,3802]:
      xy,record=mds(D,seed);coords.append(xy);emb.append(record)
  if coords:
    best=int(np.argmin([r['normalized_stress'] for r in emb]));xy=coords[best]
  else:
    best=None;xy=np.zeros((len(H),2))
  U,s,V=np.linalg.svd(X-X.mean(0),full_matrices=False);pca=U[:,:3]*s[:3];explained=(s*s/(s*s).sum())[:3]
  save('figure_data.npz',W=W,F0=F,target=target,atlas_packed_masks=atlas,main_atlas_masks=mainmasks,main_class_ids=np.array([c['id'] for c in display]),selected_ids=np.array(selected),snapshot_times=z['times'],trajectory_h=field,trajectory_logits=np.asarray([model_for().logits(torch.from_numpy(a)).numpy() for a in field]),trajectory_metrics=z['metrics'][:,js],point_h=H,distance_matrix=D,mds=xy,mds_both=np.array(coords),pca3=pca,pca_explained=explained,reference_masks=np.array(ref_masks),reference_ids=np.array(ref_ids),confirmed_final_masks=np.unpackbits(z['tail_masks'][-1,js],axis=-1).reshape(len(js),24,24))
  for c in cats:
    c['Task37_mask_match']=c['canonical_key'] in reference_keys
    c['confirmed_ids']=[id for id in c['run_ids'] if id in byid]
    c['confirmed_canonical_changes']=[id for id in c['confirmed_ids'] if byid[id]['confirmation']['canonical_key']!=c['canonical_key']]
  write('figure_selection.json',dict(ids=selected,screen_classes=[c['id'] for c in display],rule='first ID per class; W/F reserved, thenfrequency; one perclass forreadability; all from confirmed subset',trajectory_dtype='float64 independentreplay, same exactstart, horizon10000',frequency_dtype='screen float32, all1120; no extrapolation of purposive confirmation frequencies',point_metadata=metadata,MDS_performed=embed,MDS_runs=emb,MDS_selected_seed=emb[best]['seed'] if emb else None,PCA3_explained=explained.tolist(),figure_data_sha256=sha(ROOT/'figure_data.npz')))
  write('runs_analysis.json',rows);write('confirmed_catalog.json',confirmed);write('conditions.json',conditions);write('paired_comparisons.json',paired);write('morphology_catalog.json',cats)
  with (ROOT/'runs.tsv').open('w',newline='',encoding='utf-8') as f:
    keys=['id','family','sigma','replicate','seed','screen_horizon','screen_category','mask_class','micro_class','initial_black','final_black','exact_F','fragment','multiple_template_cover','confirmed_category','known_root64','precision_mask_hamming']
    writer=csv.DictWriter(f,keys,delimiter='\t');writer.writeheader()
    for r in rows:
      s=r['screen'];c=r['confirmation'] or {}
      writer.writerow(dict(**{k:r[k] for k in keys[:6]},screen_category=s['category'],mask_class=s['mask_class'],micro_class=s['micro_class'],initial_black=r['initial_black'],final_black=s['black'],exact_F=s['exact_F'],fragment=s['fragment'],multiple_template_cover=s['multiple_complete_template_cover'],confirmed_category=c.get('category'),known_root64=c.get('known_root'),precision_mask_hamming=r.get('precision',{}).get('mask_hamming')))
  with (ROOT/'morphology_catalog.tsv').open('w',newline='',encoding='utf-8') as f:
    fields=['id','count','black','representative','condition','exact_F','micro_groups','Task37_mask_match','confirmed_n','confirmed_mask_changes']
    writer=csv.DictWriter(f,fields,delimiter='\t');writer.writeheader()
    for c in cats:
      writer.writerow({**{k:c[k] for k in fields[:6]},'micro_groups':len(c['micro_representatives']),'Task37_mask_match':c['Task37_mask_match'],'confirmed_n':len(c['confirmed_ids']),'confirmed_mask_changes':len(c['confirmed_canonical_changes'])})
  write('summary.json',dict(epistemic_status='observations, not unbiased basin volumes or stability proofs',screen_runs=len(rows),mandatory=1024,optional_W_centered=96,screen_counts=dict(Counter(r['screen']['category'] for r in rows)),canonical_mask_classes=len(cats),screen_micro_groups=sum(len(c['micro_representatives']) for c in cats),Task37_reference_mask_classes=len(reference_keys),sampled_mask_classes_matching_Task37=sum(c['Task37_mask_match'] for c in cats),conditions=conditions,paired_sigma=paired,confirmed_runs=len(confirmed),confirmed_counts=dict(Counter(r['confirmation']['category'] for r in confirmed)),confirmed_known_roots=dict(Counter(r['confirmation']['known_root'] or 'not_known_root' for r in confirmed)),screen_exact_F=sum(r['screen']['exact_F'] for r in rows),confirmed_exact_F=sum(r['confirmation']['exact_F'] for r in confirmed),screen_multiple_complete_covers=sum(r['screen']['multiple_complete_template_cover'] for r in rows),confirmed_multiple_complete_covers=sum(r['confirmation']['multiple_complete_template_cover'] for r in confirmed),initial_nonwhite_runs=sum(r['initial_black']>0 for r in rows),screen_fragments=sum(r['screen']['fragment'] for r in rows),precision_category_disagreements=sum(not r['precision']['category_agree'] for r in rows if 'precision' in r),precision_mask_disagreements=sum(r['precision']['mask_hamming']>0 for r in rows if 'precision' in r),MDS_runs=emb,PCA3_explained=explained.tolist(),confirmation_selection=json.loads((ROOT/'confirmation_selection.json').read_text()),actual_screen_horizons=dict(Counter(str(r['screen_horizon']) for r in rows)),actual_confirmation_horizon=10000,figure_recommendation='A atlas-first',resources=safe()))
  print('Analysis complete; classes',len(cats),'MDS',emb,flush=True)

if __name__=='__main__':
  torch.set_num_threads(2);main()
