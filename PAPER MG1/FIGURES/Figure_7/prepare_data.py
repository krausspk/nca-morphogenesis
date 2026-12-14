"""Read Task38 archives only: Figure7, complete atlas and supplements."""
from pathlib import Path
from collections import Counter
import json,csv,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
PROJECT=Path.cwd();SOURCE=PROJECT/'38_Seedless_Morphogenesis_and_Attractor_Discovery'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(name):return json.loads((SOURCE/name).read_text())
def write(name,data):(HERE/name).write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
def table(name,rows):
  with (HERE/name).open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
  rows=read('runs_analysis.json');screen=read('runs_screen.json');conditions=read('conditions.json');cats=read('morphology_catalog.json');statistics=read('initial_statistics.json');conf=np.load(SOURCE/'confirmations.npz');oldfig=np.load(SOURCE/'figure_data.npz');byid={r['id']:r for r in rows};statbyid={r['id']:r for r in statistics}
  sources=[SOURCE/n for n in ['runs_analysis.json','runs_screen.json','runs_confirmed.json','conditions.json','morphology_catalog.json','morphology_catalog.tsv','initial_statistics.json','confirmation_selection.json','figure_data.npz','confirmations.npz','paired_comparisons.json','verification.json','manifest.sha256','plan.json']]
  sources+=[PROJECT/'36_Spatial_Structure_of_Morphogenetic_Eigenmodes/modes.npz',SOURCE/'starts.npz',Path('C:/Users/Claus/Desktop/MG1_Figure7_Spontaneous_Morphogenesis_Codex.pdf')]
  # Read archived float32 endpoints; no call to the NCA update rule.
  final_masks=np.empty((1120,24,24),bool);horizons=np.empty(1120,int);screen_tail=np.empty((32,1120,6))
  for path in sorted((SOURCE/'screen').glob('*.npz')):
    sources.append(path);z=np.load(path);ids=z['ids'];final_masks[ids]=np.unpackbits(z['tail_masks'][-1],axis=-1,count=576).reshape(len(ids),24,24);horizons[ids]=z['horizon'];screen_tail[:,ids]=z['tail_metrics']
  assert len(rows)==1120 and len(cats)==109 and sum(c['count'] for c in cats)==1120
  for c in conditions:
    rr=[r for r in rows if r['condition']==c['condition']];assert len(rr)==c['n'];assert dict(Counter(r['screen']['category'] for r in rr))==c['counts']
  assert Counter(r['screen']['category'] for r in rows)==Counter(W=218,stationary_nonwhite=800,unresolved=102)
  masks=np.array([np.unpackbits(np.frombuffer(bytes.fromhex(c['canonical_key']),np.uint8),count=576).reshape(24,24) for c in cats]);assert cats[0]['id']=='C000' and cats[0]['count']==770
  for c,mask in zip(cats,masks):
    assert len(c['run_ids'])==c['count'] and int(mask.sum())==c['black']
    for id in c['run_ids']:
      r=byid[id];index=int(id[1:]);assert r['screen']['mask_class']==c['id'];assert final_masks[index].sum()==mask.sum();assert horizons[index]==r['screen_horizon']
  # Frequency-first, plus small stationary forms, then greedy canonical-mask diversity.
  chosen=[0]+[i for i,c in enumerate(cats) if c['id'] not in ['C000','C001']][:3]
  chosen+=[i for i,c in enumerate(cats) if 0<c['black']<=20 and i not in chosen][:3]
  while len(chosen)<10:
    eligible=[i for i,c in enumerate(cats) if i not in chosen and c['id']!='C001']
    best=max(eligible,key=lambda i:(min(np.count_nonzero(masks[i]!=masks[j]) for j in chosen),cats[i]['count'],-i));chosen.append(best)
  selected=[]
  for category in ['W','stationary_nonwhite','unresolved']:
    selected.append(next(str(id) for id in conf['ids'] if byid[str(id)]['confirmation']['category']==category))
  ix=[list(conf['ids']).index(id) for id in selected];states=conf['states'][:,ix];rootdata=np.load(PROJECT/'36_Spatial_Structure_of_Morphogenetic_Eigenmodes/modes.npz');weight=rootdata['readout_w']
  import torch
  checkpoint=PROJECT/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt';sources.append(checkpoint);bias=torch.load(checkpoint,map_location='cpu',weights_only=True)['readout.bias'].item();snapshot_masks=np.unpackbits(conf['packed_masks'][:,ix],axis=-1,count=576).reshape(15,3,24,24);assert np.array_equal(states@weight+bias>0,snapshot_masks)
  confirmation_rows=[]
  for j,id0 in enumerate(conf['ids']):
    id=str(id0);r=byid[id];i=int(id[1:]);k=list(conf['times']).index(horizons[i]);same=int(np.count_nonzero(final_masks[i]!=np.unpackbits(conf['packed_masks'][k,j],count=576).reshape(24,24)));end=int(np.count_nonzero(final_masks[i]!=np.unpackbits(conf['packed_masks'][-1,j],count=576).reshape(24,24)));tail=conf['tail_metrics'][:,j];stationary=bool(np.all(tail[:,1]<=1e-10)&np.all(tail[:,4]<=1e-8));category=r['confirmation']['category'];assert stationary==(category!='unresolved');assert same==r['precision']['mask_hamming'];assert end==r['precision']['final_vs_screen_mask_hamming']
    confirmation_rows.append(dict(id=id,family=r['family'],sigma=r['sigma'],screen_category=r['screen']['category'],final_category=category,screen_horizon=int(horizons[i]),confirmation_horizon=10000,same_horizon_mask_difference=same,screen_end_vs10000_mask_difference=end,last32_RMS_max=float(tail[:,1].max()),last32_component_max=float(tail[:,4].max()),last32_mask_changes=int(tail[:,3].sum())))
  assert Counter(r['final_category'] for r in confirmation_rows)==Counter(W=8,stationary_nonwhite=7,unresolved=33)
  assert sum(r['same_horizon_mask_difference']>0 for r in confirmation_rows)==3;assert sum(r['screen_end_vs10000_mask_difference']>0 for r in confirmation_rows)==36
  assert all(r['last32_mask_changes']>0 for r in confirmation_rows if r['final_category']=='unresolved')
  stats_rows=[]
  for c in conditions:
    rr=[r for r in rows if r['condition']==c['condition']];ss=[statbyid[r['id']] for r in rr]
    stats_rows.append(dict(condition=c['condition'],family=c['family'],sigma=c['sigma'],n=c['n'],W=c['counts'].get('W',0),stationary=c['counts'].get('stationary_nonwhite',0),unresolved=c['counts'].get('unresolved',0),mean=float(np.mean([s['mean'] for s in ss])),variance=float(np.mean([s['variance'] for s in ss])),outside4=float(np.mean([s['fraction_outside4'] for s in ss])),spatial_correlation=float(np.mean([np.mean(s['spatial_neighbor_correlation']) for s in ss])),first4_correlation=float(np.mean([s['first4_mean_correlation'] for s in ss]))))
  np.savez_compressed(HERE/'figure_data.npz',times=conf['times'],selected_ids=np.array(selected),selected_indices=np.array(ix),selected_states=states,selected_masks=snapshot_masks,all_metrics=conf['metrics'],all_tail_metrics=conf['tail_metrics'],all_ids=conf['ids'],catalog_masks=masks,main_class_indices=np.array(chosen),target=rootdata['target'],screen_final_masks=final_masks,screen_horizons=horizons,screen_tail_metrics=screen_tail,readout_w=weight,readout_b=bias)
  write('conditions.json',conditions);write('catalog.json',cats);write('confirmation_rows.json',confirmation_rows);write('selected_trajectories.json',[dict(id=id,sigma=byid[id]['sigma'],family=byid[id]['family'],final_category=byid[id]['confirmation']['category'],initial_black=int(snapshot_masks[0,j].sum())) for j,id in enumerate(selected)]);write('condition_statistics.json',stats_rows);write('initial_statistics.json',statistics);write('paired_comparisons.json',read('paired_comparisons.json'))
  write('figure_selection.json',dict(trajectory_rule='first ID in archived confirmation selection per final category W, stationary_nonwhite, unresolved',selected_ids=selected,main_atlas_rule='C000; three most frequent remaining nonwhite classes; three most frequent remaining masks with1..20 black cells; three greedy farthest canonical-Hamming masks, ties by frequency then class ID; excludes white classC001',main_atlas_ids=[cats[i]['id'] for i in chosen],activity='only15 actual archived outgoing-step samples, no connecting or interpolated curves; zero/below-floor markers explicit',no_MDS_or_PCA=True))
  table('all_runs.csv',[dict(id=r['id'],family=r['family'],sigma=r['sigma'],replicate=r['replicate'],pair_key=r['pair_key'],seed=r['seed'],condition=r['condition'],screen_horizon=r['screen_horizon'],screen_category=r['screen']['category'],mask_class=r['screen']['mask_class'],initial_black=r['initial_black'],final_black=r['screen']['black'],exact_F=r['screen']['exact_F'],contains_F_with_extra=r['screen']['complete_F_with_extra']) for r in rows])
  table('all_conditions.csv',stats_rows);table('all_confirmations.csv',confirmation_rows);table('catalog_membership.csv',[dict(id=c['id'],count=c['count'],black=c['black'],representative=c['representative'],run_ids=';'.join(c['run_ids'])) for c in cats])
  source_hashes={str(p.resolve()):sha(p) for p in sources};write('provenance.json',dict(source_project=str(PROJECT),source_hashes=source_hashes,task=38,existing_data_only=True,new_simulations=0,new_training=0,data_sha256=sha(HERE/'figure_data.npz'),coordinates='a: original absolute rows/columns, no alignment; c andS17: archived translation-canonical masks rolled12,12 for display only',screen_precision='float32 GPU,1024 or4096',replay_precision='float64 CPU,10000; hardware/duration/precision differ',all_screen_counts=dict(W=218,stationary_nonwhite=800,unresolved=102)))
  print('Selected replays',selected,'atlas',[cats[i]['id'] for i in chosen]);print('Prepared all1120 screens,109 masks,48 selected replays; no dynamics evaluated.')

if __name__=='__main__':
  main()
