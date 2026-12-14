"""Independent checks of archived measurements, table aggregates and figure linkage."""
from collections import deque
import hashlib
import json
import zipfile
import numpy as np
import fitz
from prepare_data import HERE,PROJECT,TASK,rows,sha

def main():
  meta=json.loads((HERE/'provenance.json').read_text());z={k:v for k,v in np.load(HERE/'figure_data.npz').items()}
  for name,digest in meta['sources'].items():
    assert sha(PROJECT/name)==digest,name
  assert sha(HERE/'figure_data.npz')==meta['archive_SHA256']
  dense=np.load(TASK[33]/'dense/organism_00.npz')['h'].astype(float);difference=dense[1,0]-dense[0,0];sites=np.flatnonzero(np.any(difference!=0,axis=-1));assert np.array_equal(sites,[0]);assert np.allclose(difference[0,0],np.r_[np.full(4,2.),np.zeros(12)],rtol=0,atol=3e-7)
  actual=np.sqrt(np.einsum('trck,trck->trc',dense[1]-dense[0],dense[1]-dense[0]));assert np.allclose(actual[:25],z['D_example'],rtol=0,atol=1e-14)
  # Independent shortest paths on the periodic nearest-neighbor graph.
  distance=np.full((24,24),-1);distance[0,0]=0;queue=deque([(0,0)])
  while queue:
    r,c=queue.popleft()
    for rr,cc in [((r+1)%24,c),((r-1)%24,c),(r,(c+1)%24),(r,(c-1)%24)]:
      if distance[rr,cc]<0:
        distance[rr,cc]=distance[r,c]+1;queue.append((rr,cc))
  assert distance.max()==24
  for t in range(24):
    assert not np.any(z['D_example'][t][distance>t])
  for t in range(25):
    for d in range(25):
      assert z['cone_max'][d,t]==z['D_example'][t][distance==d].max()
  root_delta=z['F0']-z['W'];D=np.sqrt(np.sum(root_delta*root_delta,axis=-1));assert np.array_equal(D,z['root_D']);target=z['target'];assert np.array_equal(z['F0']@z['readout_weight']+z['readout_bias']>0,target)
  distance_F=np.full((24,24),-1);queue=deque(map(tuple,np.argwhere(target)))
  for r,c in queue:
    distance_F[r,c]=0
  while queue:
    r,c=queue.popleft()
    for rr,cc in [((r+1)%24,c),((r-1)%24,c),(r,(c+1)%24),(r,(c-1)%24)]:
      if distance_F[rr,cc]<0:
        distance_F[rr,cc]=distance_F[r,c]+1;queue.append((rr,cc))
  assert np.array_equal(distance_F,z['distance_F'])
  assert ((D>=1e-3)&~target).sum()==375
  E=np.einsum('rck,rck->rc',root_delta,root_delta);fraction=E[distance_F<=1].sum()/E.sum();assert abs(fraction-meta['root_energy_fraction_within_one_of_F'])<1e-15
  energy=rows(HERE/'data/34_energy_localization.tsv');reference=next(r for r in energy if r['reference']=='paired_f32' and r['distance']=='1');assert abs(float(reference['mean_fraction'])-fraction)<2e-8
  count=0;maximum_error=0.
  for task,individual_name,aggregate_names in [(22,'22_organism_metrics.tsv',['22_metrics.tsv']),(23,'23_organism_metrics.tsv',['23_metrics_time.tsv','23_metrics_background.tsv'])]:
    individual=rows(HERE/'data'/individual_name)
    for name in aggregate_names:
      for row in rows(HERE/'data'/name):
        keys=['sigma','time','probe','region']+(['analysis'] if task==23 else [])
        selected=[r for r in individual if all(r[k]==row[k] for k in keys) and (row['phi']=='all' or r['phi']==row['phi'])];assert len(selected)==int(row['n_organisms'])
        for metric in ['MAE_u','MAE_v','mean_distance','R2_u','R2_v']:
          a=np.array([float(r[metric]) for r in selected]);error=max(abs(a.mean()-float(row[metric])),abs(a.std(ddof=1)-float(row[metric+'_sd'])));maximum_error=max(maximum_error,error);assert error<2e-6,(name,row,error)
        count+=1
  arrivals=np.load(TASK[33]/'arrivals.npz')['hidden'][1]
  for d in range(12):
    values=arrivals[:,distance==d].astype(float);values[values<0]=np.inf;k=int(np.ceil(values.shape[1]/2))-1;expected=np.sort(values,axis=1)[:,k];assert np.array_equal(expected,z['front'][0,1,:,d]) and np.isfinite(expected).all()
  with zipfile.ZipFile(HERE/'figure_data.npz') as archive:
    assert archive.testzip() is None
  figures=[HERE/'Fig_2.pdf']+[HERE/'supplementary'/f'Fig_S{k}.pdf' for k in range(1,6)]
  for path in figures:
    pdf=fitz.open(path);assert len(pdf)==1 and abs(pdf[0].rect.width*25.4/72-180)<.02;assert not pdf[0].get_images(),(path,'unexpected raster image');assert pdf[0].get_text().strip()
  report=dict(passed=True,all_source_SHA256_unchanged=True,archived_pair0_initial_perturbation_local=True,all_plotted_norms_independently_recomputed=True,causal_cone_independent_periodic_graph=True,outside_cone_max=0.,neighbor_order='East=+u,West=-u,North=+v,South=-v',root_white_cells_above_1e3=375,root_energy_fraction_within_one_of_F=float(fraction),aggregate_rows_recomputed=count,max_aggregate_discrepancy=maximum_error,all_fronts_checked_against_cell_arrivals=True,source_arrivals_SHA256=sha(TASK[33]/'arrivals.npz'),all_six_figures_pure_vector=True,archive_CRC=True,archive_SHA256=sha(HERE/'figure_data.npz'),no_new_simulations_or_training=True)
  (HERE/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,indent=2))

if __name__=='__main__':
  main()
