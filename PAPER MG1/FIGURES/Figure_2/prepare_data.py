"""Assemble original archived measurements for Figure2; no rollout or fitting."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'33_Seedless_Background_and_Seed_Propagation').exists())
TASK={k:next(PROJECT.glob(str(k)+'_*')) for k in [20,22,23,33,34,35]}

def sha(p):
  h=hashlib.sha256()
  with p.open('rb') as f:
    for b in iter(lambda:f.read(2**20),b''):
      h.update(b)
  return h.hexdigest()

def rows(path):
  with path.open(encoding='utf-8-sig') as f:
    return list(csv.DictReader(f,delimiter='\t'))

def main():
  (HERE/'data').mkdir(exist_ok=True);sources={}
  def record(p):
    sources[str(p.relative_to(PROJECT))]=sha(p)
  def load(task,name):
    p=TASK[task]/name;record(p);return {k:v for k,v in np.load(p).items()}
  def copy(task,name):
    p=TASK[task]/name;record(p);shutil.copy2(p,HERE/'data'/f'{task}_{name}')
  for task,names in {22:['metrics.tsv','organism_metrics.tsv','README.md','verification.json'],23:['metrics_time.tsv','metrics_background.tsv','metrics_radius.tsv','metrics_cross_time.tsv','metrics_spatial.tsv','organism_metrics.tsv','radius_organism_metrics.tsv','cross_time.tsv','README.md','verification.json'],33:['first_neighbor_responses.tsv','organism_results.tsv','causal_cone.json','summary.json','verification.json'],34:['energy_localization.tsv','spatial_profiles.tsv','directional_profiles.tsv','decay_primary.json','decay_uncertainty.json','white_thresholds.tsv','summary.json','verification.json'],35:['verification.json']}.items():
    for name in names:
      copy(task,name)
  dense=load(33,'dense/organism_00.npz');h=dense['h'].astype(np.float64);D=np.linalg.norm(h[1]-h[0],axis=-1)
  maps=load(33,'influence_maps.npz');summary=load(33,'summaries.npz');arrival=load(33,'arrival_summary.npz');roots=load(35,'roots.npz');target=load(35,'target.npz')['target'].astype(bool);spatial=load(23,'spatial_error_maps.npz');localization=load(34,'localization_maps.npz');geo=load(34,'geometry.npz')
  assert np.allclose(D,maps['dense_D'][0],rtol=8e-8,atol=1e-7)
  r,c=np.indices((24,24));distance=np.minimum(r,24-r)+np.minimum(c,24-c)
  assert np.array_equal(distance,arrival['distance'])
  outside=max(float(D[t][distance>t].max()) for t in range(24));assert outside==0.
  cone=np.array([[D[t][distance==d].max() for t in range(25)] for d in range(25)])
  responses=np.linalg.norm(summary['first_neighbor_vectors'],axis=-1)
  neighbor_rows=rows(TASK[33]/'first_neighbor_responses.tsv')
  assert np.allclose(responses,np.array([[float(r[k]) for k in ['plus_u','minus_u','plus_v','minus_v']] for r in neighbor_rows]),rtol=0,atol=1e-12)
  assert np.allclose(responses[0],[D[1,0,1],D[1,0,23],D[1,23,0],D[1,1,0]],rtol=0,atol=1e-12)
  checkpoint=TASK[20]/'runs/R1/best.pt';record(checkpoint)
  assert sha(checkpoint)=='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
  weights=torch.load(checkpoint,map_location='cpu',weights_only=True);w=weights['readout.weight'].double().numpy().reshape(16);b=float(weights['readout.bias'][0]);F=roots['F'][0];W=roots['W'];root_D=np.linalg.norm(F-W,axis=-1)
  assert np.array_equal(F@w+b>0,target) and not (W@w+b>0).any() and target.sum()==20
  distF=np.full((24,24),100)
  for rr,cc in np.argwhere(target):
    a=abs(r-rr);bb=abs(c-cc);distF=np.minimum(distF,np.minimum(a,24-a)+np.minimum(bb,24-bb))
  assert np.array_equal(distF,geo['F_manhattan'])
  hidden=int(((root_D>=1e-3)&~target).sum());fraction=float((root_D[distF<=1]**2).sum()/(root_D**2).sum());assert hidden==375 and abs(fraction-.9578760088965388)<1e-12
  # Recompute all plotted spatial errors from the stored predictions, no probe fit.
  pp=load(23,'predictions.npz');pred_checks=0
  for sigma in [0,10]:
    uv=spatial[f's{sigma}_true_uv'];assert np.array_equal(uv[0,0],[-6,-6]) and np.array_equal(uv[-1,-1],[6,6])
    for t in [8,16,24,32,48,128]:
      prediction=pp[f's{sigma}_t{t}_MLP'];error=np.linalg.norm(prediction-uv.reshape(169,2),axis=-1)
      assert np.allclose(error.mean(0).reshape(13,13),spatial[f's{sigma}_t{t}_MLP_mean_error'],rtol=2e-7,atol=1e-6);pred_checks+=1
  # Preserve all source tables, but the compact NPZ contains only figure inputs.
  arrays=dict(times_A=np.array([0,1,2,5,10,20]),D_example=D[:25],cone_max=cone,neighbor_responses=responses,F0=F,W=W,target=target,root_D=root_D,distance_F=distF,cohort_D=maps['dense_D'][:,:49],summary_t=summary['t'][:129],ray_D=summary['ray_D'][:129],whole_L2=summary['paired_whole_L2'][:129],binary_mismatch_count=summary['binary_mismatch_count'][:129],front=arrival['front'],readout_weight=w,readout_bias=np.array(b))
  arrays.update({'spatial_'+k:v for k,v in spatial.items()});arrays.update({'localization_'+k:v for k,v in localization.items()});arrays.update({'geometry_'+k:v for k,v in geo.items()})
  np.savez_compressed(HERE/'figure_data.npz',**arrays)
  stats=dict(illustrative_pair=0,independent_pairs=64,initial_sigma_h=.05,theta=0,units='cellwise16D Euclidean norm, not component RMS',first_neighbors_order=['East','West','North','South'],first_neighbors_mean=responses.mean(0).tolist(),first_neighbors_SD=responses.std(0,ddof=1).tolist(),outside_cone_exact_max=outside,root_white_count=556,root_white_hidden_count_eta1e3=hidden,root_energy_fraction_within_one_of_F=fraction,root_D_range=[float(root_D.min()),float(root_D.max())],root_reference='Task35 exact stored F[0],W',archive_SHA256=sha(HERE/'figure_data.npz'),spatial_prediction_checks=pred_checks,sources=sources)
  (HERE/'provenance.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf-8')
  print(json.dumps({k:v for k,v in stats.items() if k!='sources'},indent=2))

if __name__=='__main__':
  main()
