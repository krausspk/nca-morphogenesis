"""Prepare Figure6 from immutable Task37 archives; no model updates or training."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np

HERE=Path(__file__).resolve().parent

def sha(p):
  return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def table(name,rows):
  with (HERE/name).open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
  parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,default=Path.cwd());args=parser.parse_args();project=args.project.resolve();source=project/'37_Morphogenetic_Basin_Boundary'
  records=json.loads((source/'all_runs.json').read_text());roots=np.load(project/'35_Fixed_Point_Verification_and_Spectral_Stability/roots.npz');mode=np.load(project/'36_Spatial_Structure_of_Morphogenetic_Eigenmodes/modes.npz');W,F=roots['W'],roots['F'][0];weight=mode['readout_w']
  # Read the unchanged affine readout directly from the original checkpoint.
  import torch
  state=torch.load(project/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt',map_location='cpu',weights_only=True);bias=float(state['readout.bias'].item());assert np.array_equal(weight,state['readout.weight'].double().numpy().reshape(16))
  source_hashes={str(p.relative_to(project)).replace('\\','/'):sha(p) for p in [source/'all_runs.json',source/'alpha_scan.tsv',source/'refinement.tsv',source/'stationary_candidates.tsv',source/'verification.json',source/'manifest.sha256',source/'plan.json',source/'figure_data.npz',source/'robustness_attempt_00.npz',project/'35_Fixed_Point_Verification_and_Spectral_Stability/roots.npz',project/'36_Spatial_Structure_of_Morphogenetic_Eigenmodes/modes.npz',project/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt',project/'MG1_Figure6_Alternative_Morphologies_Codex.pdf']}
  final=[];masks=[];rms=[];steps=[];histories={};details=[]
  selected=['x0_06','x0_05','x1_06','x1_04']
  for r in records:
    path=source/'trajectories'/(r['id']+'.npz');source_hashes[str(path.relative_to(project)).replace('\\','/')]=sha(path);z=np.load(path);h=z['final'];packed=z['packed_masks'];metrics=z['metrics'];columns=list(z['columns']);mask=np.unpackbits(packed[-1],count=576).reshape(24,24).astype(bool)
    assert np.array_equal(h@weight+bias>0,mask),r['id'];assert np.max(abs(z['initial']-((1-r['alpha'])*W+r['alpha']*F)))==0
    assert len(metrics)==r['horizon']+1 and len(packed)==len(metrics)
    dw=np.sqrt(np.mean((h-W)**2));df=np.sqrt(np.mean((h-F)**2));assert np.isclose(dw,r['final']['rms_W'],rtol=1e-12,atol=1e-15);assert np.isclose(df,r['final']['rms_F0'],rtol=1e-12,atol=1e-15)
    st=[float(metrics[-32:,columns.index(k)].max()) for k in ['step_rms','step_inf']]
    if r['outcome']=='other_stationary_candidate':assert r['horizon']==10000 and st[0]<=1e-10 and st[1]<=1e-8
    final.append(h);masks.append(mask);rms.append([dw,df]);steps.append(st)
    details.append(dict(id=r['id'],alpha=r['alpha'],coarse=r['id'].startswith('c'),outcome=r['outcome'],horizon=r['horizon'],black_cells=int(mask.sum()),final_RMS_W=dw,final_RMS_F=df,max_last32_step_RMS=st[0],max_last32_step_component=st[1],mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest()))
    if r['id'] in selected:
      times=np.array([0,2,6,32,256,r['horizon']]);histories[r['id']+'_times']=times;histories[r['id']+'_masks']=np.unpackbits(packed[times],axis=-1,count=576).reshape(len(times),24,24);histories[r['id']+'_metrics']=metrics;histories[r['id']+'_columns']=z['columns']
  final=np.array(final);masks=np.array(masks);rms=np.array(rms);steps=np.array(steps);coarse=np.array([r['id'].startswith('c') for r in records]);alpha=np.array([r['alpha'] for r in records]);outcomes=np.array([r['outcome'] for r in records]);assert coarse.sum()==101;assert np.allclose(alpha[coarse],np.linspace(0,1,101),rtol=0,atol=1e-16)
  expected={'W':40,'F0':36,'other_stationary_candidate':25};assert {k:int(np.sum(outcomes[coarse]==k)) for k in expected}==expected
  # Binary morphology grouping and microscopic grouping are deliberately separate.
  groups=[]
  for i in np.argsort(masks.sum((1,2)),kind='stable'):
    match=next((g for g in groups if np.array_equal(masks[g[0]],masks[i])),None)
    if match is None:groups.append([int(i)])
    else:match.append(int(i))
  atlas=[];coarse_others=0
  for group in groups:
    cc=[i for i in group if coarse[i]];count=int(masks[group[0]].sum());other=all(outcomes[i]=='other_stationary_candidate' for i in group)
    if cc:
      if count==0:label='W'
      elif any(outcomes[i]=='F0' for i in group):label='F'
      else:coarse_others+=1;label=f'M{coarse_others}'
    else:label=f'R{sum(g.get("refined_only",False) for g in atlas)+1}'
    micro=[]
    for i in group:
      match=next((g for g in micro if np.sqrt(np.mean((final[i]-final[g[0]])**2))<=1e-10 and np.max(abs(final[i]-final[g[0]]))<=1e-8),None)
      if match is None:micro.append([i])
      else:match.append(i)
    if label in ['W','F']:micro=[group]  # Same verified root; finite early-stop deviations are not extra roots.
    representatives=[g[0] for g in micro];pair=np.array([[np.sqrt(np.mean((final[i]-final[j])**2)) for j in representatives] for i in representatives])
    atlas.append(dict(label=label,black_cells=count,representative=group[0],members=group,coarse_members=cc,coarse_alphas=[float(alpha[i]) for i in cc],refined_alphas=[float(alpha[i]) for i in group if not coarse[i]],refined_only=not bool(cc),micro_clusters=micro,minimum_distinct_micro_RMS=float(pair[pair>1e-10].min()) if (pair>1e-10).any() else None))
    for k,cluster in enumerate(micro):
      for i in cluster:details[i].update(morphology=label,micro_cluster=f'{label}.{k+1}')
  assert coarse_others==9;assert sorted(g['black_cells'] for g in atlas if g['coarse_members'] and g['label'] not in ['W','F'])==[7,8,9,11,12,15,16,18,19]
  replay=np.load(source/'robustness_attempt_00.npz');diff=replay['checkpoints']-replay['numpy_checkpoints'];assert np.array_equal(replay['packed_masks'],replay['numpy_packed_masks']);assert np.sqrt(np.mean(diff**2,axis=(2,3,4))).max()<1e-7
  np.savez_compressed(HERE/'figure_data.npz',alpha=alpha,coarse=coarse,outcomes=outcomes,masks=masks,final=final,final_RMS=rms,last32_step_max=steps,W=W,F=F,root_masks=np.stack([W@weight+bias>0,F@weight+bias>0]),readout_w=weight,readout_b=bias,**histories,replay_times=replay['checkpoint_times'],replay_RMS=np.sqrt(np.mean(diff**2,axis=(2,3,4))),replay_infinity=abs(diff).max((2,3,4)))
  table('all_endpoints.csv',details);table('coarse_points.csv',[r for r in details if r['coarse']]);table('refined_points.csv',[r for r in details if not r['coarse']])
  (HERE/'atlas.json').write_text(json.dumps(atlas,indent=2)+'\n',encoding='utf-8');(HERE/'provenance.json').write_text(json.dumps(dict(source_project=str(project),source_hashes=source_hashes,coarse_counts=expected,coarse_starts=101,all_starts=115,new_simulations=0,new_training=0,stationarity_criterion='maximum of outgoing step RMS<=1e-10 and maximum component<=1e-8 across final32 updates; other candidates at10000',microscopic_grouping='additional candidates: greedy fixed-order representative RMS<=1e-10 AND max<=1e-8; W/F endpoints retain their archived root class despite finite early-stop deviations; no unique-state or stability claim',coordinates='full24x24 torus; organizer0,0; all fields centered by roll12,12; u right,v up',replay_scope='two archived W/F-returning starts, independent original Torch versus NumPy; not all additional candidates',data_sha256=sha(HERE/'figure_data.npz')),indent=2)+'\n',encoding='utf-8')
  print('Prepared101 coarse +14 refined endpoints; atlas',[(g['label'],g['black_cells'],len(g['micro_clusters'])) for g in atlas])

if __name__=='__main__':
  main()
