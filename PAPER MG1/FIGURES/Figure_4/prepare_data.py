"""Read archived Tasks33/34; derive Fig4 and supplementary controls, no simulation."""
from pathlib import Path
import hashlib,json,csv,shutil
import numpy as np
HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'34_Localized_Excitations_and_Background_Competence').exists())
A=PROJECT/'33_Seedless_Background_and_Seed_Propagation';B=PROJECT/'34_Localized_Excitations_and_Background_Competence'
AGES=[0,1,4,16,32,64,128,256,512,10000]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def wilson(k,n):
 z=1.959963984540054;p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return [max(0,c-h),min(1,c+h)]
def main():
 (HERE/'data').mkdir(exist_ok=True);sources={};arrays={};records=json.loads((B/'cohort_records.json').read_text());meta={}
 def record(p):sources[str(p.relative_to(PROJECT)).replace('\\','/')]=sha(p)
 for base,names in [(A,['README.md','plan.json','summary.json','verification.json','background_cohort_time.tsv']),(B,['README.md','plan.json','root.json','conditions.json','cohort_records.json','per_run_outcomes.tsv','verification.json'])]:
  for name in names:
   record(base/name);shutil.copy2(base/name,HERE/'data'/f'{"task33" if base==A else "task34"}_{name}')
 checkpoint=PROJECT/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt';record(checkpoint);assert sha(checkpoint)=='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
 names=[f'age{t}_add_f32' for t in AGES]+['age512_replace_f32','age10000_replace_f32']+[f'age{t}_{p}_f64' for t in [512,10000] for p in ['add','replace']]+[f'dose{x}_age10000_f32' for x in ['0.5','1','3','4']]+[f'noise{x}_age10000_f32' for x in ['0.01','0.05']]+['uniform_root_add_f64','uniform_root_replace_f64']
 for name in names:
  path=B/'cohorts'/(name+'.npz');record(path);r=next(r for r in records if r['name']==name)
  with np.load(path) as z:
   horizon=z['horizon'];n=len(horizon);energy=z['energy'];errors=z['errors'];valid=np.arange(len(errors))[:,None]<=horizon[None,:]
   assert np.all(np.isfinite(energy[valid])) and np.all(np.isnan(energy[~valid])) and np.all(errors[~valid]==-1)
   assert np.array_equal(z['ids'],r['ids']) and np.array_equal(horizon,r['horizons'])
   first=np.array([np.flatnonzero(errors[:end+1,i]==0)[0] if np.any(errors[:end+1,i]==0) else -1 for i,end in enumerate(horizon)])
   assert np.array_equal(first,z['first_correct']) and np.array_equal(first,r['first_correct'])
   success=int(((first>=0)&(first<=1024)).sum());assert success==r['success_by1024']
   start=z['h_start'].astype(float);delta=start[1]-start[0];calc=np.square(delta).sum((1,2,3));assert np.allclose(calc,energy[0],rtol=1e-13,atol=1e-20)
   outside=delta.copy();outside[:,0,0]=0;assert not outside.any()
   if r['protocol']=='add':assert np.allclose(delta[:,0,0,:4],r['amplitude'],atol=3e-7) and not delta[:,0,0,4:].any()
   for t,h in zip(z['early_times'],z['early_h']):
    assert np.allclose(np.square(h[1].astype(float)-h[0].astype(float)).sum((1,2,3)),energy[t,:h.shape[1]],rtol=1e-12,atol=1e-25)
   for key,value in [('energy',energy),('errors',errors),('horizon',horizon),('first',first),('ids',z['ids']),('residual',z['residual_component_RMS'])]:arrays[name+'__'+key]=value
   meta[name]=dict(n=n,success_by1024=success,Wilson95=wilson(success,n) if r['cohort']!='deterministic uniform controls' else None,protocol=r['protocol'],amplitude=r['amplitude'],precision=r['dtype'],cohort=r['cohort'],horizon_counts={str(t):int((horizon==t).sum()) for t in sorted(set(horizon.tolist()))})
   if name in ['age0_add_f32','age16_add_f32']:
    # Before pulse = identical time in the control arm at tau=0; no edited masks.
    masks=z['packed_masks'];frames=np.stack([np.unpackbits(masks[0,0,0]).reshape(24,24)]+[np.unpackbits(masks[t,1,0]).reshape(24,24) for t in [0,10,40]])
    arrays[name+'__frames']=frames
    assert not frames[0].any() and not frames[1].any()
    for branch in [0,1]:
     hh=z['h_start'][branch,0]
     # Record the actual starting field for independent pairing checks.
     arrays[name+f'__start_{branch}']=hh
 with np.load(A/'dense/organism_00.npz') as z:
  for age in [0,16]:assert np.array_equal(arrays[f'age{age}_add_f32__start_0'],z['h'][0,age])
 record(A/'dense/organism_00.npz')
 with np.load(A/'summaries.npz') as z:
  arrays['maturation_t']=z['t'];arrays['maturation_norm']=np.linalg.norm(z['mu'][:,0],axis=-1);assert len(z['t'])==523 and np.array_equal(z['t'][:513],np.arange(513))
 record(A/'summaries.npz')
 with np.load(B/'reference.npz') as z:arrays['root']=z['root'];arrays['target']=z['target'];arrays['hstar']=z['hstar']
 record(B/'reference.npz')
 with np.load(A/'precision64_dense.npz') as z:
  d=z['h'][1]-z['h'][0];arrays['early64_energy']=np.square(d).sum((2,3,4)).T;arrays['early64_t']=z['t'];arrays['early64_ids']=z['organism_ids'];assert np.allclose(arrays['early64_energy'][0],16,atol=1e-13)
 record(A/'precision64_dense.npz')
 arrays['ages']=np.array(AGES);arrays['competence_counts']=np.array([meta[f'age{t}_add_f32']['success_by1024'] for t in AGES]);arrays['competence_ci']=np.array([wilson(k,64) for k in arrays['competence_counts']]);assert np.array_equal(arrays['competence_counts'],[64,64]+[0]*8)
 np.savez_compressed(HERE/'figure_data.npz',**arrays)
 out=dict(sources=sources,cohorts=meta,figure_data_sha256=sha(HERE/'figure_data.npz'),selection='Prespecified original ID0 for snapshots; existing first4/first8 precision-control IDs; no outcome selection',main_D='float64: early T0 n4 t0..128 from Task33, late T10000 n8 tau0..1024 from Task34; late full tail in S10',maturation='norm of spatial16D mean per organism, then ensemble mean; all523 archived samples: every update0..512, sparse checkpoints thereafter',new_simulations=False,packed_bitorder='big',T_definition='tissue age before pulse',tau_definition='time after pulse; zero immediately after intervention',success='first exact576-cell F by tau1024; confirmation16 consecutive exact masks retained separately',padding='after individual horizon unobserved: errors-1, energyNaN; never treat padded masks as white')
 (HERE/'provenance.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print('Prepared',len(names),'archived conditions and full recorded maturation series.')
if __name__=='__main__':main()
