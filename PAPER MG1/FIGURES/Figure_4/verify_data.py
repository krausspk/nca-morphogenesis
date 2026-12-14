"""Independent archived-mask, outcome, energy and manuscript-asset audit."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import fitz
HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'34_Localized_Excitations_and_Background_Competence').exists())
B=PROJECT/'34_Localized_Excitations_and_Background_Competence';A=PROJECT/'33_Seedless_Background_and_Seed_Propagation'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(2**20),b''):h.update(block)
 return h.hexdigest()
def main():
 meta=json.loads((HERE/'provenance.json').read_text());z=np.load(HERE/'figure_data.npz');checks={}
 for name,digest in meta['sources'].items():assert sha(PROJECT/name)==digest
 assert sha(HERE/'figure_data.npz')==meta['figure_data_sha256']
 with (B/'per_run_outcomes.tsv').open(encoding='utf-8-sig') as f:outcomes=list(csv.DictReader(f,delimiter='\t'))

 target=np.load(B/'reference.npz')['target'];total_masks=0
 for name,r in meta['cohorts'].items():
  with np.load(B/'cohorts'/(name+'.npz')) as raw:
   energy=raw['energy'];errors=raw['errors'];horizon=raw['horizon'];ids=raw['ids'];packed=raw['packed_masks'];valid=np.arange(len(errors))[:,None]<=horizon[None,:]
   assert np.array_equal(energy,z[name+'__energy'],equal_nan=True) and np.array_equal(errors,z[name+'__errors'])
   # Audit all valid visible masks against reported whole-grid Hamming errors.
   for t0 in range(0,len(errors),128):
    t1=min(t0+128,len(errors));masks=np.unpackbits(packed[t0:t1],axis=-1,bitorder='big').reshape(t1-t0,2,len(ids),24,24).astype(bool)
    e=np.count_nonzero(masks[:,1]!=target,axis=(2,3));v=valid[t0:t1];assert np.array_equal(e[v],errors[t0:t1][v]);total_masks+=int(v.sum())
    control=masks[:,0].sum((2,3));assert np.array_equal(control[v],raw['control_black'][t0:t1][v])
   for i,end in enumerate(horizon):
    times=np.flatnonzero(errors[:end+1,i]==0);first=int(times[0]) if len(times) else -1;assert first==raw['first_correct'][i]==z[name+'__first'][i]
    row=next(r for r in outcomes if r['cohort']==name and int(r['organism'])==int(ids[i]));assert first==int(row['first_correct'] or -1) and int(end)==int(row['horizon']) and int(errors[end,i])==int(row['final_hamming'])
    count=0;confirmation=-1
    for t,err in enumerate(errors[:end+1,i]):
     count=count+1 if err==0 else 0
     if count==16:confirmation=t;break
    assert confirmation==raw['confirmation'][i]==int(row['confirmation_complete'] or -1)
   assert np.all(np.isnan(energy[~valid])) and np.all(errors[~valid]==-1)
   for t,h in [(0,raw['h_start']),(1024,raw['h_1024'])]:
    d=h[1].astype(float)-h[0].astype(float);independent=np.einsum('nijk,nijk->n',d,d);assert np.allclose(independent,energy[t],rtol=1e-12,atol=1e-25)
   if name.startswith('age') and name.endswith('add_f32'):
    k=int(((raw['first_correct']>=0)&(raw['first_correct']<=1024)).sum());assert k==r['success_by1024']
   checks[name]=dict(n=len(ids),horizons=sorted(set(horizon.tolist())),all_masks_and_outcomes_passed=True)
 # Check every displayed frame against original ID0 masks, including transient pixels.
 for age in [0,16]:
  with np.load(B/'cohorts'/f'age{age}_add_f32.npz') as raw:
   masks=raw['packed_masks'];expected=np.stack([np.unpackbits(masks[0,0,0]).reshape(24,24)]+[np.unpackbits(masks[t,1,0]).reshape(24,24) for t in [0,10,40]])
   assert np.array_equal(expected,z[f'age{age}_add_f32__frames'])
 # Cross-check the nonlinear order of operations for the maturation statistic.
 with np.load(A/'summaries.npz') as raw:
  independent=np.sqrt(np.einsum('tni,tni->tn',raw['mu'][:,0],raw['mu'][:,0]));assert np.allclose(independent,z['maturation_norm'],rtol=1e-15)
  assert len(raw['t'])==523 and np.array_equal(raw['t'][:513],np.arange(513))
 with np.load(A/'precision64_dense.npz') as raw:
  d=raw['h'][1]-raw['h'][0];assert np.allclose((d*d).reshape(4,129,-1).sum(2).T,z['early64_energy'],rtol=1e-14)
 for k in ['age512_add_f32','age10000_add_f32','age512_replace_f32','age10000_replace_f32']:assert np.array_equal(z[k+'__horizon'],[10000]*8+[1024]*56)
 assert np.array_equal(z['competence_counts'],[64,64]+[0]*8)
 # Independent binomial score-interval formula.
 for j,k in enumerate(z['competence_counts']):
  n=64;c=1.959963984540054**2;low=(2*k+c-np.sqrt(c*(c+4*k*(1-k/n))))/(2*(n+c));high=(2*k+c+np.sqrt(c*(c+4*k*(1-k/n))))/(2*(n+c));assert np.allclose(z['competence_ci'][j],[low,high],atol=1e-15)
 pdfchecks={}
 for p in [HERE/'Fig_4.pdf']+list((HERE/'supplementary').glob('*.pdf')):
  doc=fitz.open(p);assert len(doc)==1 and not doc[0].get_images();assert abs(doc[0].rect.width/72*25.4-180)<.01
  # Reject clipped text at the page edges.
  for b in doc[0].get_text('blocks'):
   assert b[0]>=-.5 and b[1]>=-.5 and b[2]<=doc[0].rect.width+.5 and b[3]<=doc[0].rect.height+.5,(p,b)
  pdfchecks[p.name]=dict(sha256=sha(p),vector_only=True,width_mm=180)
 result=dict(status='passed',cohorts=checks,intervention_masks_checked=total_masks,source_hashes_unchanged=True,padding_excluded=True,nonlinear_maturation_statistic_verified=True,Wilson_intervals_verified=True,pdfs=pdfchecks,no_simulations_performed=True)
 (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print('All checks passed;',total_masks,'valid intervention masks audited.')
if __name__=='__main__':main()
