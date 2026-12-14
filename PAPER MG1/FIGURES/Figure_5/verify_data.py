"""Independent scientific and vector-PDF audit; no NCA evolution."""
from pathlib import Path
import hashlib,json,csv
import numpy as np
import fitz
HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'35_Fixed_Point_Verification_and_Spectral_Stability').exists())
C=PROJECT/'35_Fixed_Point_Verification_and_Spectral_Stability';B=PROJECT/'34_Localized_Excitations_and_Background_Competence'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def main():
 meta=json.loads((HERE/'provenance.json').read_text());z=np.load(HERE/'figure_data.npz')
 for name,digest in meta['sources'].items():assert sha(PROJECT/name)==digest
 assert sha(HERE/'figure_data.npz')==meta['figure_data_sha256']
 roots=np.load(C/'roots.npz');F=roots['F'];pair=np.empty((8,8))
 for i in range(8):
  for j in range(8):pair[i,j]=np.linalg.norm((F[i]-F[j]).ravel())/96
 assert np.allclose(pair,z['pair_RMS'],rtol=1e-14,atol=1e-30)
 # Full Fourier eigenvalues re-evaluated from archived symbols, not a new field simulation.
 w=np.load(C/'W_fourier.npz');eigen=np.linalg.eigvals(w['symbols'])
 for i,j in np.ndindex(24,24):assert np.max(np.min(abs(eigen[i,j,:,None]-z['W_eigenvalues'][i,j,None,:]),axis=1))<1e-12
 fv=np.load(C/'F0_dense.npz')['eigenvalues'];av=np.load(C/'F0_arnoldi128.npz')['eigenvalues'];assert len(fv)==9216 and np.max(np.min(abs(av[:,None]-fv[None,:]),axis=1))<1e-10
 assert (abs(fv)<1).all() and (abs(eigen)<1).all() and np.allclose(-1/np.log(z['rhos']),z['modal_times'])
 raw=np.load(B/'reconstruction64.npz');states=np.stack([raw[f'h_{t}'][1] for t in z['trajectory_times']]);X=states.reshape(112,9216);centered=X-X.mean(0);basis=z['pca_basis'];scores=centered@basis
 assert np.allclose(scores.reshape(14,8,2),z['pca_scores'],atol=1e-12) and np.allclose(basis.T@basis,np.eye(2),atol=1e-12)
 total=np.sum(centered**2);assert np.allclose(np.sum(scores**2,axis=0)/total,z['pca_variance'][:2],rtol=1e-12)
 residual=centered-scores@basis.T;assert np.linalg.norm(residual@basis)<1e-10
 independent=np.linalg.norm((states-F[0]).reshape(14,8,-1),axis=2)/96;assert np.allclose(independent,z['trajectory_RMS'],rtol=1e-14,atol=1e-30)
 masks=states@z['readout_w']+z['readout_b']>0;err=np.count_nonzero(masks!=z['target'],axis=(2,3));assert np.array_equal(err,z['trajectory_errors'])
 assert (err[z['trajectory_times']>=32]==0).all() and (err[z['trajectory_times']==16]>0).all()
 with (C/'nonlinear_per_trial.tsv').open(encoding='utf-8-sig') as f:table=list(csv.DictReader(f,delimiter='\t'))
 trialchecks={}
 for name,root in [('W',z['W']),('F0',z['F'])]:
  count=int(z[name+'__control']);raw=np.load(C/f'{name}_relaxation.npz');rms=raw['RMS'];inf=raw['infinity']
  assert np.allclose(np.linalg.norm((raw['initial_h']-root).reshape(count+1,-1),axis=1)/96,rms[0],atol=1e-30,rtol=1e-13)
  assert np.allclose(np.linalg.norm((raw['final_h']-root).reshape(count+1,-1),axis=1)/96,rms[-1],atol=1e-30,rtol=1e-13)
  for i in range(count):
   good=(rms[:,i]<=1e-10)&(inf[:,i]<=1e-8);windows=np.lib.stride_tricks.sliding_window_view(good,32);found=np.flatnonzero(windows.all(-1));assert len(found) and found[0]+31==raw['first_return'][i]
   r=next(r for r in table if r['root']==name and int(r['trial'])==i);assert int(r['first_sustained_return'])==raw['first_return'][i] and r['returned_at_end']=='True'
  trialchecks[name]=dict(trials=count,all_returned=True,latest_confirmation=int(raw['first_return'][:count].max()))
 assert not z['long_errors'][z['long_t']>=44].any();assert z['long_t'][-1]==100000 and z['confirmations'].max()==44
 pdfs={}
 for p in [HERE/'Fig_5.pdf']+list((HERE/'supplementary').glob('*.pdf')):
  d=fitz.open(p);page=d[0];assert len(d)==1 and not page.get_images();assert abs(page.rect.width/72*25.4-180)<.01
  for block in page.get_text('blocks'):assert block[0]>=-.5 and block[1]>=-.5 and block[2]<=page.rect.width+.5 and block[3]<=page.rect.height+.5,(p,block)
  pdfs[p.name]=dict(sha256=sha(p),vector_only=True)
 result=dict(status='passed',source_hashes_unchanged=True,original_9216_eigenvalues_each=True,Fourier_symbols_independently_verified=True,PCA_projection_and_variance_verified=True,sparse_float64_mask_timing_preserved=True,trial_checks=trialchecks,pdfs=pdfs,new_simulations=False)
 (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
