"""Independent pairwise-dispersion and PCA audit of the residual study."""
from pathlib import Path
import json,hashlib,math
import numpy as np
import fitz
HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'34_Localized_Excitations_and_Background_Competence').exists())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 meta=json.loads((HERE/'results.json').read_text());raw=np.load(PROJECT/'34_Localized_Excitations_and_Background_Competence/reconstruction64.npz');z=np.load(HERE/'residual_analysis.npz');h=np.stack([raw[f'h_{t}'][1] for t in z['times']]);T,K=h.shape[:2];assert (T,K)==(14,8)
 for name,digest in meta['sources'].items():
  path=PROJECT.parent/name if name.startswith('PAPER MG1/') else PROJECT/name
  assert sha(path)==digest
 for name,digest in json.loads((HERE/'unchanged_assets.json').read_text()).items():assert sha(Path(name))==digest
 pair=[]
 for field in h:
  terms=[]
  for i in range(K):
   for j in range(i+1,K):
    d=field[i]-field[j];terms.append(math.fsum((d*d).ravel()))
  pair.append(math.fsum(terms)/(K*K*9216))
 assert np.allclose(pair,z['V'],rtol=2e-14,atol=0)
 r=z['residual'];assert np.max(abs(r.mean(1)))<=16*np.finfo(float).eps*np.max(abs(r))
 x=r.reshape(112,9216)-z['residual_pca_mean'];basis=z['residual_pca_basis'];scores=x@basis
 assert np.allclose(basis.T@basis,np.eye(2),atol=1e-12) and np.allclose(scores,z['residual_scores'].reshape(112,2),atol=1e-13)
 assert np.allclose(np.sum(scores*scores,axis=0)/np.sum(x*x),z['residual_variance_ratio'][:2],rtol=1e-12)
 original=np.load(PROJECT.parent/'PAPER MG1/FIGURES/Figure_5/figure_data.npz');assert np.allclose(z['original_scores'],original['pca_scores'],atol=1e-12)
 assert np.argmax(z['V'])==5 and z['times'][5]==16 and np.all(np.diff(z['V'][5:])<0) and np.all(z['V']>0)
 pdfs={}
 for name in ['Original_PCA','Residual_PCA','Individuality_V']:
  p=HERE/(name+'.pdf');d=fitz.open(p);assert len(d)==1 and not d[0].get_images();assert abs(d[0].rect.width/72*25.4-180)<.01
  for b in d[0].get_text('blocks'):assert b[0]>=-.5 and b[1]>=-.5 and b[2]<=d[0].rect.width+.5 and b[3]<=d[0].rect.height+.5,(name,b)
  pdfs[name]=dict(sha256=sha(p),vector_only=True)
 report=dict(status='passed',K=K,T=T,pairwise_variance_identity_verified=True,global_residual_PCA_verified=True,original_PCA_preserved=True,manuscript_assets_unchanged=True,exact_zeros=0,pdfs=pdfs,new_simulations=False)
 (HERE/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
