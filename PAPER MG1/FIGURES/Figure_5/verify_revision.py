"""Audit seven-panel integration and archived residual statistics."""
from pathlib import Path
import json,hashlib,math
import numpy as np
import fitz
HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'34_Localized_Excitations_and_Background_Competence').exists())
def main():
 z=np.load(HERE/'figure_data.npz');r=np.load(HERE/'Residual_PCA/residual_analysis.npz');assert np.array_equal(z['trajectory_times'],r['times']);assert np.allclose(z['pca_scores'],r['original_scores'],atol=1e-12)
 raw=np.load(PROJECT/'34_Localized_Excitations_and_Background_Competence/reconstruction64.npz');h=np.stack([raw[f'h_{t}'][1] for t in r['times']]);variances=[]
 for field in h:
  terms=[]
  for i in range(8):
   for j in range(i+1,8):
    d=field[i]-field[j];terms.append(math.fsum((d*d).ravel()))
  variances.append(math.fsum(terms)/(64*9216))
 assert np.allclose(variances,r['V'],rtol=2e-14,atol=0)
 x=r['residual'].reshape(112,9216)-r['residual_pca_mean'];score=x@r['residual_pca_basis'];assert np.allclose(score.reshape(14,8,2),r['residual_scores'],atol=1e-12)
 assert np.allclose((score*score).sum(0)/(x*x).sum(),r['residual_variance_ratio'][:2],rtol=1e-12)
 assert r['times'][np.argmax(r['V'])]==16 and np.isclose(r['V'].max()/r['V'][0],1.808121532274941)
 pdf=fitz.open(HERE/'Fig_5.pdf');assert len(pdf)==1 and not pdf[0].get_images();text=pdf[0].get_text()
 for label in 'abcdefg':assert text.count('('+label+')')==1
 assert abs(pdf[0].rect.width/72*25.4-180)<.01 and abs(pdf[0].rect.height/72*25.4-232)<.01
 for block in pdf[0].get_text('blocks'):assert block[0]>=-.5 and block[1]>=-.5 and block[2]<=pdf[0].rect.width+.5 and block[3]<=pdf[0].rect.height+.5
 documents=HERE/'latex_preview' if (HERE/'latex_preview/main.tex').exists() else PROJECT.parent/'PAPER MG1/LATEX'
 source=documents/'main.tex';s=source.read_text(encoding='utf-8');assert s.count('\\label{fig:morphogenetic_attractors}')==1 and '\\captionof*{figure}' in s
 sup=(documents/'suplemental.tex').read_text(encoding='utf-8');assert 'main Figure~5(g)' in sup and 'main Figure~5(e)' not in sup
 out=dict(status='passed',panels=7,archived_trajectories=8,checkpoints=14,unchanged_original_PCA=True,residual_statistics_verified=True,pairwise_dispersion_identity_verified=True,vector_pdf=True,width_mm=180,height_mm=232,supplement_reference='Figure5(g)',new_simulations=False)
 (HERE/'revision_verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
