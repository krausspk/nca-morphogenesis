"""Complementary residual PCA of eight archived trajectories at fourteen times.
No evolution, training, per-time normalization, individual PCA or artificial offsets.
"""
from pathlib import Path
import hashlib,json,csv,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'34_Localized_Excitations_and_Background_Competence').exists())
SOURCE=PROJECT/'34_Localized_Excitations_and_Background_Competence/reconstruction64.npz'
PAPER=PROJECT.parent/'PAPER MG1'
ORIGINAL=PAPER/'FIGURES/Figure_5/figure_data.npz'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fit_pca(samples):
 center=samples.mean(0);x=samples-center;values,u=np.linalg.eigh(x@x.T);ix=np.argsort(values)[::-1];values=np.maximum(values[ix],0);u=u[:,ix];basis=x.T@u[:,:2]/np.sqrt(values[:2]);scores=x@basis
 for j in range(2):
  if basis[np.argmax(abs(basis[:,j])),j]<0:basis[:,j]*=-1;scores[:,j]*=-1
 return center,basis,scores,values/values.sum()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':11,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
def export(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(HERE/f'{name}.{ext}',dpi=300,facecolor='white')
 plt.close(fig)
def pca_plot(scores,variance,times,name,title,root=None):
 fig=plt.figure(figsize=(180/25.4,140/25.4));ax=fig.add_axes([.13,.17,.82,.65]);colors=plt.get_cmap('tab10').colors
 for k in range(8):
  ax.plot(scores[:,k,0],scores[:,k,1],'-o',color=colors[k],ms=2.5,lw=.85,alpha=.8,label=f'Run {k}')
  for t,marker,ms in [(0,'o',6),(16,'D',5),(10000,'s',4)]:
   j=list(times).index(t);ax.plot(scores[j,k,0],scores[j,k,1],marker=marker,ms=ms,mfc='white' if t==0 else colors[k],mec=colors[k],mew=1,zorder=3)
 if root is not None:
  ax.plot(*root,'*',color='black',ms=8,zorder=5);ax.annotate('F*',root,xytext=(5,-12),textcoords='offset points',color='black',fontsize=9)
 else:
  ax.axhline(0,color='#cccccc',lw=.5,zorder=0);ax.axvline(0,color='#cccccc',lw=.5,zorder=0);ax.plot(0,0,'+',c='black',ms=8,mew=1.2,zorder=5)
 ax.set(xlabel=f'{"Residual PC" if root is None else "PC"} 1 ({variance[0]*100:.2f}%)',ylabel=f'{"Residual PC" if root is None else "PC"} 2 ({variance[1]*100:.2f}%)');ax.margins(.12)
 fig.suptitle(title,fontsize=11,fontweight='bold',y=.98);fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,.94),ncol=4,frameon=False,fontsize=8)
 fig.text(.5,.045,'Open circle: t=0   |   Diamond: t=16   |   Square: t=10,000',ha='center',fontsize=8)
 if root is None:fig.text(.5,.015,'Black +: ensemble mean (zero by construction), not a fixed point',ha='center',fontsize=7.5)
 else:fig.text(.5,.015,'Same joint PCA as Fig. 5(c); colors identify runs, without offsets',ha='center',fontsize=7.5)
 export(fig,name)
def main():
 raw=np.load(SOURCE);times=np.array(sorted(int(k[2:]) for k in raw.files if k.startswith('h_')));states=np.stack([raw[f'h_{t}'][1] for t in times]);T,K=states.shape[:2];ND=int(np.prod(states.shape[2:]));assert (T,K,ND)==(14,8,9216)
 # Stable algebraic form Hk-mean(Hk): subtract a shared reference before
 # summing, and use math.fsum for the eight offsets. No rescaling is performed.
 offsets=states-states[:,0:1]
 flat=offsets.transpose(0,2,3,4,1).reshape(-1,K)
 mean_offset=np.fromiter((math.fsum(row)/K for row in flat),dtype=float,count=T*ND).reshape(T,1,24,24,16)
 residual=offsets-mean_offset;centroid=(states[:,0:1]+mean_offset)[:,0]
 V=np.array([math.fsum((r*r).ravel())/(K*ND) for r in residual]);individual=np.mean(residual**2,axis=(2,3,4))
 direct_residual=states-states.mean(1,keepdims=True);direct_V=np.mean(direct_residual**2,axis=(1,2,3,4))
 rcenter,rbasis,rscores,rvariance=fit_pca(residual.reshape(T*K,ND));rscores=rscores.reshape(T,K,2)
 original=np.load(ORIGINAL);assert np.array_equal(times,original['trajectory_times']);oscores=((states.reshape(T*K,ND)-original['pca_mean'])@original['pca_basis']).reshape(T,K,2);assert np.allclose(oscores,original['pca_scores'],atol=1e-12)
 ulp2=np.mean(np.spacing(states)**2,axis=(1,2,3,4));reference=float(ulp2[-1]);peak=int(np.argmax(V));zero_times=times[V==0].tolist()
 pca_plot(oscores,original['pca_variance'],times,'Original_PCA','Original joint PCA: shared development dominates',original['pca_F'])
 pca_plot(rscores,rvariance,times,'Residual_PCA','Joint residual PCA: deviations from the time-dependent mean')
 fig,ax=plt.subplots(figsize=(180/25.4,125/25.4),constrained_layout=True);valid=V>0
 ax.plot(times[valid],V[valid],':',c='#24658b',lw=.8,alpha=.7,label='Guide between stored checkpoints');ax.scatter(times[valid],V[valid],s=26,c='#24658b',zorder=3,label='V(t): eight runs, no Bessel correction');ax.axhline(reference,c='#777777',ls='--',lw=.8,label='One-ULP² scale of late stored states (reference)')
 ax.annotate(f'Largest stored V at t={times[peak]}\n{V[peak]/V[0]:.3f} × V(0)',(times[peak],V[peak]),xytext=(45,5),textcoords='offset points',fontsize=8,arrowprops=dict(arrowstyle='-',color='#24658b',lw=.7))
 ax.set(xscale='symlog',yscale='log',xlabel='Time t (updates)',ylabel='V(t): mean squared component residual',title='Microscopic individuality about the ensemble mean',xlim=(-.15,14000),ylim=(min(V[valid].min(),reference)*.12,V.max()*100))
 ax.set_xticks([0,1,10,100,1000,10000]);ax.set_xticklabels(['0','1','10','100','1000','10000']);ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator());ax.legend(frameon=False,fontsize=7.5,loc='lower left',bbox_to_anchor=(.01,.06));ax.grid(axis='y',alpha=.12)
 if zero_times:ax.plot(zero_times,np.zeros(len(zero_times)),'v',color='#24658b',transform=ax.get_xaxis_transform(),clip_on=False)
 export(fig,'Individuality_V')
 np.savez_compressed(HERE/'residual_analysis.npz',times=times,centroid=centroid,residual=residual,residual_pca_mean=rcenter,residual_pca_basis=rbasis,residual_scores=rscores,residual_variance_ratio=rvariance,original_scores=oscores,original_variance_ratio=original['pca_variance'],V=V,V_per_run=individual,direct_float64_V=direct_V,ulp_squared_scale=ulp2)
 with (HERE/'individuality.tsv').open('w',encoding='utf-8',newline='') as f:
  writer=csv.writer(f,delimiter='\t');writer.writerow(['t','K','N','D','V_stable','sqrt_V','V_naive_float64_center','one_ULP_squared_scale','ratio_V_to_V0']);writer.writerows([int(t),K,576,16,float(v),float(np.sqrt(v)),float(vd),float(u),float(v/V[0])] for t,v,vd,u in zip(times,V,direct_V,ulp2))
 residual_total=float(np.sum(residual**2));original_axis_fraction=float(np.sum((residual.reshape(T*K,ND)@original['pca_basis'])**2)/residual_total);within_fraction=float(residual_total/np.sum((states.reshape(T*K,ND)-original['pca_mean'])**2))
 summary=dict(original_axes_fraction_of_residual_variance=original_axis_fraction,individual_fraction_of_total_state_variation=within_fraction,trajectories=K,checkpoints=T,times=times.tolist(),normalization='V=sum_k ||Hk-mean_kHk||^2/(8*576*16); population ensemble dispersion, no Bessel correction',residual_centering='common per-time reference followed by math.fsum of eight offsets; float64 residuals; algebraically Hk-meanH, no rescaling',PCA_weighting='one common PCA over112 residual vectors, equal weight per organism and per archived time; global feature centering only, no standardization',residual_variance_ratio=rvariance[:2].tolist(),original_variance_ratio=original['pca_variance'][:2].tolist(),V0=float(V[0]),largest_recorded_V=float(V[peak]),largest_recorded_V_time=int(times[peak]),growth_ratio=float(V[peak]/V[0]),V1024=float(V[list(times).index(1024)]),V10000=float(V[-1]),sqrt_V10000=float(np.sqrt(V[-1])),late_ULP_squared_reference=reference,exact_zero_times=zero_times,precision_interpretation='late inter-run differences are on the float64 roundoff scale; ULP line is a representation-resolution reference, not an error bound or certified noise floor',recommendation='Keep original PCA in main Fig5(c); it shows shared development and convergence. Residual PCA plus V(t) complement it in supplement; two residual PCs capture only about21% of residual variance.',document_note='Brief says14 trajectories; archive has8 trajectories at14 times. Use K8, not14. Original manuscript and Figure5 remain unchanged.',sources={str(SOURCE.relative_to(PROJECT)):sha(SOURCE),'PAPER MG1/FIGURES/Figure_5/figure_data.npz':sha(ORIGINAL)},new_simulations=False)
 (HERE/'results.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
 pdfs=[HERE/f'{name}.pdf' for name in ['Original_PCA','Residual_PCA','Individuality_V']];files=pdfs+[p.with_suffix(ext) for p in pdfs for ext in ['.svg','.png']];(HERE/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in files},indent=2)+'\n')
if __name__=='__main__':main()
