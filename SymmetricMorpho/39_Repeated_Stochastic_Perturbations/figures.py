"""Restyle archived measurements only; no simulation in this script."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from common import *

BLUE='#24658b';ORANGE='#d67a22'
OUT=ROOT/'paper_figures'

def export(fig,name):
  for ext in ['pdf','svg','png']:
    fig.savefig(OUT/f'{name}.{ext}',dpi=360,facecolor='white')
  plt.close(fig)

def main():
  assert (ROOT/'project_complete.json').exists()
  OUT.mkdir(exist_ok=True)
  plt.rcParams.update({'font.size':7,'axes.labelsize':7,'axes.titlesize':8,'xtick.labelsize':6,'ytick.labelsize':6,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':.65})
  plt.rcParams['path.simplify']=False
  sel=json.loads((ROOT/'replay_selection.json').read_text());fit=np.load(ROOT/'pca_fit.npz');meta=json.loads((ROOT/'pca_fit.json').read_text());chosen=sel['chosen'];N=len(chosen)
  display_end=max(r['horizon'] for r in chosen)
  height=N*72+6
  fig=plt.figure(figsize=(180/25.4,height/25.4))
  rect=lambda x,y,w,h:[x/180,y/height,w/180,h/height]
  linkage=[]
  for k,r in enumerate(chosen):
    id=r['id'];z=np.load(ROOT/f'selected/{id}_projection.npz');snap=np.load(ROOT/f'selected/{id}_fields.npz');end=r['horizon'];t=np.arange(end+1);pulse=z['pulse'];xy=z['global_xy'];frames=snap['snapshot_indices'];top=height-3-k*72
    fig.text(8/180,(top-2)/height,f'({chr(97+k)}) {r["role"].capitalize()}    P={r["P"]:g}, σ={r["sigma"]:g}',fontsize=8,va='top')
    ax=fig.add_axes(rect(12,top-44,40,34));ax.plot(xy[:DRIVE+1,0],xy[:DRIVE+1,1],color=BLUE,alpha=.75);ax.plot(xy[DRIVE:,0],xy[DRIVE:,1],color='#777777',alpha=.8)
    # Every line segment is a measured instantaneous pulse displacement.
    from matplotlib.collections import LineCollection
    if len(pulse):
      pre=xy[pulse[:,0].astype(int)];post=pulse[:,7:9];ax.add_collection(LineCollection(np.stack((pre,post),axis=1),colors=ORANGE,linewidths=.35,alpha=.6))
    ax.scatter(0,0,marker='*',s=25,c='black',zorder=5);wp=fit['reference_global'][1];ax.scatter(*xy[-1],marker='o',s=12,facecolors='none',edgecolors=BLUE,zorder=6);ax.scatter(*xy[DRIVE],marker='x',s=15,c='black',zorder=6)
    bounds=np.vstack((xy,pulse[:,7:9],np.zeros((1,2))));lo=bounds.min(0);hi=bounds.max(0);pad=np.maximum((hi-lo)*.1,.02);ax.set(xlim=(lo[0]-pad[0],hi[0]+pad[0]),ylim=(lo[1]-pad[1],hi[1]+pad[1]),xlabel='PC1 (zoom)',ylabel='PC2 (zoom)');ax.tick_params(pad=1);ax.xaxis.labelpad=1;ax.yaxis.labelpad=1
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4))
    inset=ax.inset_axes([.02,.02 if r['role']=='nonreturn' else .67,.30,.30]);inset.plot(xy[:,0],xy[:,1],c=BLUE,lw=.35);inset.scatter(0,0,marker='*',s=12,c='black');inset.scatter(*wp,marker='s',s=7,c='#888888');inset.text(*wp,' W',fontsize=4,va='center');inset.set_xticks([]);inset.set_yticks([]);inset.set_title('F0 / W overview',fontsize=4,pad=1)
    ax=fig.add_axes(rect(69,top-24,106,14));ax.plot(t,np.maximum(z['floats'][:,0],1e-13),c=BLUE,label='Ordinary state')
    if len(pulse):
      ax.scatter(pulse[:,0],np.maximum(pulse[:,3],1e-13),s=2,c=ORANGE,alpha=.65,label='Instantaneous H⁺',rasterized=True)
    ax.set(yscale='log',ylabel='RMS to F0',xlim=(0,display_end),ylim=(5e-14,max(1.,float(z['floats'][:,0].max()),float(pulse[:,3].max()))*3));ax.axvline(DRIVE,c='black',ls='--',lw=.7);ax.tick_params(labelbottom=False);ax.text(1,1.04,'RMS floor: 10⁻¹³',transform=ax.transAxes,ha='right',va='bottom',fontsize=5)
    if k==0:
      ax.legend(loc='lower right',fontsize=5,frameon=False,ncol=2)
    ax=fig.add_axes(rect(69,top-44,106,12));ax.plot(t,z['integers'][:,0],c='black',lw=.6)
    if len(pulse):
      ax.scatter(pulse[:,0],pulse[:,4],s=2,c=ORANGE,alpha=.65,rasterized=True)
    ax.axvline(DRIVE,c='black',ls='--',lw=.7);ax.set(xlim=(0,display_end),ylabel='Error / pixels',xlabel='Global update t');ax.set_ylim(-.5,max(2,int(z['integers'][:,0].max()),r['pulse_max_D'])*1.12)
    ax.text(DRIVE+.01*display_end,1.04,'Drive off',transform=ax.get_xaxis_transform(),fontsize=5,va='bottom');ax.tick_params(pad=1);ax.xaxis.labelpad=1
    # One fixed torus cut for every image. Tick labels retain absolute indices.
    weight=model_readout();count=len(frames)
    for q,idx in enumerate(frames):
      a=fig.add_axes(rect(7+23*q,top-69,16,16));mask=(snap['h'][idx]@weight[0]+weight[1])>0;a.imshow(np.roll(mask,(12,12),(0,1)),cmap='gray_r',vmin=0,vmax=1,interpolation='nearest',origin='upper');a.set_xticks([0,12,23],labels=['12','0','11']);a.set_yticks([0,12,23],labels=['12','0','11']);a.tick_params(labelsize=4,pad=1,length=1)
      kind=str(snap['kind'][idx]);tt=int(snap['time'][idx]);label=f't={tt}'+('⁺' if kind=='pulse_plus' else '')
      a.set_title(label,fontsize=6,pad=2)
      for spine in a.spines.values():
        spine.set_visible(True);spine.set_linewidth(.35);spine.set_edgecolor('#bbbbbb')
    if count<7:
      outcome={'F0':'F0','W':'W','translated_F0':'Shifted F0','other_stationary_candidate':'Stationary candidate','unresolved':'Unresolved'}[r['final']['outcome']]
      a=fig.add_axes(rect(8+23*count,top-69,170-(8+23*count),16));a.axis('off');a.text(0,.65,f'{id}\nEnd: {outcome}\nTicks: absolute row/col\nFixed periodic cut (12,12)',fontsize=5,va='center')
    linkage.append(dict(id=id,role=r['role'],projection_sha256=sha(ROOT/f'selected/{id}_projection.npz'),fields_sha256=sha(ROOT/f'selected/{id}_fields.npz'),snapshots=sel['designs'][id]['snapshots']))
  export(fig,'Fig39_A_trajectories')
  # Common local basis, with W excluded from fitting, same basis for every row.
  fig,axes=plt.subplots(1,N,figsize=(180/25.4,63/25.4),squeeze=False,layout='constrained')
  for ax,r in zip(axes[0],chosen):
    z=np.load(ROOT/f'selected/{r["id"]}_projection.npz');xy=z['local_xy'];p=z['pulse'];ax.plot(xy[:DRIVE+1,0],xy[:DRIVE+1,1],c=BLUE);ax.plot(xy[DRIVE:,0],xy[DRIVE:,1],c='#888888');ax.scatter(0,0,c='black',marker='*',s=35);ax.scatter(*xy[DRIVE],c='black',marker='x',s=15);ax.scatter(*xy[-1],facecolors='none',edgecolors=BLUE,s=20)
    if len(p):
      ax.add_collection(LineCollection(np.stack((xy[p[:,0].astype(int)],p[:,9:11]),axis=1),colors=ORANGE,linewidths=.35,alpha=.6))
    ax.set(title=r['role'].capitalize(),xlabel='Local PC1',ylabel='Local PC2');ax.ticklabel_format(style='sci',scilimits=(-2,3),axis='both')
  fig.suptitle(f'Local F-return fit: PC1 {meta["local_explained"][0]:.1%}, PC2 {meta["local_explained"][1]:.1%}; W excluded from fit',fontsize=8)
  export(fig,'Fig39_A_local_PCA')
  cs=json.loads((ROOT/'conditions.json').read_text());rows=json.loads((ROOT/'runs.json').read_text());P=[.001,.003,.01,.03,.1,.3,1.];S=[.1,.3,.6,1.,2.,4.]
  fig=plt.figure(figsize=(180/25.4,123/25.4),layout='constrained');gs=fig.add_gridspec(2,3,height_ratios=[1,1.05],hspace=.22)
  settings=[('mean_fraction_exact','Exact phenotype / driven time',None,'Blues',(0,1)),('median_run_mean_dF','Median run-mean RMS',LogNorm(),'viridis',None),('confirmed_F0_fixed_fraction','F0 return / 4096 recovery',None,'Blues',(0,1))]
  for k,(key,title,norm,cmap,lim) in enumerate(settings):
    ax=fig.add_subplot(gs[0,k]);a=np.array([[next(c[key] for c in cs if c['P']==p and c['sigma']==s) for s in S] for p in P]);im=ax.imshow(a,origin='lower',aspect='auto',cmap=cmap,norm=norm,vmin=lim[0] if lim else None,vmax=lim[1] if lim else None)
    ax.set(xticks=range(6),xticklabels=[f'{s:g}' for s in S],yticks=range(7),yticklabels=[f'{p:g}' for p in P],xlabel='σ',ylabel='P',title=f'({chr(97+k)}) {title}')
    if k==2:
      for i in range(7):
        for j in range(6):
          val=int(round(a[i,j]*16));ax.text(j,i,str(val),ha='center',va='center',fontsize=5,color='white' if a[i,j]>.55 else 'black')
    fig.colorbar(im,ax=ax,shrink=.75,pad=.02)
  ax=fig.add_subplot(gs[1,0]);palette=['#7ca6bb',BLUE,ORANGE]
  for s,color in zip([.1,1.,4.],palette):
    rr=[c for c in cs if c['sigma']==s];v=np.array([c['confirmed_F0_fixed_fraction'] for c in rr]);ci=np.array([c['confirmed_F0_fixed_Wilson95'] for c in rr]);ax.errorbar(P,v,yerr=np.maximum(0,np.stack((v-ci[:,0],ci[:,1]-v))),marker='o',markersize=2,color=color,capsize=1.5,label=f'σ={s:g}')
  ax.set(xscale='log',xlabel='P',ylabel='F0 return fraction',ylim=(-.04,1.04),title='(d) Wilson 95% intervals');ax.legend(frameon=False,fontsize=6,loc='best')
  ax=fig.add_subplot(gs[1,1]);rr=[r for r in rows if r['kind']=='primary'];x=np.array([r['drive']['mean_dF'] for r in rr]);y=np.array([r['drive']['fraction_exact'] for r in rr]);color=np.array([r['sigma'] for r in rr]);sc=ax.scatter(x,y,c=color,cmap='viridis',s=4,alpha=.5,rasterized=True);ax.set(xscale='log',xlabel='Run-mean RMS to F0',ylabel='Exact phenotype / driven time',ylim=(-.03,1.03),title='(e) Microscopic / phenotypic');fig.colorbar(sc,ax=ax,shrink=.7,label='σ')
  ax=fig.add_subplot(gs[1,2]);ax.axis('off');ax.text(0,1,'672 paired-condition runs\n16 independent replicas / cell\n4096 driven + 4096 recovery updates\nMap counts: F0 returns out of 16\n\nPulses: one cell per selected update\n16D component noise: N(0, σ²)\nAll ordinary driven states included\nExamples and pulses: layout A',va='top',fontsize=6,linespacing=1.6)
  export(fig,'Fig39_B_parameter_maps')
  write('figure_linkage.json',dict(examples=linkage,conditions_sha256=sha(ROOT/'conditions.json'),pca_sha256=sha(ROOT/'pca_fit.npz'),code_sha256=sha(ROOT/'figures.py'),global_explained=meta['global_explained'],local_explained=meta['local_explained'],snapshot_coordinates='fixed periodic display cut at original row12,column12 in every image; tick labels retain absolute indices; no data-dependent alignment, original fields and metrics unchanged',global_PCA_zoom='main axes show measured trajectory extents; insets include truthful W/F0 coordinates; one basis throughout',floor_RMS=1e-13))
  (OUT/'captions.md').write_text(captions(meta),encoding='utf-8')
  print('Figures generated',flush=True)

def model_readout():
  m=model_for();return m.readout.weight.detach().numpy().reshape(-1),float(m.readout.bias.detach().item())

def captions(meta):
  g=meta['global_explained'];l=meta['local_explained']
  caption=f'''# English figure captions

**Figure 39A. Morphological homeostasis under repeated localized perturbations.** Illustrative runs were selected by the archived deterministic criteria, rather than designated typical. Left: one common PCA of balanced samples of actual 9216-dimensional fields, with equal total weight per selected run and reference weights 1/88. PC1 and PC2 explain {g[0]:.2%} and {g[1]:.2%} of weighted fit variance. Coordinates subtract the projected F0; W is shown at its actual projection. Blue: ordinary driven states; gray: undriven recovery; orange: measured instantaneous pulse displacements. Stars mark F0, crosses drive-off, open circles endpoints. Projection does not establish basin boundaries. Right: ordinary-state RMS and pixel Hamming distance to the original, unaligned F0; orange points show instantaneous H_t^+ values, distinct from ordinary H_t. RMS is floored at 10^−13 for display only. Driving ends exactly at t=4096. Snapshots are actual binary readouts before a selected event, immediately after the pulse (superscript +), after the next update, and at archived damage/repair/end times. Row and column indices retain the original absolute 0–23 grid with origin at upper left; the F may wrap across periodic boundaries. All pulse times are shown. Examples and alternatives are listed in selection.json.

**Local PCA supplement.** One separately fitted common basis uses only selected runs that returned to F0 at fixed recovery duration and the F0 reference. W is excluded from fitting. PC1 and PC2 explain {l[0]:.2%} and {l[1]:.2%} of local fit variance. Styling and markers follow Figure 39A. Coordinates and the truthful W projection in both bases are archived. Axis extents may differ between small multiples; no distances across independently fitted bases are compared.

**Figure 39B. Parameter dependence at fixed exposure and recovery durations.** Each sampled parameter cell contains 16 independent replicate seeds, paired across conditions through common random draws. No spatial or parameter interpolation is used. (a) Replicate mean fraction of the 4096 ordinary driven states having the exact original phenotype. (b) Median of the 16 run-mean component RMS distances to F0. (c) Fraction returning microscopically to F0 after 4096 undriven updates; numbers are successes out of 16. Return requires 32 consecutive states with RMS ≤10^−10 and maximum component error ≤10^−8. (d) Selected amplitude slices with pointwise Wilson 95% intervals; paired conditions are not independent. (e) Each point is one run, showing microscopic fluctuations versus phenotypic retention. Full and second-half summaries, replicate bootstrap intervals, and separately reported extended recovery outcomes are archived in conditions.json and runs.json. These finite-exposure observations do not imply infinite-time stability.
'''
  caption=caption.replace('Row and column indices retain the original absolute 0–23 grid with origin at upper left; the F may wrap across periodic boundaries.','Every snapshot uses the same fixed periodic display cut at original row12,column12, so that the F remains contiguous. Tick labels show original absolute indices; no state-dependent alignment is applied. All metrics and PCA use the unshifted original fields. Main PCA axes zoom to each trajectory on the same fixed basis; insets include F0 and W at truthful coordinates. Different axis extents are labeled; no per-run PCA is fitted.')
  return caption

if __name__=='__main__':
  main()
