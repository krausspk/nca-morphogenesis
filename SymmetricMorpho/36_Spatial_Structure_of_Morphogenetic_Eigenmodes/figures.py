# -*- coding: utf-8 -*-
"""Static paper figures and a complete readout-map appendix; no new dynamics."""
import json
import math
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm,TwoSlopeNorm
from common import ROOT,write

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180,'svg.fonttype':'none','svg.hashsalt':'task36'})
INDEX=[]


def save(fig,name,title,vector=True):
  fig.suptitle(title,fontsize=14);fig.savefig(ROOT/(name+'.png'),bbox_inches='tight')
  if vector:
    fig.savefig(ROOT/(name+'.svg'),bbox_inches='tight',metadata={'Date':None})
  INDEX.append(dict(name=name,title=title,png=name+'.png',svg=name+'.svg' if vector else None));plt.close(fig)


def shift(x):
  return np.roll(x,(12,12),(0,1))


def cellmap(ax,z,target,labels=False,**kwargs):
  im=ax.imshow(shift(z),extent=(-12.5,11.5,-11.5,12.5),interpolation='nearest',**kwargs)
  ax.contour(np.arange(-12,12),-np.arange(-12,12),shift(target),levels=[.5],colors=['#ed5757'],linewidths=.7)
  ax.plot(0,0,'*',color='#80ef4b',mec='black',mew=.5,ms=6)
  if labels:
    ax.set(xlabel='u [lattice spacings]',ylabel='v [lattice spacings]');ax.set_xticks([-12,-6,0,6,11]);ax.set_yticks([-11,-6,0,6,12])
  else:
    ax.set_xticks([]);ax.set_yticks([])
  return im


def unit_title(unit,values):
  ids=unit['members'];value=values[unit['representative']]
  return f"{unit['id']} · "+'/'.join(f'M{i:02d}' for i in ids)+f' · |λ|={abs(value):.6f}'


def main():
  d=dict(np.load(ROOT/'modes.npz'));s=json.loads((ROOT/'summary.json').read_text());units=json.loads((ROOT/'units.json').read_text());clusters=json.loads((ROOT/'clusters.json').read_text())
  primary=[u for u in units if u['primary']];selected=primary[:3];target=d['target'];e=d['energy'];values=d['eigenvalues'];w=d['readout_w'];r=d['readout_parallel'];q=d['orthogonal_norm'];dist=d['distance_F']
  fig,axs=plt.subplots(1,2,figsize=(13,6),constrained_layout=True);angle=np.linspace(0,2*np.pi,400);full=d['dense_eigenvalues'];W=d['W_all_eigenvalues'].ravel()
  for ax in axs:
    ax.scatter(full.real,full.imag,s=4,c='lightgrey',label='F: all 9216 eigenvalues (Task35)')
    ax.scatter(W.real,W.imag,s=3,c='#5d91bd',alpha=.3,label='W: all Fourier eigenvalues')
    ax.plot(s['W_rho']*np.cos(angle),s['W_rho']*np.sin(angle),'--',c='#356386',lw=1,label='|λ|=ρ(W)')
    ax.scatter(values.real,values.imag,s=35,facecolors='none',edgecolors='tab:orange',label='45 modes above ρ(W)')
    p=d['primary'];ax.scatter(values[p].real,values[p].imag,c='crimson',s=25,label='11 modes with |λ|≥0.98',zorder=5)
    ax.set(xlabel='Re λ',ylabel='Im λ');ax.grid(alpha=.15)
  axs[0].plot(np.cos(angle),np.sin(angle),'k:',lw=1);axs[0].set_aspect('equal');axs[0].set(xlim=(-1.03,1.03),ylim=(-1.03,1.03),title='Complete reference spectra; no recalculation')
  axs[1].set(xlim=(.95,.995),ylim=(-.022,.022),title='Slow F modes: algebraic count includes conjugates');axs[1].legend(fontsize=8)
  save(fig,'01_spectrum_selection','Spectral selection and complete coverage against the Task35 dense reference')
  for logarithmic,name in [(False,'02_slow_modes_normalized'),(True,'03_slow_modes_absolute_log')]:
    fig,axs=plt.subplots(3,3,figsize=(12,12),constrained_layout=True)
    for ax,item in zip(axs.ravel(),primary):
      i=item['representative'];image=np.log10(np.maximum(e[i],1e-12)) if logarithmic else e[i]/e[i].max()
      im=cellmap(ax,image,target,cmap='viridis',vmin=-12 if logarithmic else 0,vmax=0 if logarithmic else 1)
      ax.set_title(unit_title(item,values)+f"\nN_eff={s['physical_units'][units.index(item)]['N_eff']:.2f}",fontsize=9)
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.65,label='log₁₀ cell energy; display floor 10⁻¹²' if logarithmic else 'cell energy / per-mode maximum')
    save(fig,name,'All 11 slow eigenvalues: nine real modes / conjugate-pair envelopes; red F, green seed reference')
  fig,axs=plt.subplots(2,2,figsize=(14,10),constrained_layout=True);physical=s['physical_units'];pp=[x for x in physical if x['primary']]
  axs[0,0].scatter([x['modulus'] for x in physical],[x['N_eff'] for x in physical],c='grey',s=24,label='all 35 real interpretation units')
  axs[0,0].scatter([x['modulus'] for x in pp],[x['N_eff'] for x in pp],c='crimson',s=32,label='primary slow units')
  axs[0,0].scatter([s['W_rho'],abs(np.load(__import__('common').PREV/'W_fourier.npz')['eigenvalues'][23,0,0])],[576,576],marker='s',c='tab:blue',label='W complex Fourier envelopes')
  axs[0,0].axhline(s['stationary_FW']['N_eff'],c='tab:green',ls=':',label='stationary F−W (not a mode)')
  axs[0,0].set(yscale='log',xlabel='|λ|',ylabel='effective participating cells N_eff',ylim=(1,800));axs[0,0].legend(fontsize=7)
  refs=pp+[dict(unit='uniform',energy_black=20/576,energy_adjacent=39/576,energy_other_white=517/576),dict(unit='F−W',**{k:s['stationary_FW'][k] for k in ['energy_black','energy_adjacent','energy_other_white']})]
  base=np.zeros(len(refs))
  for key,color,label in [('energy_black','#303030','20 black cells'),('energy_adjacent','#d4a13d','39 adjacent white cells'),('energy_other_white','#89b8d1','517 other white cells')]:
    v=np.array([x[key] for x in refs]);axs[0,1].bar(range(len(refs)),v,bottom=base,color=color,label=label);base+=v
  axs[0,1].set(xticks=range(len(refs)),xticklabels=[x['unit'] for x in refs],ylabel='energy fraction',ylim=(0,1));axs[0,1].tick_params(axis='x',rotation=60);axs[0,1].legend(fontsize=7)
  colors=plt.cm.tab10(np.arange(9))
  for color,item in zip(colors,primary):
    i=item['representative'];x=np.unique(dist);cumulative=[e[i,dist<=k].sum() for k in x];mean=[e[i,dist==k].mean() for k in x]
    axs[1,0].plot(x,cumulative,color=color,label=item['id']);axs[1,1].plot(x,np.maximum(mean,1e-12),color=color,label=item['id'])
  x=np.unique(dist);axs[1,0].plot(x,[(dist<=k).mean() for k in x],'k--',label='uniform energy baseline')
  axs[1,0].plot(x,[d['stationary_FW_energy'][dist<=k].sum() for k in x],c='black',ls=':',label='stationary F−W')
  axs[1,0].set(xlabel='minimum toroidal Manhattan distance to F',ylabel='cumulative energy',ylim=(-.02,1.02));axs[1,0].legend(fontsize=7,ncol=2)
  axs[1,1].axhline(1/576,c='black',ls='--',label='uniform 1/576')
  axs[1,1].set(yscale='log',xlabel='minimum toroidal Manhattan distance to F',ylabel='mean energy per cell in shell; floor 10⁻¹²');axs[1,1].legend(fontsize=7,ncol=2)
  save(fig,'04_localization_summary','Localization, region-size baselines and geometry: total shell mass differs from energy per cell')
  fig,axs=plt.subplots(3,4,figsize=(15,11),constrained_layout=True);global_amp=float(np.sqrt(e[[u['representative'] for u in selected]]).max())
  logit=np.stack([d['vectors'][u['representative']].reshape(24,24,16)@w for u in selected]);logit_limit=float(abs(logit.real).max())
  for row,item in enumerate(selected):
    i=item['representative'];arrays=[np.sqrt(e[i]),abs(r[i]),q[i],logit[row].real]
    for col,z in enumerate(arrays):
      kw=dict(cmap='viridis',vmin=0,vmax=global_amp) if col<3 else dict(cmap='coolwarm',norm=TwoSlopeNorm(0,vmin=-logit_limit,vmax=logit_limit))
      im=cellmap(axs[row,col],z,target,labels=True,**kw);fig.colorbar(im,ax=axs[row,col],shrink=.7)
      axs[row,col].set_title(f"{item['id']} · "+['total amplitude √e','readout-parallel |uᵀv|','orthogonal ||q||','Re(wᵀv), phase-fixed'][col],fontsize=9)
  save(fig,'05_three_slowest_details','Three slowest distinct real units: common amplitude scales, global complex L2=1')
  fig,axs=plt.subplots(2,2,figsize=(14,10),constrained_layout=True);reps=[x['representative'] for x in primary]
  im=axs[0,0].imshow(d['channel_energy'][reps].T,aspect='auto',cmap='magma',vmin=0)
  axs[0,0].set(xticks=range(9),xticklabels=[u['id'] for u in primary],ylabel='internal component 0…15',title='Per-channel energy; no biological channel identity');fig.colorbar(im,ax=axs[0,0],label='fraction')
  par=np.array([x['parallel_energy'] for x in pp]);axs[0,1].bar(range(9),par,color='#d4a13d',label='readout-parallel');axs[0,1].bar(range(9),1-par,bottom=par,color='#7fa6cb',label='readout-orthogonal')
  axs[0,1].set(xticks=range(9),xticklabels=[u['id'] for u in primary],ylabel='internal energy fraction',ylim=(0,1));axs[0,1].legend()
  axs[1,0].scatter([x['modulus'] for x in physical],[x['parallel_energy'] for x in physical],c='grey',s=25)
  axs[1,0].scatter([x['modulus'] for x in pp],[x['parallel_energy'] for x in pp],c='crimson',s=30)
  axs[1,0].set(xlabel='|λ|',ylabel='readout-parallel energy fraction',title='Primary units red; secondary units grey')
  rows=list(csv.DictReader((ROOT/'modes.tsv').open(encoding='utf-8'),delimiter='\t'))
  coherence=np.array([[float(rows[i]['coherence_'+region]) for region in ['black','adjacent','other_white']] for i in reps])
  im=axs[1,1].imshow(coherence,aspect='auto',vmin=0,vmax=1,cmap='viridis')
  axs[1,1].set(xticks=range(3),xticklabels=['black','adjacent','other white'],yticks=range(9),yticklabels=[u['id'] for u in primary],title='Energy-weighted squared local directional alignment');fig.colorbar(im,ax=axs[1,1],label='squared Hermitian cosine to peak-energy cell')
  save(fig,'06_internal_structure','Hidden-state structure and readout coupling, independent of binary pixel thresholds')
  pairs=[u for u in primary if u['kind']=='complex_pair'];fig,axs=plt.subplots(len(pairs),5,figsize=(17,7),constrained_layout=True)
  for row,item in enumerate(pairs):
    i=item['representative'];dl=d['vectors'][i].reshape(24,24,16)@w;limit=float(abs(dl).max())
    for col,phi in enumerate([0,np.pi/2,np.pi,3*np.pi/2]):
      image=(np.exp(1j*phi)*dl).real;im=cellmap(axs[row,col],image,target,cmap='coolwarm',norm=TwoSlopeNorm(0,vmin=-limit,vmax=limit))
      axs[row,col].set_title(f"{item['id']}, Re(eⁱᶲ wᵀv), φ={phi/np.pi:.1f}π",fontsize=9)
    fig.colorbar(im,ax=list(axs[row,:4]),shrink=.6,label='quadrature logit per unit complex L2')
    phase=np.ma.masked_where((e[i]<1e-8*e[i].max())|(abs(r[i])<1e-12),np.angle(r[i]))
    im=cellmap(axs[row,4],phase,target,cmap='twilight',vmin=-np.pi,vmax=np.pi);axs[row,4].set_title('readout phase; weak cells masked',fontsize=9);fig.colorbar(im,ax=axs[row,4],shrink=.7,label='rad')
  save(fig,'07_complex_quadratures','Both primary conjugate pairs: envelope is phase-invariant; quadratures are real instantaneous fields')
  demo_records=[r for r in s['demonstrations'] if '_lower' not in r['file']];fig,axs=plt.subplots(2,3,figsize=(16,9),constrained_layout=True)
  for col,record in enumerate(demo_records):
    demo=np.load(ROOT/record['file']);t=np.arange(513)
    for i,(amp,color) in enumerate(zip(demo['amplitudes'],['tab:blue','tab:orange'])):
      axs[0,col].plot(t,demo['paired_RMS'][:,:-1][:,i],color=color,label=f'nonlinear a={amp:g}')
      axs[0,col].plot(t,demo['linear_RMS'][:,i],'--',color='black',alpha=.6)
      valid=demo['linear_RMS'][:,i]>record['precision_floor'];error=demo['paired_relative_error'][:,i].copy();error[~valid|(error<=0)]=np.nan
      axs[1,col].plot(t,error,color=color,label=f'a={amp:g}')
    axs[0,col].axhline(record['precision_floor'],c='grey',ls=':');axs[0,col].set(yscale='log',xlabel='updates t',ylabel='paired component RMS',title=record['unit']+(' · reused Task35 prefix' if record['reuse_Task35'] else ' · new minimal probe'),xlim=(0,512));axs[0,col].legend(fontsize=8)
    axs[1,col].set(yscale='log',xlabel='updates t',ylabel='full-vector relative error above control floor',xlim=(0,512));axs[1,col].legend()
  save(fig,'08_minimal_dynamics','512-update checks: nonlinear perturbations versus JᵗδH₀ (black dashed); no mask changes')
  complex_record=next(rec for rec in demo_records if rec['kind']=='complex_pair');demo=np.load(ROOT/complex_record['file']);fig,axs=plt.subplots(1,2,figsize=(13,5.5),constrained_layout=True)
  a=demo['coords_nonlinear'][:,0];pred=demo['coords_theory'][:,0];scale=np.linalg.norm(a[0])
  axs[0].plot(pred[:,0]/scale,-pred[:,1]/scale,'k--',lw=1,label='linear invariant-subspace prediction')
  points=axs[0].scatter(a[:,0]/scale,-a[:,1]/scale,c=np.arange(513),s=7,cmap='viridis');fig.colorbar(points,ax=axs[0],label='updates t')
  axs[0].set_aspect('equal');axs[0].set(xlabel='fitted c₁ / initial coefficient norm',ylabel='− fitted c₂ / initial coefficient norm',title='Validated dual basis; not a global modal decomposition');axs[0].legend(fontsize=8)
  for i,amp in enumerate(demo['amplitudes']):
    coeff=demo['coords_nonlinear'][:,i];phase=np.unwrap(np.arctan2(-coeff[:,1],coeff[:,0]));axs[1].plot(np.arange(513),phase-phase[0],label=f'nonlinear a={amp:g}')
  phase=np.unwrap(np.arctan2(-pred[:,1],pred[:,0]));axs[1].plot(np.arange(513),phase-phase[0],'k--',label='arg(λ) × t')
  unit=next(u for u in units if u['id']==complex_record['unit']);value=values[unit['representative']];period=2*np.pi/abs(np.angle(value))
  axs[1].set(xlabel='updates t',ylabel='phase advance [rad]',title=f'Predicted period {period:.1f} updates; observed window < one cycle',xlim=(0,512));axs[1].legend(fontsize=8)
  save(fig,'09_complex_dynamical_phase','Damped rotation within the real two-dimensional subspace of the third-slowest pair')
  items=[(u['id'],u['members'],d['unit_projector_energy'][units.index(u)]) for u in pairs]
  items += [(c['cluster_id'],c['members'],d['cluster_projector_energy'][i]) for i,c in enumerate(clusters)]
  fig,axs=plt.subplots(len(items),3,figsize=(11,4*len(items)),constrained_layout=True)
  for row,(label,ids,projector) in enumerate(items):
    envelope=e[ids].mean(0);limit=max(float(envelope.max()),float(projector.max()))
    for col,z in enumerate([envelope,projector,projector-envelope]):
      kw=dict(cmap='viridis',vmin=0,vmax=limit) if col<2 else dict(cmap='coolwarm',norm=TwoSlopeNorm(0,vmin=-max(float(abs(z).max()),1e-16),vmax=max(float(abs(z).max()),1e-16)))
      im=cellmap(axs[row,col],z,target,**kw);fig.colorbar(im,ax=axs[row,col],shrink=.7)
      axs[row,col].set_title(label+' · '+['mean eigenvector envelope','normalized real-subspace projector','projector − envelope'][col],fontsize=9)
  save(fig,'10_invariant_subspaces','Basis-independent subspace maps for conjugate pairs and the near-neighbor secondary cluster')
  # Full appendix: all35 real units /45 algebraic eigenpairs, including unattractive maps.
  ampmax=float(np.sqrt(e).max());logit_limit=float(abs((d['vectors'].reshape(-1,24,24,16)@w).real).max())
  for page,start in enumerate(range(0,len(units),5),1):
    subset=units[start:start+5];fig,axs=plt.subplots(len(subset),3,figsize=(11,len(subset)*3.1),constrained_layout=True,squeeze=False)
    for row,item in enumerate(subset):
      i=item['representative'];dl=d['vectors'][i].reshape(24,24,16)@w
      im=cellmap(axs[row,0],abs(r[i]),target,cmap='viridis',vmin=0,vmax=ampmax);fig.colorbar(im,ax=axs[row,0],shrink=.65)
      axs[row,0].set_title(unit_title(item,values)+'\nparallel |uᵀv|',fontsize=8)
      im=cellmap(axs[row,1],q[i],target,cmap='viridis',vmin=0,vmax=ampmax);fig.colorbar(im,ax=axs[row,1],shrink=.65);axs[row,1].set_title('orthogonal ||q||; same global amplitude scale',fontsize=8)
      if item['kind']=='real':
        im=cellmap(axs[row,2],dl.real,target,cmap='coolwarm',norm=TwoSlopeNorm(0,vmin=-logit_limit,vmax=logit_limit));title='signed real logit; global scale'
      else:
        phase=np.ma.masked_where((e[i]<1e-8*e[i].max())|(abs(r[i])<1e-12),np.angle(r[i]));im=cellmap(axs[row,2],phase,target,cmap='twilight',vmin=-np.pi,vmax=np.pi);title='complex readout phase [rad]; weak cells masked'
      fig.colorbar(im,ax=axs[row,2],shrink=.65);axs[row,2].set_title(title,fontsize=8)
    save(fig,f'appendix_readout_{page:02d}',f'Complete readout coupling atlas · page{page}/7 · global complex L2=1',vector=False)
  write('figure_index.json',INDEX);print(len(INDEX),'figures, with SVG for10 main figures',flush=True)


if __name__=='__main__':
  main()
