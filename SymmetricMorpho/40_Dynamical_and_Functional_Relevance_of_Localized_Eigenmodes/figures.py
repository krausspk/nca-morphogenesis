"""Publication-ready Task40 figures, exclusively actual archived data."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.collections import QuadMesh
from matplotlib.ticker import NullLocator
from common import ROOT,T36,arrays
BLUE='#24658b';ORANGE='#d87923';GREEN='#3c8b75';GRAY='#777777'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8.5,'legend.fontsize':6.5,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
def read(name):
  with (ROOT/name).open() as f:return list(csv.DictReader(f))
def export(fig,name):
  folder=ROOT/'figures';folder.mkdir(exist_ok=True)
  for ax in fig.axes:
    for a in ax.collections:
      a.set_rasterized(False)
      if isinstance(a,QuadMesh):a.set_edgecolor('face');a.set_linewidth(.05)
  for ext in ['pdf','svg','png']:fig.savefig(folder/(name+'.'+ext),dpi=300,facecolor='white')
  plt.close(fig)
def axes(rows=2,cols=2,height=140):return plt.subplots(rows,cols,figsize=(180/25.4,height/25.4),constrained_layout=True,squeeze=False)
def band(ax,t,values,color,label,log=False):
  q=np.nanquantile(values,[.1,.5,.9],axis=1);ax.plot(t,np.ma.masked_less_equal(q[1],0) if log else q[1],c=color,label=label);ax.fill_between(t,np.ma.masked_less_equal(q[0],0) if log else q[0],np.ma.masked_less_equal(q[2],0) if log else q[2],color=color,alpha=.13)
def timeaxis(ax):ax.set_xscale('symlog',linthresh=1);ax.set_xlim(0,1024);ax.set_xticks([0,10,100,1000]);ax.set_xticklabels(['0','10','100','1000']);ax.xaxis.set_minor_locator(NullLocator())
def mapplot(ax,z,target,title,log=False,vmin=None,vmax=None):
  a=np.roll(z,(12,12),(0,1));masked=np.ma.masked_invalid(a);cmap=plt.get_cmap('viridis').copy();cmap.set_bad('white')
  if log:masked=np.ma.masked_less_equal(masked,0);im=ax.pcolormesh(np.arange(-12.5,12.5),np.arange(12.5,-12.5,-1),masked,cmap=cmap,norm=LogNorm(vmin or 1e-12,vmax or max(1e-11,np.nanmax(a))),shading='flat')
  else:im=ax.pcolormesh(np.arange(-12.5,12.5),np.arange(12.5,-12.5,-1),masked,cmap=cmap,vmin=vmin,vmax=vmax,shading='flat')
  ax.contour(np.arange(-12,12),-np.arange(-12,12),np.roll(target,(12,12),(0,1)),levels=[.5],colors='white',linewidths=.6);ax.set(aspect='equal',title=title,xticks=[-12,0,11],yticks=[-11,0,12],xlabel='u',ylabel='v',xlim=(-12.5,11.5),ylim=(-11.5,12.5));return im

def natural():
  z=np.load(ROOT/'natural_series.npz');t=z['t'];r=json.loads((ROOT/'natural_results.json').read_text());fig,a=axes(3,2,190)
  ax=a[0,0];band(ax,t,z['Hamming'],GREEN,'Hamming');ax.set(xlabel='Time t',ylabel='Full-grid Hamming error',title='(a) Correct phenotype precedes linear regime');timeaxis(ax);ax.axvspan(27,28,color=GREEN,alpha=.2)
  ax=a[0,1]
  for key,color,label in [('RMS',BLUE,'Full residual'),('P11_RMS',ORANGE,'Oblique slow component'),('P11_remainder_RMS',GRAY,'Complement')]:band(ax,t,z[key],color,label,True)
  ax.set(yscale='log',xlabel='Time t',ylabel='Component RMS',title='(b) Primary slow subspace (11 eigenvalues)');timeaxis(ax);ax.legend(frameon=False)
  ax=a[1,0]
  for key,color,label in [('P11_orthogonal_overlap',ORANGE,'11 eigenvalues'),('P45_orthogonal_overlap',BLUE,'45 eigenvalues')]:band(ax,t,z[key],color,label)
  ax.set(xlabel='Time t',ylabel='Bounded orthogonal overlap',title='(c) Geometric overlap; not oblique energy',ylim=(-.03,1.03));timeaxis(ax);ax.legend(frameon=False)
  ax=a[1,1];band(ax,t,z['E_relative'],BLUE,'Median; 10–90% run range',True);ax.axhline(.01,c=GRAY,ls='--',lw=.8);onsets=[o['linear_onset_E01'] for o in r['onsets']];ax.axvspan(min(onsets),max(onsets),color=ORANGE,alpha=.2);ax.set(yscale='log',xlabel='Time t',ylabel='Relative full-vector nonlinear residual E',title='(d) 1% linear-validity criterion');timeaxis(ax)
  ax=a[2,0];rows=read('prediction_summary.csv');colors=plt.get_cmap('viridis')(np.linspace(.1,.9,5))
  for t0,color in zip([32,64,128,256,512],colors):
    for label,ls in [('full','-'),('P11','--')]:
      rr=[r for r in rows if int(r['t'])==t0 and r['prediction']==label];ax.plot([int(r['s']) for r in rr],[float(r['median_relative_error']) for r in rr],c=color,ls=ls,marker='o',ms=2,label=f't={t0}' if label=='full' else None)
  ax.set(yscale='log',xlabel='Prediction lead s',ylabel='Median full-vector relative error',title='(e) Full J solid; slow-only dashed');ax.legend(frameon=False,ncol=2)
  ax=a[2,1];rows=read('natural_unit_contributions.csv')
  for j,u in enumerate([f'U{k:02d}' for k in range(9)]):
    values=[float(r['contribution_RMS']) for r in rows if int(r['t'])==512 and r['unit']==u];ax.scatter(np.full(8,j),values,s=6,color=ORANGE,alpha=.5)
  ax.set(yscale='log',xticks=range(9),xticklabels=[f'U{k:02d}' for k in range(9)],ylabel='Individual spectral-contribution RMS',title='(f) All 8 runs at t=512; not additive energies');ax.tick_params(axis='x',rotation=45)
  export(fig,'A_Natural_Excitation')
  z=np.load(ROOT/'natural_spatial.npz');target=np.load(T36/'modes.npz')['target'];fig,a=axes(3,3,175);maximum=max(z[k].max() for k in z.files)
  for row,t in enumerate([32,128,512]):
    for col,key in enumerate(['actual','P11','P45']):
      im=mapplot(a[row,col],z[f'{key}_{t}'].mean(0),target,f'{chr(97+row*3+col)}) {key}, t={t}',True,1e-14,maximum)
  fig.colorbar(im,ax=a.ravel().tolist(),label='Mean squared cell residual; common scale',shrink=.65);export(fig,'A_Spatial_Residuals')

def maps_and_audit():
  z=np.load(ROOT/'linear_maps.npz');target=z['target'];fig,a=axes(2,3,115)
  selected=[('P11_right_leverage','(a) Right output\nQR leverage'),('P11_left_leverage','(b) Left input\nQR leverage'),('P11_excitation','(c) Oblique excitation\nsusceptibility')]
  for ax,(key,title) in zip(a[0],selected):im=mapplot(ax,z[key],target,title,True,max(float(z[key].max())*1e-10,1e-30),float(z[key].max()));fig.colorbar(im,ax=ax,shrink=.55,fraction=.05,pad=.04)
  for ax,t in zip(a[1],[0,8,32]):
    values=z['readout_susceptibility'][list(z['readout_times']).index(t)];im=mapplot(ax,values,target,f'({chr(100+[0,8,32].index(t))}) Logit susceptibility\ns={t}',False,0,values.max());fig.colorbar(im,ax=ax,shrink=.55,fraction=.05,pad=.04)
  export(fig,'B_Linear_Susceptibility')
  audit=json.loads((ROOT/'projector_audit.json').read_text());n=np.load(ROOT/'natural_series.npz');fig,a=axes(2,2,140);keys=['P11','P45']+[f'U{i:02d}' for i in range(9)]
  a[0,0].bar(range(11),[audit[k]['condition_M'] for k in keys],color=BLUE);a[0,0].set(yscale='log',xticks=range(11),xticklabels=keys,ylabel='Condition number of LᵀQ',title='(a) Left/right pairing conditioning');a[0,0].tick_params(axis='x',rotation=45)
  a[0,1].bar(range(11),[audit[k]['JP_PJ_relative'] for k in keys],color=ORANGE);a[0,1].set(yscale='log',xticks=range(11),xticklabels=keys,ylabel='Relative JP−PJ action error',title='(b) Commutation audit');a[0,1].tick_params(axis='x',rotation=45)
  for key,color in [('P11',ORANGE),('P45',BLUE)]:
    band(a[1,0],n['t'],n[key+'_cross_RMS2']/n['RMS']**2,color,key);band(a[1,1],n['t'],n[key+'_reconstruction_relative'],color,key,True)
  a[1,0].set(xlabel='Time t',ylabel='Signed cross term / full squared RMS',title='(c) Oblique components are not additive');a[1,1].set(yscale='log',xlabel='Time t',ylabel='Relative reconstruction error',title='(d) x = Px + (I−P)x')
  for ax in a[1]:timeaxis(ax);ax.legend(frameon=False)
  export(fig,'S_Projector_Audit')

def screen():
  if not (ROOT/'screen_maps.npz').exists():return
  z=np.load(ROOT/'screen_maps.npz');target=np.load(T36/'modes.npz')['target'];amps=sorted(set(k.split('_')[0][1:] for k in z.files),key=float);fig,a=axes(2*len(amps),2,105*len(amps));keys=['damage_fraction','conditional_recovery','micro_nonreturn_fraction','final_slow_RMS'];names=['Damage fraction','Recovery time\n(damaged + recovered)','Micro nonreturn at1024','Final slow RMS']
  for row,amp in enumerate(amps):
    for col,(key,title) in enumerate(zip(keys,names)):
      ax=a[2*row+col//2,col%2];values=z[f'a{amp}_{key}'];fraction='fraction' in key;vmax=1 if fraction else (np.nanmax(values) if np.isfinite(values).any() else 1);im=mapplot(ax,values,target,f'({chr(97+row*4+col)}) a={amp}: {title}',col==3,1e-15 if col==3 else 0,vmax);fig.colorbar(im,ax=ax,shrink=.6,fraction=.04,pad=.04)
      if not np.isfinite(values).any():ax.text(0,0,'No damaged trials',ha='center',va='center',fontsize=6,color='black')
  export(fig,'B_Nonlinear_Screen')
  rows=read('screen_associations.csv');predictors=['right_output','left_leverage','excitation','distance_F','readout_margin','stationary_FW'];outcomes=['damage_fraction','conditional_recovery','micro_nonreturn_fraction','final_slow_RMS'];fig,a=axes(1,len(amps),85)
  for ax,amp in zip(a[0],amps):
    values=np.array([[float(next(r['Spearman'] for r in rows if float(r['amplitude'])==float(amp) and r['outcome']==o and r['predictor']==p)) if next(r['Spearman'] for r in rows if float(r['amplitude'])==float(amp) and r['outcome']==o and r['predictor']==p) else np.nan for p in predictors] for o in outcomes]);im=ax.pcolormesh(np.arange(7)-.5,np.arange(5)-.5,np.ma.masked_invalid(values),cmap='coolwarm',vmin=-1,vmax=1,shading='flat');ax.set_ylim(3.5,-.5);ax.set(xticks=range(6),xticklabels=['Right output','Left leverage','Excitation','F distance','Logit margin','F−W'],yticks=range(4),yticklabels=['Damage','Recovery time','Micro nonreturn','Final slow RMS'],title=f'a={amp}: spatial Spearman');ax.tick_params(axis='x',rotation=50)
    for i in range(4):
      for j in range(6):
        if np.isfinite(values[i,j]):ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',fontsize=7)
  fig.colorbar(im,ax=a.ravel().tolist(),label='Descriptive rank correlation; no cellwise inference',shrink=.75);export(fig,'B_Descriptive_Associations')

def causal():
  if not (ROOT/'causal_records.json').exists():return
  records=json.loads((ROOT/'causal_records.json').read_text());z=np.load(ROOT/'causal_trials.npz');cases=sorted(set(r['case'] for r in records));groupings=[cases[i:i+4] for i in range(0,len(cases),4)]
  for page,group in enumerate(groupings):
    fig,a=axes(len(group),2,50*len(group)+12)
    for row,case in enumerate(group):
      rr=[(i,r) for i,r in enumerate(records) if r['case']==case];base=rr[0][1]
      for i,r in rr:
        arms=['baseline','sham','remove_half','remove_full','random0','random1','support0','support1','complement0','complement1'];color=plt.get_cmap('tab10')(arms.index(r['arm']));color='black' if r['arm'] in ['baseline','sham'] else color;ls='--' if r['arm']=='sham' else '-';alpha=1 if r['arm'] in ['baseline','remove_full','remove_half'] else .65;label=r['arm']
        a[row,0].plot(range(2049),z['errors'][:,i],c=color,ls=ls,lw=.8,alpha=alpha,label=label);a[row,1].plot(range(2049),np.ma.masked_less_equal(z['stats'][:,i,0],0),c=color,ls=ls,lw=.8,alpha=alpha,label=label)
      for ax in a[row]:ax.set_xlabel('Updates after intervention');ax.set_title(f'Case{case}; {base["site_class"]}; {base["stage"]}; trial{base["trial"]}',fontsize=8)
      a[row,0].set(xlim=(0,20),xlabel='Updates after intervention (first20)',ylabel='Whole-grid Hamming error');a[row,1].set(yscale='log',ylabel='RMS to original F0');a[row,1].axhline(1e-10,c=GRAY,ls=':',lw=.6)
    a[0,0].legend(frameon=False,fontsize=5.5,ncol=2);fig.suptitle('All arms: no direct mask changes; identical binary histories',fontsize=8);export(fig,f'C_All_Matched_Cases_{page+1:02d}')
  effects=read('causal_effects.csv');fig,a=axes(1,2,85);arms=['remove_half','remove_full','random0','random1','support0','support1','complement0','complement1']
  for j,arm in enumerate(arms):
    rr=[r for r in effects if r['arm']==arm];color=ORANGE if arm=='remove_full' else (BLUE if arm=='remove_half' else GRAY);a[0,0].scatter(j+np.linspace(-.14,.14,len(rr)),[int(r['delta_integrated_Hamming']) for r in rr],s=10,c=color,alpha=.7);values=[float(r['micro_return_time_difference']) for r in rr if r['micro_return_time_difference']];a[0,1].scatter(j+np.linspace(-.14,.14,len(values)),values,s=10,c=color,alpha=.7)
  for ax in a[0]:ax.axhline(0,c='black',lw=.6);ax.set_xticks(range(8));ax.set_xticklabels(arms,rotation=55,ha='right')
  a[0,0].set(ylabel='Hamming cell-samples minus baseline',title='Direct and subsequent phenotype effects');a[0,1].set(ylabel='Micro return time minus baseline',title='Jointly observed returns only; censoring in table');export(fig,'C_Paired_Effects')

def main():
  natural();maps_and_audit();screen();causal();print('Task40 figure set exported.')
if __name__=='__main__':main()
