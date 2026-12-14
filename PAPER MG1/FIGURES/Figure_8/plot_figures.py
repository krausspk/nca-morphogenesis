"""Figure8 and S20--S22: original repeated-perturbation measurements only."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.collections import QuadMesh
HERE=Path(__file__).resolve().parent
BLUE='#24658b';ORANGE='#d87923';GREEN='#3c8b75';PURPLE='#8963a4';GRAY='#777777'
ROLECOL={'robust':BLUE,'regenerative':GREEN,'nonreturn':PURPLE}
P=[.001,.003,.01,.03,.1,.3,1.];S=[.1,.3,.6,1.,2.,4.]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'legend.fontsize':6.2,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','path.simplify':False,'lines.linewidth':.7})
def read(name):return json.loads((HERE/name).read_text())
def canvas(height):
  fig=plt.figure(figsize=(180/25.4,height/25.4))
  def ax(x,y,w,h):return fig.add_axes([x/180,y/height,w/180,h/height])
  def text(x,y,s,**kw):return fig.text(x/180,y/height,s,**kw)
  return fig,ax,text
def export(fig,name):
  for a in fig.axes:
    for collection in a.collections:
      collection.set_rasterized(False)
      if isinstance(collection,QuadMesh):collection.set_edgecolor('face');collection.set_linewidth(.1)
  for ext in ['pdf','svg','png']:fig.savefig(HERE/(name+'.'+ext),dpi=360,facecolor='white')
  plt.close(fig)
def field(ax,mask):
  mask=np.roll(mask,(12,12),(0,1))
  for r in range(24):
    edges=np.diff(np.r_[False,mask[r].astype(bool),False].astype(int))
    for start,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):ax.add_patch(Rectangle((start,r),end-start,1,fc='black',ec='black',lw=.08))
  ax.set(xlim=(0,24),ylim=(24,0),aspect='equal',xticks=[],yticks=[])
  for spine in ax.spines.values():spine.set_visible(True);spine.set_color('#aaa');spine.set_linewidth(.4)
def matrix(rows,key):return np.array([[next(r[key] for r in rows if r['P']==p and r['sigma']==s) for s in S] for p in P])
def param(ax,values,title,norm=None,cmap='viridis',vmin=None,vmax=None):
  im=ax.pcolormesh(np.arange(7)-.5,np.arange(8)-.5,values,cmap=cmap,norm=norm,vmin=vmin,vmax=vmax,shading='flat');ax.set(xlim=(-.5,5.5),ylim=(-.5,6.5),xticks=range(6),xticklabels=[f'{s:g}' for s in S],yticks=range(7),yticklabels=[f'{p:g}' for p in P],xlabel='σ',ylabel='P',title=title);ax.tick_params(pad=1,length=1,labelsize=5.8);ax.xaxis.labelpad=1;ax.yaxis.labelpad=1;return im

def main_figure(z,conditions,examples,snapshots):
  fig,ax,text=canvas(211);text(4,207,'(a) Repeated local perturbations followed by undriven recovery',weight='bold',va='top',fontsize=8.7)
  a=ax(15,184,156,15);a.axvspan(0,4096,color=BLUE,alpha=.1);a.axvspan(4096,8192,color=GRAY,alpha=.08);a.plot([0,8192],[0,0],c='black',lw=.7)
  # Illustrative timing only: these are not the event times of any measured run.
  schematic=np.array([240,510,620,890,1250,1430,1490,1880,2260,2530,2630,3020,3410,3730,3940]);a.vlines(schematic,0,.7,color=ORANGE,lw=.8);a.scatter([0],[0],marker='*',s=30,c=BLUE,zorder=3);a.axvline(4096,c='black',ls='--',lw=.6);a.set(xlim=(-100,8292),ylim=(-.45,1.1),xticks=[0,4096,8192],xticklabels=['0','4096','8192'],yticks=[]);a.spines['left'].set_visible(False);text(49,196,'Repeated single-cell pulses',ha='center',fontsize=7.4);text(132,196,'Undriven recovery',ha='center',fontsize=7.4);text(16,185,'Start at F*; pulse marks are schematic',fontsize=6.7,color=GRAY)
  text(4,174,'(b) Retention, repair and finite nonreturn',weight='bold',va='top',fontsize=9)
  for row,r in enumerate(examples):
    id=r['id'];top=167-39*row;role=r['role'];color=ROLECOL[role];text(4,top,f"{role.capitalize()}: {id}   P={r['P']:g}, σ={r['sigma']:g}",fontsize=7.5,color=color,va='top')
    t=np.arange(8193);ev=z[id+'_events'];a=ax(16,top-20,61,12);a.plot(t,np.maximum(z[id+'_RMS'],1e-13),c=BLUE,lw=.45);a.scatter(ev[:,0],np.maximum(ev[:,3],1e-13),c=ORANGE,s=.7,alpha=.7,edgecolors='none');a.axvline(4096,c='black',ls='--',lw=.5);a.set(yscale='log',ylim=(5e-14,3),xlim=(0,8192),yticks=[1e-12,1e-6,1],ylabel='RMS to F*');a.tick_params(labelbottom=False,pad=1,length=1,labelsize=5.5);a.yaxis.labelpad=1
    b=ax(16,top-33,61,8);b.plot(t,z[id+'_Hamming'],c='black',lw=.45);b.scatter(ev[:,0],ev[:,4],c=ORANGE,s=.7,alpha=.65,edgecolors='none');b.axvline(4096,c='black',ls='--',lw=.5);b.set(xlim=(0,8192),ylim=(-.15,max(1,r['max_ordinary_error'],r['max_postpulse_error'])*1.12),xticks=[0,4096,8192],xlabel='Global update t',ylabel='Hamming');b.tick_params(labelsize=5.5,pad=1,length=1);b.xaxis.labelpad=1;b.yaxis.labelpad=1
    for k,m in enumerate(snapshots[id]):
      x=87+k*17.5;field(ax(x,top-25,14,14),z[id+'_snapshots'][k]);label=f"{m['time']}"+('⁺' if m['kind']=='pulse_plus' else '');text(x+7,top-9,'t='+label,ha='center',fontsize=6);text(x+7,top-28,f"D={m['Hamming']}",ha='center',fontsize=5.8)
    text(89,top-34,f"Instantaneous post-pulse max error: {r['max_postpulse_error']}",fontsize=6,color=ORANGE)
  text(88,51,'Orange: H⁺; blue/black: H(t). RMS floor: 10⁻¹³.',fontsize=5.7,color=GRAY,ha='left')
  text(4,48,'(c) Parameter dependence (16 paired replicates per cell)',weight='bold',va='top',fontsize=7.8);text(135,48,'(d) Retention vs RMS',weight='bold',va='top',fontsize=7.8)
  settings=[(matrix(conditions,'median_run_mean_dF'),'Median run-mean\nRMS',LogNorm(vmin=1e-5,vmax=1),'viridis',None,None),(100*matrix(conditions,'mean_fraction_exact'),'Exact phenotype\n(ordinary time, %)',None,'Blues',0,100),(matrix(conditions,'confirmed_F0_fixed'),'F* return\n(count / 16)',None,'Blues',0,16)]
  for k,(values,title,norm,cmap,lo,hi) in enumerate(settings):
    a=ax(12+k*43,9,29,25);im=param(a,values,title,norm,cmap,lo,hi);a.set_title(title,fontsize=6,pad=3);cb=fig.colorbar(im,cax=ax(42+k*43,9,1.5,25));cb.ax.tick_params(labelsize=4.8,length=1,pad=1)
    if k>0:a.set_ylabel('');a.set_yticklabels([])
    cb.set_ticks([[1e-5,1e-3,.1,1],[0,50,100],[0,8,16]][k]);cb.ax.minorticks_off()
    if k==2:
      for i in range(7):
        for j in range(6):a.text(j,i,str(int(values[i,j])),ha='center',va='center',fontsize=5.2,color='white' if values[i,j]>8 else 'black')
    for r in examples:
      i=P.index(r['P']);j=S.index(r['sigma']);a.add_patch(Rectangle((j-.47,i-.47),.94,.94,fc='none',ec=ROLECOL[r['role']],lw=1.1))
  a=ax(144,9,28,25);x=np.array([c['median_run_mean_dF'] for c in conditions]);y=np.array([c['mean_fraction_exact']*100 for c in conditions]);sc=a.scatter(x,y,c=[c['P'] for c in conditions],norm=LogNorm(.001,1),cmap='viridis',s=5,edgecolors='none');a.set(xscale='log',xlim=(2e-5,2),ylim=(-3,104),xticks=[1e-4,1e-2,1],yticks=[0,50,100],xlabel='Mean RMS',ylabel='');a.tick_params(labelsize=5.5,pad=1,length=1);a.xaxis.labelpad=1;a.yaxis.labelpad=1;cb=fig.colorbar(sc,cax=ax(145,40,24,1.1),orientation='horizontal',ticks=[.001,.03,1]);cb.ax.set_xticklabels(['.001','.03','1']);cb.ax.tick_params(labelsize=5,length=1,pad=1);text(172,40,'P',fontsize=6);text(158,35,'Correct phenotype (%)',ha='center',fontsize=5.5);cb.ax.minorticks_off()
  export(fig,'Fig_8')

def robustness(z,conditions,rows):
  fig,ax,text=canvas(188);text(4,184,'All conditions: individual runs and archived 95% intervals',weight='bold',fontsize=9,va='top');text(90,174,'Dots: individual runs; intervals: paired bootstrap (RMS / phenotype) or Wilson (returns)',ha='center',fontsize=6.4,color=GRAY)
  axes=[ax(34,17,40,148),ax(86,17,37,148),ax(137,17,36,148)]
  for i,c in enumerate(conditions):
    rr=sorted([r for r in rows if r['P']==c['P'] and r['sigma']==c['sigma']],key=lambda r:r['replicate']);yy=i+np.linspace(-.19,.19,16)
    values=[[r['drive']['mean_dF'] for r in rr],[r['drive']['fraction_exact'] for r in rr],[float(r['fixed']['outcome']=='F0') for r in rr]];centers=[c['median_run_mean_dF'],c['mean_fraction_exact'],c['confirmed_F0_fixed_fraction']];intervals=[c['median_run_mean_dF_bootstrap95'],c['fraction_exact_bootstrap95'],c['confirmed_F0_fixed_Wilson95']]
    for a,v,center,ci,color in zip(axes,values,centers,intervals,[BLUE,GREEN,ORANGE]):
      if i//6%2==0:a.axhspan(i-.5,i+.5,color='#eeeeee',zorder=0)
      a.scatter(v,yy,c=GRAY,s=2,alpha=.4,edgecolors='none');a.plot(ci,[i,i],c=color,lw=1);a.scatter([center],[i],c=color,s=8,marker='s',edgecolors='none')
  labels=[f"P={c['P']:g}; σ={c['sigma']:g}" for c in conditions]
  for k,a in enumerate(axes):
    a.set(ylim=(41.7,-.7),yticks=range(42),yticklabels=labels if k==0 else [],xlabel=['Driven RMS','Exact ordinary-time fraction','F* return fraction'][k],title=['Median run-mean RMS','Mean phenotype retention','Common recovery: 4096'][k]);a.tick_params(labelsize=6,pad=1,length=2)
  axes[0].set_xscale('log');axes[0].set_xlim(1e-5,2)
  for a in axes[1:]:a.set_xlim(-.04,1.04);a.set_xticks([0,.5,1])
  export(fig,'Fig_S20')

def damage(z,rows,episodes,condition_damage):
  fig,ax,text=canvas(155);text(4,151,'(a) Visible damage in ordinary and instantaneous states',weight='bold',fontsize=9,va='top')
  for k,(key,title) in enumerate([('ordinary_damage','Ordinary damage fraction'),('postpulse_damage','Post-pulse damage fraction'),('median_max_Hamming','Median maximum ordinary error')]):
    a=ax(15+k*57,103,43,35);values=matrix(condition_damage,key);im=param(a,values,title,cmap='Blues',vmin=0,vmax=1 if key!='median_max_Hamming' else None);a.set_title(title,fontsize=6.6,pad=4);cb=fig.colorbar(im,cax=ax(59+k*57,103,1.6,35));cb.ax.tick_params(labelsize=5.5,pad=1,length=1)
  text(4,89,'(b) Driven damage episodes: duration and censoring',weight='bold',fontsize=8.3,va='top');text(107,89,'(c) Ordinary versus post-pulse damage',weight='bold',fontsize=8.0,va='top')
  a=ax(15,29,75,47);drive=[e for e in episodes if e['phase']=='drive']
  for censored,color,marker,label in [(False,GREEN,'o','Completed: 713'),(True,ORANGE,'>','Censored at drive-off: 91')]:
    ee=[e for e in drive if e['right_censored']==censored];a.scatter([e['start'] for e in ee],[e['duration'] for e in ee],s=5,c=color,marker=marker,edgecolors='none',alpha=.6,label=label)
  a.set(yscale='log',xlim=(0,4096),xlabel='Episode start (global t)',ylabel='Observed duration (updates)');a.legend(frameon=False,fontsize=6,loc='upper right')
  a=ax(133,29,39,47);counts=[sum(r['first_visible_error'] is None and r['first_instantaneous_error'] is None for r in rows),sum(r['first_visible_error'] is not None and r['first_instantaneous_error'] is None for r in rows),sum(r['first_visible_error'] is None and r['first_instantaneous_error'] is not None for r in rows),sum(r['first_visible_error'] is not None and r['first_instantaneous_error'] is not None for r in rows)];a.barh(range(4),counts,color=[BLUE,GRAY,ORANGE,PURPLE]);a.set(yticks=range(4),yticklabels=['Neither','Ordinary only','Post-pulse only','Both'],xlabel='Runs (of 672)',xlim=(0,600));a.invert_yaxis()
  for i,n in enumerate(counts):a.text(n+7,i,str(n),va='center',fontsize=6)
  text(90,15,'138/672 ordinary errors; 131/672 post-pulse errors; 528/672 correct throughout in both.',ha='center',fontsize=7)
  text(90,6,'44/672 had completed driven damage and a confirmed F* return at the common recovery horizon.',ha='center',fontsize=6.8,color=GREEN);export(fig,'Fig_S21')

def recovery(z,rows):
  fig,ax,text=canvas(151);text(4,147,'(a) Confirmed microscopic return and finite censoring',weight='bold',fontsize=8.4,va='top');text(98,147,'(b) Common versus extended observation',weight='bold',fontsize=8.2,va='top')
  a=ax(15,100,64,34);returned=[r for r in rows if r['fixed']['outcome']=='F0'];times=np.sort([r['F0_recovery']['confirmation'] for r in returned]);assert max(times)<=4096;a.step(np.r_[0,times,4096],np.r_[0,np.arange(1,571)/672,570/672],where='post',c=BLUE);a.set(xlim=(0,4096),ylim=(0,1),xlabel='Updates after drive-off',ylabel='Confirmed F* returns / 672');a.text(.55,.18,'102 not confirmed\nby 4096 (censored)',transform=a.transAxes,fontsize=6.5)
  a=ax(111,100,61,34);bottom=np.zeros(2)
  for values,color,label in [([570,570],BLUE,'F*'),([97,102],PURPLE,'Other'),([5,0],ORANGE,'Open')]:a.bar([0,1],values,bottom=bottom,color=color,width=.5,label=label);bottom+=values
  a.set(xticks=[0,1],xticklabels=['4096','≤10000'],xlabel='Recovery observation horizon',ylabel='Runs',ylim=(0,700));a.legend(frameon=False,fontsize=5.3,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3)
  text(4,85,'(c) Phenotype identity is not microscopic identity',weight='bold',fontsize=8.3,va='top');text(103,85,'(d) Settling during five extensions',weight='bold',fontsize=8.3,va='top')
  a=ax(15,28,64,42)
  groups=[([r for r in rows if r['final']['outcome']=='F0'],BLUE,'F*: 570'),([r for r in rows if r['final']['outcome']!='F0' and r['final_original_phenotype']],GREEN,'Same F mask, other state: 11'),([r for r in rows if not r['final_original_phenotype']],PURPLE,'Altered mask: 91')]
  for group,color,label in groups:a.scatter([max(r['final_dF'],1e-18) for r in group],[r['final_D'] for r in group],s=6,c=color,label=label,edgecolors='none',alpha=.6)
  a.set(xscale='log',xlabel='Final component RMS to F*',ylabel='Final Hamming error');a.legend(frameon=False,fontsize=5.8,loc='upper left')
  a=ax(111,28,61,42)
  for key,color in zip(sorted(k for k in z.files if k.endswith('_extension_step_RMS')),plt.get_cmap('tab10').colors):
    values=z[key];a.plot(np.arange(4096,4096+len(values)),values,c=color,lw=.7,label=key.split('_')[0])
  a.set(yscale='log',xlabel='Updates after drive-off',ylabel='Outgoing step RMS',xlim=(4096,10000));a.axhline(1e-10,c=GRAY,ls='--',lw=.6);a.legend(frameon=False,fontsize=5.8,ncol=2)
  text(90,14,'Final F phenotype: 581/672, including 11 non-F* microscopic stationary candidates.',ha='center',fontsize=7)
  text(90,5,'Extended nonreturn is finite observation; stationarity is not a local-stability certificate.',ha='center',fontsize=6.6,color=GRAY);export(fig,'Fig_S22')

def main():
  z=np.load(HERE/'figure_data.npz');conditions=read('conditions.json');rows=read('runs.json');main_figure(z,conditions,read('examples.json'),read('snapshot_metadata.json'));robustness(z,conditions,rows);damage(z,rows,read('episodes.json'),read('condition_damage.json'));recovery(z,rows);print('Figure8 and S20--S22 exported as vector PDF/SVG and360dpi PNG.')

if __name__=='__main__':
  main()
