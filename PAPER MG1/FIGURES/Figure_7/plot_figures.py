"""Archived spontaneous morphogenesis: Figure7 and S17--S19, no simulations."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import NullLocator

HERE=Path(__file__).resolve().parent
BLUE='#24658b';PURPLE='#8963a4';ORANGE='#d87923';GRAY='#777777'
COLORS={'W':BLUE,'stationary_nonwhite':PURPLE,'unresolved':ORANGE}
LABELS={'W':'W return','stationary_nonwhite':'Stationary nonwhite','unresolved':'Dynamically unresolved'}
SHORT={'W':'W','stationary_nonwhite':'S','unresolved':'U'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'legend.fontsize':6.5,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':.8})

def read(name):return json.loads((HERE/name).read_text())
def canvas(height):
  fig=plt.figure(figsize=(180/25.4,height/25.4))
  def axes(x,y,w,h):return fig.add_axes([x/180,y/height,w/180,h/height])
  def text(x,y,s,**kw):return fig.text(x/180,y/height,s,**kw)
  return fig,axes,text

def export(fig,name,pdf=None):
  if pdf is not None:pdf.savefig(fig,facecolor='white')
  else:fig.savefig(HERE/(name+'.pdf'),facecolor='white')
  for ext in ['svg','png']:fig.savefig(HERE/(name+'.'+ext),dpi=360,facecolor='white')
  plt.close(fig)

def field(ax,mask,canonical=False):
  mask=np.roll(mask,(12,12),(0,1)) if canonical else mask
  # Vector rectangles preserve full24x24 geometry; row0 is at the top.
  for r in range(24):
    row=mask[r].astype(bool);edges=np.diff(np.r_[False,row,False].astype(int));starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
    for start,end in zip(starts,ends):ax.add_patch(Rectangle((start,r),end-start,1,fc='black',ec='black',lw=.08))
  ax.set(xlim=(0,24),ylim=(24,0),aspect='equal',xticks=[],yticks=[])
  for spine in ax.spines.values():spine.set_visible(True);spine.set_color('#aaaaaa');spine.set_linewidth(.4)

def timeaxis(ax):
  ax.set_xscale('symlog',linthresh=1);ax.set_xlim(0,10000);ax.set_xticks([0,10,100,1000,10000]);ax.set_xticklabels(['0','10','100','1000','10000']);ax.xaxis.set_minor_locator(NullLocator())

def activity(ax,t,values,color,label=None,marker='o',floor=1e-18,size=9):
  positive=values>=floor;ax.scatter(t[positive],values[positive],s=size,c=color,marker=marker,label=label,edgecolors='none')
  zero=values==0;small=(values>0)&(values<floor)
  if zero.any():ax.scatter(t[zero],np.full(zero.sum(),floor),s=size+4,c=color,marker='v',edgecolors='none')
  if small.any():ax.scatter(t[small],np.full(small.sum(),floor),s=size+4,facecolors='none',edgecolors=color,marker='v',lw=.6)
  ax.set_yscale('log');ax.set_ylim(floor*.5,2);timeaxis(ax)

def main_figure(z,cats,conditions,selected):
  fig,ax,text=canvas(211);text(4,207,'(a) Spontaneous development without an organizer',weight='bold',va='top',fontsize=9)
  times=[0,4,16,64,256,1024,10000];indices=[list(z['times']).index(t) for t in times]
  for row,r in enumerate(selected):
    y=180-row*17;category=r['final_category'];text(4,y+7.5,f"{r['id']}; σ={r['sigma']:g}\n{LABELS[category]}",fontsize=6.6,color=COLORS[category],va='center')
    for col,k in enumerate(indices):
      x=40+col*19;field(ax(x,y,15,15),z['selected_masks'][k,row])
      if row==0:text(x+7.5,198,f't={times[col]}',ha='center',fontsize=7)
  text(4,138,'(b) Dependence on initial fluctuations',weight='bold',va='top',fontsize=9)
  primary=[c for c in conditions if c['family']=='gaussian'];a=ax(15,106,91,23);bottom=np.zeros(8)
  for category in ['W','stationary_nonwhite','unresolved']:
    values=np.array([c['counts'].get(category,0)/64 for c in primary]);a.bar(range(8),values,bottom=bottom,color=COLORS[category],width=.7,label={'W':'W','stationary_nonwhite':'Stationary (screen)','unresolved':'Unresolved'}[category]);bottom+=values
  a.set(ylim=(0,1),yticks=[0,.5,1],yticklabels=['0','50','100'],xticks=range(8),xticklabels=['.05','.1','.2','.5','1','2','3','4'],ylabel='Starts (%)',xlabel='Initial Gaussian σ');a.tick_params(pad=1,length=2);a.xaxis.labelpad=1;a.legend(frameon=False,ncol=3,loc='lower left',bbox_to_anchor=(-.08,1.02),fontsize=5.8,columnspacing=.8,handlelength=1)
  text(119,125,'W-centered controls',weight='bold',fontsize=7.5);text(119,114,'σ = 0.5, 1, 2: 32/32 W each\nZero-centered: 0/64 W each',fontsize=7,va='center');text(119,101,'float32 screen\n1024 or 4096 updates',fontsize=6.7,color=GRAY,va='center')
  text(4,93,'(c) Repertoire of spontaneous binary morphologies',weight='bold',va='top',fontsize=9)
  chosen=z['main_class_indices'];field(ax(8,53,26,26),z['catalog_masks'][chosen[0]],True);text(21,83,'C000',color=PURPLE,ha='center',fontsize=8);text(21,49,'770/1120',ha='center',fontsize=7)
  for n,index in enumerate(chosen[1:]):
    row,col=divmod(n,5);x=52+col*24;y=67-row*25;c=cats[int(index)];field(ax(x,y,15,15),z['catalog_masks'][index],True);text(x+7.5,y+17,f"{c['id']} ({c['count']})",ha='center',fontsize=6.7)
  text(89,37,'109 mask classes modulo translations; 0 exact F endpoints; 23 contain F plus extra pixels.',ha='center',fontsize=6.5,color=GRAY)
  text(4,31,'(d) Stationary and persistent microscopic activity',weight='bold',va='top',fontsize=8.6)
  a=ax(15,8,90,18)
  for row,r in enumerate(selected):
    j=int(z['selected_indices'][row]);activity(a,z['times'],z['all_metrics'][:,j,1],COLORS[r['final_category']],size=8,marker=['o','s','D'][row])
  a.set(yticks=[1,1e-6,1e-12,1e-18],xlabel='Update t',ylabel='Step RMS A(t)');a.tick_params(pad=1,length=2,labelsize=6);a.xaxis.labelpad=1;a.yaxis.labelpad=1
  text(119,23,'48 selected float64 replays:\n8 W / 7 stationary / 33 open',fontsize=7,va='center');text(119,11,'Points: 15 archived samples only\n▼ exact zero; ▽ positive < 10⁻¹⁸',fontsize=6.2,va='center',color=GRAY)
  export(fig,'Fig_7')

def atlas_figure(z,cats):
  with PdfPages(HERE/'Fig_S17.pdf') as pdf:
    for page,start in enumerate(range(0,109,30)):
      fig,ax,text=canvas(188);text(4,184,f'Complete screening morphology atlas ({page+1}/4)',weight='bold',fontsize=9,va='top');text(4,175,'Canonical translations; counts sum to 1120 across all initialization conditions.',fontsize=7,color=GRAY)
      for k,index in enumerate(range(start,min(start+30,109))):
        row,col=divmod(k,6);x=9+col*28;y=141-row*27;c=cats[index];field(ax(x,y,20,20),z['catalog_masks'][index],True);text(x+10,y+22,f"{c['id']} | n={c['count']}",ha='center',fontsize=6.8)
      text(5,15,'Reference roots\n(not additional samples)',fontsize=7,va='center',color=GRAY)
      for x,mask,label in [(65,np.zeros((24,24),bool),'W'),(103,z['target'],'F')]:
        field(ax(x,6,16,16),mask,True);text(x+8,24,label,ha='center',fontsize=7)
      text(142,15,'All fields: 24 × 24\nMask classes ≠ attractors',ha='center',va='center',fontsize=7,color=GRAY)
      export(fig,f'Fig_S17_page_{page+1:02d}',pdf)

def stats_figure(stats):
  fig,ax,text=canvas(174);text(4,170,'Dependence on initialization statistics: all 1120 screening starts',weight='bold',fontsize=9,va='top')
  text(4,158,'Family / σ',weight='bold',fontsize=7);text(71,158,'Screen outcome (fraction)',ha='center',weight='bold',fontsize=7)
  headers=[('n',103),('Mean',116),('Var.',128),('Outside ±4',142),('r space',157),('r chan.',172)]
  for label,x in headers:text(x,158,label,ha='center',fontsize=6.2,weight='bold')
  names={'gaussian':'Gaussian','uniform':'Uniform','laplace':'Laplace','spatial1':'Spatial filter 1','spatial2':'Spatial filter 2','channel':'Correlated channels','clipped':'Clipped Gaussian','W_gaussian':'W + Gaussian'}
  for row,r in enumerate(stats):
    y=149-row*4.8;text(4,y,f"{names[r['family']]} / {r['sigma']:g}",fontsize=6.3,va='center');a=ax(47,y-1.6,48,3.2);bottom=0
    for key,cat in [('W','W'),('stationary','stationary_nonwhite'),('unresolved','unresolved')]:
      value=r[key]/r['n'];a.barh(0,value,left=bottom,height=1,color=COLORS[cat]);bottom+=value
    a.set(xlim=(0,1),ylim=(-.5,.5));a.axis('off')
    values=[str(r['n']),f"{r['mean']:.3g}",f"{r['variance']:.3g}",f"{100*r['outside4']:.2g}%",f"{r['spatial_correlation']:.2f}",f"{r['first4_correlation']:.2f}"]
    for value,(_,x) in zip(values,headers):text(x,y,value,ha='center',va='center',fontsize=6.2)
  text(47,12,'0',fontsize=6.5);text(95,12,'1',ha='right',fontsize=6.5)
  for x,cat,label in [(5,'W','W'),(30,'stationary_nonwhite','Stationary (screen)'),(92,'unresolved','Unresolved')]:
    a=ax(x,3,3,2);a.set_facecolor(COLORS[cat]);a.set(xticks=[],yticks=[]);text(x+4,3,label,fontsize=6.5)
  export(fig,'Fig_S18')

def verification_figure(z,rows):
  fig,ax,text=canvas(177);text(4,173,'(a) All 48 selected float64 replays: actual archived activity samples',weight='bold',fontsize=8.7,va='top')
  for k,key in enumerate(['Step RMS','Maximum component step']):
    a=ax(15+k*92,130,64,32)
    for i,r in enumerate(rows):activity(a,z['times'],z['all_metrics'][:,i,1 if k==0 else 4],COLORS[r['final_category']],floor=1e-20,size=2.5)
    a.axhline(1e-10 if k==0 else 1e-8,c=GRAY,ls='--',lw=.6);a.set(xlabel='Update t',ylabel=key);a.tick_params(labelsize=6,pad=1,length=2);a.set_yticks([1,1e-10,1e-20]);a.xaxis.labelpad=1;a.yaxis.labelpad=1
  text(4,118,'(b) Final-window criteria and separate mask comparisons for every replay',weight='bold',fontsize=8.4,va='top')
  positions=[0,12,20,30,45,59,68,77];headers=['ID','σ','End','max RMS','max |Δh|','Δmask','d same','d end']
  for half in [0,1]:
    base=4+half*90
    for x,label in zip(positions,headers):text(base+x,108,label,fontsize=5.9,weight='bold',ha='left' if x==0 else 'center')
    for k,r in enumerate(rows[half*24:(half+1)*24]):
      values=[r['id'],f"{r['sigma']:g}",SHORT[r['final_category']],f"{r['last32_RMS_max']:.1e}",f"{r['last32_component_max']:.1e}",str(r['last32_mask_changes']),str(r['same_horizon_mask_difference']),str(r['screen_end_vs10000_mask_difference'])];y=102-k*3.65
      for x,value in zip(positions,values):text(base+x,y,value,fontsize=5.8,color=COLORS[r['final_category']],ha='left' if x==0 else 'center')
  text(90,9,'W / S / U: 8 / 7 / 33; all 33 open cases have late mask changes.',ha='center',fontsize=6.8)
  text(90,3,'d same: 3/48 differ at the same time; d end: 36/48 differ at screen-end versus 10000.',ha='center',fontsize=6.5,color=GRAY)
  export(fig,'Fig_S19')

def main():
  z=np.load(HERE/'figure_data.npz');cats=read('catalog.json');conditions=read('conditions.json');selected=read('selected_trajectories.json');main_figure(z,cats,conditions,selected);atlas_figure(z,cats);stats_figure(read('condition_statistics.json'));verification_figure(z,read('confirmation_rows.json'));print('Figure7 and supplementsS17(4 pages),S18,S19 exported.')

if __name__=='__main__':
  main()
