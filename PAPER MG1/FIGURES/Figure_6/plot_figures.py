"""Figure6 and S15/S16: archived alternative morphologies, no new dynamics."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.collections import QuadMesh
from matplotlib.ticker import NullLocator

HERE=Path(__file__).resolve().parent
BLUE='#24658b';ORANGE='#d87923';PURPLE='#8963a4';GRAY='#777777'
COLORS={'W':BLUE,'F0':ORANGE,'other_stationary_candidate':PURPLE}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.0})

def canvas(height):
  fig=plt.figure(figsize=(180/25.4,height/25.4))
  def ax(x,y,w,h):return fig.add_axes([x/180,y/height,w/180,h/height])
  def text(x,y,s,**kw):return fig.text(x/180,y/height,s,**kw)
  return fig,ax,text

def export(fig,name):
  for ax in fig.axes:
    for collection in ax.collections:
      collection.set_rasterized(False)
      if isinstance(collection,QuadMesh):collection.set_edgecolor('face');collection.set_linewidth(.1)
  for ext in ['pdf','svg','png']:fig.savefig(HERE/(name+'.'+ext),dpi=360,facecolor='white')
  plt.close(fig)

def field(ax,mask):
  # Same full24x24 field, fixed centering, no separate crops or shape rescaling.
  for row,col in np.argwhere(mask):
    u=(int(col)+12)%24-12;v=-((int(row)+12)%24-12)
    ax.add_patch(Rectangle((u-.5,v-.5),1,1,fc='black',ec='black',lw=.05))
  ax.set(xlim=(-12.5,11.5),ylim=(-11.5,12.5),aspect='equal',xticks=[],yticks=[])
  for spine in ax.spines.values():spine.set_visible(True);spine.set_color('#b6b6b6');spine.set_linewidth(.45)

def sampled(values):
  if len(values)==1:return f'{values[0]:.2f}'
  assert np.allclose(np.diff(values),.01)
  return f'{values[0]:.2f} : .01 : {values[-1]:.2f}'

def main_figure(z,atlas):
  fig,ax,text=canvas(211)
  text(4,207,'(a) Interpolation in microscopic state space',weight='bold',va='top',fontsize=9)
  for x,mask,label,color in [(10,z['root_masks'][0],'W; α = 0',BLUE),(147,z['root_masks'][1],'F; α = 1',ORANGE)]:
    field(ax(x,170,23,23),mask);text(x+11.5,166,label,color=color,ha='center',fontsize=8)
  text(90,195,r'$H(\alpha)=(1-\alpha)W+\alpha F$',ha='center',fontsize=10)
  line=ax(42,179,96,7);line.plot(np.linspace(0,1,101),np.zeros(101),'o',ms=1.2,c='#aab2b8');line.plot([0,1],[0,0],c='#9a9a9a',lw=.6,zorder=0);line.set(xlim=(-.02,1.02),ylim=(-.5,.5));line.axis('off')
  text(90,174,'101 equally spaced starts → autonomous original update G',ha='center',fontsize=7.5)
  text(90,158,'9216 state coordinates are interpolated; binary images are readouts only.',ha='center',fontsize=7.5,color='#444444')
  text(4,149,'(b) Final morphology versus sampled initial state',weight='bold',va='top',fontsize=9)
  a=ax(16,96,157,41);coarse=z['coarse'];counts=z['masks'].sum((1,2))
  for outcome,label in [('W','W (40)'),('F0','F (36)'),('other_stationary_candidate','Other stationary candidates (25)')]:
    choose=coarse&(z['outcomes']==outcome);a.scatter(z['alpha'][choose],counts[choose],s=7,c=COLORS[outcome],edgecolors='none',label=label,zorder=3)
  a.set(xlim=(-.015,1.015),ylim=(-.8,21.3),xticks=np.arange(0,1.01,.2),yticks=[0,5,10,15,20],xlabel=r'Interpolation parameter $\alpha$',ylabel='Final black-cell count');a.yaxis.grid(True,color='#dddddd',lw=.4);a.legend(frameon=False,loc='upper left',bbox_to_anchor=(0,.98),fontsize=6.8)
  text(4,81,'(c) Atlas of final binary morphologies',weight='bold',va='top',fontsize=9)
  groups=[g for g in atlas if g['coarse_members']]
  for k,g in enumerate(groups):
    row,col=divmod(k,6);x=7+col*29;y=47-row*39;i=g['coarse_members'][0];color=BLUE if g['label']=='W' else ORANGE if g['label']=='F' else PURPLE
    field(ax(x,y,23,23),z['masks'][i]);text(x+11.5,y+25,f"{g['label']} | {g['black_cells']} cells",ha='center',fontsize=7.7,color=color);text(x+11.5,y-4,r'$\alpha$: '+sampled(g['coarse_alphas']),ha='center',fontsize=6.5)
  text(162,24,'Full 24 × 24 fields\nDiscrete α samples:\nstart : step : stop',ha='center',va='center',fontsize=6.8,color='#555555')
  export(fig,'Fig_6')

def micro_figure(z,atlas):
  fig,ax,text=canvas(183)
  text(4,179,'(a) Final microscopic distances',weight='bold',va='top',fontsize=9);text(96,179,'(b) Stationarity over final 32 updates',weight='bold',va='top',fontsize=9)
  a=ax(16,137,65,31);b=ax(108,137,64,31)
  for j,color,label in [(0,BLUE,'Distance to W'),(1,ORANGE,'Distance to F')]:
    for coarse,marker in [(True,'o'),(False,'D')]:
      select=z['coarse']==coarse;a.scatter(z['alpha'][select],z['final_RMS'][select,j],s=8 if coarse else 12,marker=marker,facecolors=color if coarse else 'none',edgecolors=color,lw=.55,label=label if coarse else None)
  a.set(yscale='log',xlabel='α',ylabel='Component RMS',ylim=(5e-19,2),xlim=(-.02,1.02));a.legend(frameon=False,fontsize=6.5)
  for j,color,marker,label,threshold in [(0,BLUE,'o','RMS step',1e-10),(1,ORANGE,'s','Maximum component step',1e-8)]:
    for coarse in [True,False]:
      choose=z['coarse']==coarse;values=z['last32_step_max'][choose,j];good=values>0;b.scatter(z['alpha'][choose][good],values[good],s=7 if coarse else 12,marker=marker,facecolors=color if coarse else 'none',edgecolors=color,lw=.5,label=label if coarse else None)
      if (~good).any():b.plot(z['alpha'][choose][~good],np.full((~good).sum(),.01),'v',ms=3,c=color,transform=b.get_xaxis_transform(),clip_on=False)
    b.axhline(threshold,c=color,ls='--',lw=.7)
  b.set(yscale='log',xlabel='α',ylabel='Maximum over final 32 steps',ylim=(1e-20,5e-8),xlim=(-.02,1.02));b.legend(frameon=False,fontsize=6.1,loc='center right')
  text(90,126,'Filled: coarse starts; open: refined starts. Downward triangles: exact zeros.',ha='center',fontsize=6.7,color='#555555')
  text(4,119,'(c) Identical masks can conceal distinct stationary microscopic states',weight='bold',va='top',fontsize=8.5)
  group=next(g for g in atlas if g['label']=='M7');i,j=[cluster[0] for cluster in group['micro_clusters']];diff=np.sqrt(np.mean((z['final'][i]-z['final'][j])**2,axis=-1))
  for x,index in [(13,i),(47,j)]:
    field(ax(x,86,25,25),z['masks'][index]);text(x+12.5,82,f"M7; α={z['alpha'][index]:.2f}",ha='center',fontsize=7)
  c=ax(89,86,25,25);im=c.pcolormesh(np.arange(25),np.arange(25),np.roll(diff,(12,12),(0,1)),cmap='magma',shading='flat');c.set_ylim(24,0);c.set(aspect='equal',xticks=[],yticks=[]);text(101.5,82,'Per-cell state RMS difference',ha='center',fontsize=6.7);cb=fig.colorbar(im,cax=ax(118,86,1.6,25));cb.ax.tick_params(labelsize=6,length=2,pad=1)
  text(137,102,'Both: 16 black cells\nEndpoint RMS = 0.013399\nEach observed to t=10000\nLocal stability untested',fontsize=6.8,va='center')
  text(4,74,'(d) Expanded atlas, including two refined-only morphologies',weight='bold',va='top',fontsize=8.5)
  for k,g in enumerate(atlas):
    row,col=divmod(k,7);x=8+col*24.1;y=43-row*32;i=g['representative'];field(ax(x,y,19,19),z['masks'][i]);text(x+9.5,y+21,f"{g['label']} | {g['black_cells']}",ha='center',fontsize=7.2,color=PURPLE if g['label'] not in ['W','F'] else COLORS['F0' if g['label']=='F' else 'W']);text(x+9.5,y-3.5,f"α={z['alpha'][i]:.8g}",ha='center',fontsize=6.2)
  text(90,3,'Atlas labels show one actual sampled α; all sampled sets and endpoint distances accompany the figure.',ha='center',fontsize=6.5,color='#555555')
  export(fig,'Fig_S15')

def transition_figure(z):
  fig,ax,text=canvas(180);alphas=z['alpha'];counts=z['masks'].sum((1,2))
  text(4,176,'(a) Refined sampled transitions, separated by additional morphologies',weight='bold',va='top',fontsize=8.7)
  for x,limits,title in [(16,(.3897,.4003),'W / additional candidate'),(108,(.6397,.6503),'Additional candidate / F')]:
    a=ax(x,148,64,17);choose=(alphas>=limits[0])&(alphas<=limits[1])
    for i in np.flatnonzero(choose):a.scatter(alphas[i],counts[i],s=14 if not z['coarse'][i] else 9,facecolors='none' if not z['coarse'][i] else COLORS[str(z['outcomes'][i])],edgecolors=COLORS[str(z['outcomes'][i])],lw=.6)
    for value in ([.390078125,.39015625] if x==16 else [.643359375,.6434375]):a.axvline(value,c='#aaaaaa',lw=.5,ls=':',zorder=0)
    a.set(xlim=limits,ylim=(-1,21),yticks=[0,10,20],xticks=[round(limits[0]+.0003,2),round(limits[1]-.0003,2)],xlabel='');a.set_title(title,fontsize=7,pad=2)
  text(48,139,'0.390078125  /  0.390156250',ha='center',fontsize=7);text(140,139,'0.643359375  /  0.643437500',ha='center',fontsize=7)
  text(4,131,'(b) Archived mask histories at both final bracket endpoints',weight='bold',va='top',fontsize=8.5)
  ids=['x0_06','x0_05','x1_06','x1_04'];styles=['-','--',':','-.'];colors=[BLUE,PURPLE,PURPLE,ORANGE]
  for row,key in enumerate(ids):
    times=z[key+'_times'];y=106-row*21;alpha=alphas[int(np.flatnonzero(np.isclose(alphas,{'x0_06':.390078125,'x0_05':.39015625,'x1_06':.643359375,'x1_04':.6434375}[key],atol=1e-12,rtol=0))[0])];text(5,y+8,f'α={alpha:.9f}',fontsize=6.8,color=colors[row],va='center')
    line=ax(39,y+6.5,7,3);line.plot([0,1],[0,0],c=colors[row],ls=styles[row],lw=.8);line.axis('off')
    for col,t in enumerate(times):
      x=51+col*21;field(ax(x,y,16,16),z[key+'_masks'][col]);text(x+8,y+17.2,f't={t}',ha='center',fontsize=6.5)
  text(4,37,'(c) Actual RMS relaxation',weight='bold',va='top',fontsize=8.3);text(128,37,'(d) Independent replay',weight='bold',va='top',fontsize=8.3)
  for j,reference in enumerate(['W','F0']):
    a=ax(14+j*57,9,44,19)
    for key,color,style in zip(ids,colors,styles):
      metrics=z[key+'_metrics'];col=list(z[key+'_columns']).index('rms_'+reference);a.plot(np.arange(len(metrics)),np.ma.masked_less_equal(metrics[:,col],0),color=color,ls=style,lw=.7)
    a.set(yscale='log',xscale='symlog',xlim=(0,10000),ylim=(1e-12,2),xticks=[0,100,10000],xticklabels=['0','100','10000'],yticks=[1e-10,1e-5,1],xlabel='Update t',ylabel='RMS to '+reference.replace('0',''));a.xaxis.set_minor_locator(NullLocator());a.tick_params(labelsize=6,pad=1,length=2);a.xaxis.labelpad=1;a.yaxis.labelpad=1
  a=ax(137,9,36,19)
  for j,color in enumerate([BLUE,ORANGE]):
    values=z['replay_RMS'][:,j];good=values>0;a.plot(z['replay_times'][good],values[good],'-o',c=color,ms=2,lw=.6)
    a.plot(z['replay_times'][~good],np.full((~good).sum(),.02),'v',c=color,ms=3,transform=a.get_xaxis_transform(),clip_on=False)
  a.set(yscale='log',ylim=(1e-18,1e-12),xlabel='Replay update t',ylabel='Torch / NumPy RMS',xticks=[0,1722]);a.tick_params(labelsize=6,pad=1,length=2);a.xaxis.labelpad=1;a.yaxis.labelpad=1
  export(fig,'Fig_S16')

def main():
  z=np.load(HERE/'figure_data.npz');atlas=json.loads((HERE/'atlas.json').read_text());main_figure(z,atlas);micro_figure(z,atlas);transition_figure(z);print('Figure6 and S15/S16 exported: vector PDF/SVG and360dpi PNG.')

if __name__=='__main__':
  main()
