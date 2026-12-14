"""Figure3 and supplements S6--S8, from archived readouts only."""
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,LogNorm,ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.collections import QuadMesh

HERE=Path(__file__).resolve().parent
BLUE='#24658b';ORANGE='#d87923';GREEN='#3c8b75';PURPLE='#89599d';GRAY='#777777'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.2,'path.simplify':False})

def export(fig,name,supp=False):
  folder=HERE/('supplementary' if supp else '');folder.mkdir(exist_ok=True)
  for ax in fig.axes:
    for artist in ax.collections:
      artist.set_rasterized(False)
      if isinstance(artist,QuadMesh):
        artist.set_edgecolor('face');artist.set_linewidth(.15)
  for ext in ['pdf','svg','png']:
    fig.savefig(folder/f'{name}.{ext}',dpi=360,facecolor='white')
  plt.close(fig)

def decode(z,sigma):
  return np.unpackbits(z[f's{sigma}_packed'],axis=-1,count=576,bitorder='little').astype(bool)

def shifted(x):
  return np.roll(x,(12,12),(0,1))

def grid(ax,mask,minor_grid=False,organizer=True):
  ax.set(xlim=(-12.5,11.5),ylim=(-11.5,12.5),aspect='equal');ax.set_xticks([]);ax.set_yticks([])
  ax.add_patch(Rectangle((-12.5,-11.5),24,24,facecolor='white',edgecolor='none',zorder=0))
  if minor_grid:
    for c in np.arange(-12.5,12.5):
      ax.plot([c,c],[-11.5,12.5],c='#e0e5e8',lw=.1,zorder=1)
    for r in np.arange(-11.5,13.5):
      ax.plot([-12.5,11.5],[r,r],c='#e0e5e8',lw=.1,zorder=1)
  for row,col in np.argwhere(mask):
    u=(int(col)+12)%24-12;v=-((int(row)+12)%24-12)
    ax.add_patch(Rectangle((u-.5,v-.5),1,1,facecolor='black',edgecolor='black',lw=.05,zorder=2))
  if organizer:
    ax.add_patch(Rectangle((-.5,-.5),1,1,fill=False,ec=ORANGE,lw=.8,zorder=3))
  for s in ax.spines.values():
    s.set_visible(True);s.set_color('#999999');s.set_linewidth(.5)

def heading(fig,x,y,label,text):
  fig.text(x,y,f'({label}) {text}',fontsize=9,fontweight='bold',va='top')

def main_figure(z,meta):
  H=183;fig=plt.figure(figsize=(180/25.4,H/25.4));rect=lambda x,y,w,h:[x/180,y/H,w/180,h/H];order=z['order'];ids=order+1
  heading(fig,4/180,179/H,'a','Reproducible developmental trajectories')
  mask=decode(z,0).reshape(128,129,24,24)
  for col,t in enumerate(z['times_A']):
    fig.text((27+29*col+10.5)/180,169/H,f't = {t}',ha='center',fontsize=8.5)
  for row,i in enumerate(z['example_ids']):
    y=143-23*row;fig.text(5/180,(y+10.5)/H,f'Start {i}',va='center',fontsize=8.5)
    for col,t in enumerate(z['times_A']):
      ax=fig.add_axes(rect(27+29*col,y,21,21));grid(ax,mask[i,t],True)
  heading(fig,4/180,90/H,'b','Spatial timing')
  ax=fig.add_axes(rect(9,35,46,46));ax.set(xlim=(-5.5,4.5),ylim=(-4.5,5.5),aspect='equal',xticks=[-4,0,3],yticks=[-3,0,4],xlabel='u / cells',ylabel='v / cells');ax.tick_params(pad=1,length=2);ax.xaxis.labelpad=1;ax.yaxis.labelpad=1
  norm=Normalize(2,28);cmap=plt.get_cmap('viridis');coords=z['s0_coords'];median=z['s0_first_q'][1]
  for u in np.arange(-5.5,5.5):
    ax.plot([u,u],[-4.5,5.5],c='#e2e6e8',lw=.3,zorder=0)
  for v in np.arange(-4.5,6.5):
    ax.plot([-5.5,4.5],[v,v],c='#e2e6e8',lw=.3,zorder=0)
  for (u,v),value in zip(coords,median):
    ax.add_patch(Rectangle((u-.5,v-.5),1,1,fc=cmap(norm(value)),ec='white',lw=.3));ax.text(u,v,f'{value:g}',ha='center',va='center',fontsize=8.5,color='white' if value<17 else 'black')
  ax.add_patch(Rectangle((-.5,-.5),1,1,fc='white',ec=ORANGE,lw=1));ax.annotate('Organizer',xy=(.4,-.4),xytext=(.7,-2.5),fontsize=8,color=ORANGE,arrowprops=dict(arrowstyle='-',color=ORANGE,lw=.8))
  cax=fig.add_axes(rect(9,23,46,2.5));fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',ticks=[2,10,20,28]);cax.tick_params(pad=1,length=2);fig.text(32/180,14/H,'Median first activation / updates',ha='center',fontsize=8)
  heading(fig,60/180,90/H,'c','Activation variability')
  ax=fig.add_axes(rect(80,11,38,71));yy=np.arange(20)
  for sigma,offset,color in [(0,-.13,BLUE),(10,.13,ORANGE)]:
    q=z[f's{sigma}_first_q'][:,order];ax.errorbar(q[1],yy+offset,xerr=np.stack((q[1]-q[0],q[2]-q[1])),fmt='o',ms=2.4,lw=.8,capsize=1.5,c=color,label=f'{sigma}° (n={128 if sigma==0 else 64})')
  labels=[f'{j+1:02d} ({int(coords[j,0]):+d},{int(coords[j,1]):+d})' for j in order];ax.set(yticks=yy,yticklabels=labels,ylim=(19.7,-.8),xlim=(0,31),xlabel='First activation / updates',xticks=[0,10,20,30]);ax.tick_params(pad=1,length=2);ax.xaxis.labelpad=1;ax.grid(axis='x',alpha=.15);ax.legend(frameon=False,fontsize=8,loc='upper right',handlelength=1.2,handletextpad=.3,borderpad=.2);fig.text(61/180,84/H,'ID (u,v)',fontsize=8)
  heading(fig,126/180,90/H,'d','Pairwise temporal order')
  tick=[0,9,19]
  for row,sigma in enumerate([0,10]):
    y=58-33*row;fig.text(132/180,(y+24)/H,f'{sigma}° (n={128 if sigma==0 else 64})',fontsize=8)
    for col,key in enumerate(['less','tie']):
      ax=fig.add_axes(rect(133+25*col,y,19,19));a=z[f's{sigma}_{key}'][np.ix_(order,order)];im=ax.pcolormesh(np.arange(-.5,20.5),np.arange(-.5,20.5),a,vmin=0,vmax=1,cmap='viridis' if col==0 else 'Greys',shading='flat',edgecolors='face',linewidth=.1);ax.set_aspect('equal');ax.set_ylim(19.5,-.5);ax.set_xticks(tick);ax.set_yticks(tick);ax.set_yticklabels(ids[tick] if col==0 else ['']*3);ax.set_xticklabels(ids[tick] if row==1 else ['']*3);ax.tick_params(pad=1,length=1,labelsize=8)
      if row==0:
        ax.set_title(r'$P(T_i<T_j)$' if col==0 else r'$P(T_i=T_j)$',fontsize=8,pad=2)
      if col==0:
        ax.set_ylabel('i',fontsize=8,labelpad=0)
      if row==1:
        cax=fig.add_axes(rect(133+25*col,14,19,2));fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[0,1]);cax.tick_params(pad=1,length=1,labelsize=8)
  fig.text(133/180,5/H,'Invariant: 153/190 (0°)\n131/190 (10°)',fontsize=7.5)
  export(fig,'Fig_3')

def subplots(rows=2,cols=2,height=133):
  return plt.subplots(rows,cols,figsize=(180/25.4,height/25.4),constrained_layout=True,squeeze=False)

def supplement6(z):
  fig,axes=subplots(height=125);cell_indices=[0,552,24,23,1];names=['Organizer','North','South','West','East'];colors=[ORANGE,GREEN,GRAY,PURPLE,BLUE]
  for col,sigma in enumerate([0,10]):
    watch=z[f's{sigma}_watch_indices'];logit=z[f's{sigma}_watch_logits'];columns=[int(np.flatnonzero(watch==i)[0]) for i in cell_indices]
    for row,end in enumerate([8,128]):
      ax=axes[row,col]
      for j,name,color in zip(columns,names,colors):
        values=logit[:,:end+1,j];q=np.quantile(values,[.1,.5,.9],axis=0);ax.plot(np.arange(end+1),q[1],c=color,label=name);ax.fill_between(np.arange(end+1),q[0],q[2],color=color,alpha=.13)
      ax.axhline(0,c='black',ls='--',lw=.8);ax.set(xlabel='Time / updates',ylabel='Readout logit',title=f'({chr(97+row*2+col)}) σθ={sigma}°; t=0–{end}',xlim=(0,end));ax.grid(alpha=.1)

  for row in range(2):
    lo=min(ax.get_ylim()[0] for ax in axes[row]);hi=max(ax.get_ylim()[1] for ax in axes[row])
    for ax in axes[row]:
      ax.set_ylim(lo,hi)
  fig.suptitle(' ',fontsize=9)
  handles,labels=axes[0,0].get_legend_handles_labels()
  fig.legend(handles,labels,loc='upper center',ncol=5,frameon=False,fontsize=8,bbox_to_anchor=(.5,1.01))
  export(fig,'Fig_S6',True)

def supplement7(z):
  fig,axes=subplots(height=162);order=z['order'];ids=order+1;yy=np.arange(20)
  for col,sigma in enumerate([0,10]):
    ax=axes[0,col]
    for event,color,offset,label in [('first_q',BLUE,-.12,'First activation'),('stable_q',GREEN,.12,'Sustained to t=128')]:
      q=z[f's{sigma}_{event}'][:,order];ax.errorbar(q[1],yy+offset,xerr=np.stack((q[1]-q[0],q[2]-q[1])),fmt='o',ms=2.5,c=color,capsize=1.5,lw=.8,label=label)
    labels=[str(i)+('*' if sigma==10 and i==20 else '') for i in ids];ax.set(yticks=yy,yticklabels=labels,ylim=(19.7,-.8),xlabel='Activation time / updates',ylabel='Cell ID (main Fig. 3 order)',title=f'({chr(97+col)}) First vs sustained; σθ={sigma}°',xlim=(0,33));ax.legend(frameon=False,fontsize=8,loc='upper right');ax.grid(axis='x',alpha=.15)
  ax=axes[1,0]
  for sigma,color,off in [(0,BLUE,-.18),(10,ORANGE,.18)]:
    first=z[f's{sigma}_first'];stable=z[f's{sigma}_stable'];transient=((first>=0)&((stable<0)|(stable>first))).mean(0)[order];ax.bar(np.arange(20)+off,transient,.35,color=color,label=f'{sigma}°')
  ax.set(xticks=np.arange(20)[::2],xticklabels=ids[::2],xlabel='Cell ID (main Fig. 3 order)',ylabel='Fraction with transient activation',title='(c) Target cells with later white samples');ax.legend(frameon=False,fontsize=8);ax.set_ylim(0,.23)
  ax=axes[1,1];times=np.arange(129)
  for sigma,color in [(0,BLUE),(10,ORANGE)]:
    first=z[f's{sigma}_first_exact'];stable=z[f's{sigma}_stable_exact'];n=len(first)
    ax.plot(times,[(np.sum((first>=0)&(first<=t)))/n for t in times],c=color,label=f'{sigma}° ever exact');ax.plot(times,[(np.sum((stable>=0)&(stable<=t)))/n for t in times],c=color,ls='--',label=f'{sigma}° sustained to128')
  ax.set(xlabel='Time / updates',ylabel='Fraction of organisms',title='(d) Exact whole-grid F phenotype',ylim=(-.02,1.03),xlim=(0,128));ax.legend(frameon=False,fontsize=8,loc='lower right');ax.grid(alpha=.15)
  export(fig,'Fig_S7',True)

def supplement8(z):
  fig,axes=subplots(3,2,156);cmap=plt.get_cmap('viridis').copy();cmap.set_bad('white');norm=LogNorm(1/128,1)
  for col,sigma in enumerate([0,10]):
    ax=axes[0,col];a=z[f's{sigma}_bg_ever_rate'].reshape(24,24);masked=np.ma.masked_invalid(np.where(a>0,a,np.nan));im=ax.pcolormesh(np.arange(-12.5,12.5),np.arange(12.5,-12.5,-1),shifted(masked),norm=norm,cmap=cmap,shading='flat');goal=z[f's{sigma}_target'].reshape(24,24)
    for r,c in np.argwhere(goal):
      u=(int(c)+12)%24-12;v=-((int(r)+12)%24-12);ax.add_patch(Rectangle((u-.5,v-.5),1,1,fc='#e0e0e0',ec='#e0e0e0',lw=.1))
    ax.add_patch(Rectangle((-.5,-.5),1,1,fill=False,ec=ORANGE,lw=1));ax.set(xlim=(-12.5,11.5),ylim=(-11.5,12.5),aspect='equal',xticks=[-12,0,11],yticks=[-11,0,12],xlabel='u / cells',ylabel='v / cells',title=f'({chr(97+col)}) Ever-black background; σθ={sigma}°');fig.colorbar(im,ax=ax,label='Fraction of starts',ticks=[1/128,.1,1],shrink=.8,pad=.02)
  ax=axes[1,0]
  for sigma,color in [(0,BLUE),(10,ORANGE)]:
    values=z[f's{sigma}_bg_count'];q=np.quantile(values,[.1,.5,.9],axis=0);ax.plot(range(129),q[1],c=color,label=f'{sigma}°');ax.fill_between(range(129),q[0],q[2],color=color,alpha=.15)
  ax.set(xlabel='Time / updates',ylabel='Black background cells / 556',title='(c) Median and 10–90% run quantiles',xlim=(0,128));ax.legend(frameon=False,fontsize=8)
  ax=axes[1,1];a=np.concatenate((z['s0_bg_count'],z['s10_bg_count']),axis=0);cmap2=plt.get_cmap('Blues').copy();cmap2.set_under('white');im=ax.pcolormesh(np.arange(-.5,129.5),np.arange(-.5,192.5),a,cmap=cmap2,vmin=.5,vmax=a.max(),shading='flat');ax.axhline(127.5,c=ORANGE,lw=.8);ax.set_ylim(191.5,-.5);ax.set(yticks=[63.5,159.5],yticklabels=['0°\n128 starts','10°\n64 starts'],xlabel='Time / updates',title='(d) All starts, all 129 samples');fig.colorbar(im,ax=ax,label='Black background cells',shrink=.8,pad=.02)
  for ax,key,title,ylabel in [(axes[2,0],'bg_ever_per_run','(e) Spatial extent per organism','Background cells ever black'),(axes[2,1],'bg_samples_per_run','(f) Integrated transient readout','Black background cell-samples')]:
    for j,sigma,color in [(0,0,BLUE),(1,10,ORANGE)]:
      values=z[f's{sigma}_{key}'];ax.scatter(j+np.linspace(-.15,.15,len(values)),values,s=5,c=color,alpha=.45);ax.plot([j-.2,j+.2],[np.median(values)]*2,c='black',lw=1.2)
    ax.set(xticks=[0,1],xticklabels=['0° (n=128)','10° (n=64)'],ylabel=ylabel,title=title)
  export(fig,'Fig_S8',True)

def main():
  z={k:v for k,v in np.load(HERE/'figure_data.npz').items()};meta=json.loads((HERE/'provenance.json').read_text());main_figure(z,meta)
  for f in [supplement6,supplement7,supplement8]:
    f(z)
  files=[HERE/f'Fig_3.{ext}' for ext in ['pdf','svg','png']]+list((HERE/'supplementary').glob('Fig_S*.*'))
  (HERE/'figure_manifest.json').write_text(json.dumps(dict(outputs={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},width_mm=180,source_archive_sha256=meta['figure_data_sha256'],example_ids=[0,1,2],order=z['order'].tolist(),panels='lowercase(a),(b),...; original cell IDs retained'),indent=2)+'\n',encoding='utf-8');print('Figure3 and supplementary Figures S6--S8 exported')

if __name__=='__main__':
  main()
