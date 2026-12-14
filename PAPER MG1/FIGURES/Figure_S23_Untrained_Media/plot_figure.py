"""One compact supplemental figure from the verified complete Task41 archive."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parent
COLORS=['#287da8','#d68127','#29945e','#8754a1']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.titlesize':7.5,'axes.labelsize':7,
 'xtick.labelsize':6,'ytick.labelsize':6,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1})

def label(ax,letter,title,y=1.04):
  ax.text(0,y,f'({letter})',weight='bold',transform=ax.transAxes,ha='left',va='bottom',fontsize=9)
  ax.text(.14,y,title,transform=ax.transAxes,ha='left',va='bottom',fontsize=8)

def field(ax,data,norm,cmap='viridis'):
  cmap=plt.get_cmap(cmap).copy();cmap.set_bad('white')
  arr=np.roll(data,(12,12),(0,1));masked=np.ma.masked_where(arr==0,arr)
  mesh=ax.pcolormesh(np.arange(25),np.arange(25),masked,norm=norm,cmap=cmap,edgecolors='none',antialiased=False,rasterized=True)
  ax.set(xlim=(0,24),ylim=(24,0),aspect='equal');ax.set_axis_off()
  return mesh

def binary(ax,data):
  mask=np.roll(data,(12,12),(0,1));reconstructed=np.zeros((24,24),bool)
  for r in range(24):
    edges=np.diff(np.r_[False,mask[r],False].astype(int));starts=np.flatnonzero(edges==1);stops=np.flatnonzero(edges==-1)
    for a,b in zip(starts,stops):
      ax.add_patch(Rectangle((a,r),b-a,1,facecolor='black',edgecolor='none'))
      reconstructed[r,a:b]=True
  assert np.array_equal(reconstructed,mask)
  ax.set(xlim=(0,24),ylim=(24,0),aspect='equal');ax.set_axis_off()

def main():
  assert json.loads((ROOT/'verification.json').read_text())['passed']
  archive=np.load(ROOT/'figure_data.npz');z={key:archive[key] for key in archive.files};selection=json.loads((ROOT/'selection.json').read_text());times=np.arange(4097)
  shown=np.unique(np.r_[np.arange(129),np.rint(np.geomspace(129,4096,180)).astype(int)])
  fig=plt.figure(figsize=(180/25.4,205/25.4));layout=fig.add_gridspec(3,1,height_ratios=[.85,1,.78],left=.15,right=.9,top=.93,bottom=.09,hspace=.42)
  container=fig.add_subplot(layout[0]);container.set_axis_off();label(container,'a','Representative dynamics: condition B',y=1.19)
  gs=layout[0].subgridspec(len(selection),7,width_ratios=[1,1,1,1,1,1,.13],hspace=.08,wspace=.08)
  snapshots=[0,2,3,4,6];normmax=0;maps={}
  for row in selection:
    h=z[row['id']+'_B_fields'];maps[row['id']]=np.linalg.norm(h-h.mean((1,2),keepdims=True),axis=-1)
    normmax=max(normmax,float(maps[row['id']][snapshots].max()))
  norm=LogNorm(1e-2,max(normmax,1e-1));mesh=None
  for r,row in enumerate(selection):
    name='Trained' if row['role']=='trained' else ('Untrained\nmedian example' if row['role']=='typical' else 'Untrained\nother class')
    for c,k in enumerate(snapshots):
      ax=fig.add_subplot(gs[r,c]);mesh=field(ax,maps[row['id']][k],norm)
      if r==0:ax.set_title(f't = {int(z["snapshot_times"][k])}',pad=3)
      if c==0:ax.text(-.1,.5,f'{name}\n{row["id"]}, field {row["field"]+1}',ha='right',va='center',transform=ax.transAxes,fontsize=5.8)
    ax=fig.add_subplot(gs[r,5]);binary(ax,z[row['id']+'_B_masks'][-1])
    if r==0:ax.set_title('Own readout\nt = 4096',pad=3,fontsize=6)
  cax=fig.add_subplot(gs[:,6]);fig.colorbar(mesh,cax=cax,ticks=[.01,.1,1,10],label='Cellwise centered-state norm')
  middle=layout[1].subgridspec(1,2,wspace=.3)
  legends=[]
  for col,metric,floor,letter,title,ylabel in [(0,0,1e-16,'b','Microscopic activity','Outgoing-step component RMS'),(1,2,1e-24,'c','Spatial heterogeneity','Spatial component variance')]:
    ax=fig.add_subplot(middle[col]);label(ax,letter,title)
    for condition,color in enumerate(COLORS):
      modelmeans=z['model_means'][:16,:,condition,metric];q=np.quantile(modelmeans,[.1,.5,.9],axis=0)
      ax.fill_between(times[shown],np.maximum(q[0,shown],floor),np.maximum(q[2,shown],floor),color=color,alpha=.12,lw=0)
      ax.plot(times[shown],np.maximum(q[1,shown],floor),color=color,lw=1.3)
      ax.scatter(np.full(16,4096),np.maximum(modelmeans[:,-1],floor),s=7,color=color,alpha=.7,zorder=6,linewidths=0)
      for k in range(4):
        trained=z['all_metrics'][16,:,4*condition+k,metric]
        ax.plot(times[shown],np.maximum(trained[shown],floor),color=color,lw=.6,ls='--',alpha=.6)
        if trained[-1]<=floor:
          ax.scatter([4096],[floor],marker='v',s=14,facecolor=color if trained[-1]==0 else 'white',edgecolor=color,linewidths=.6,zorder=8)
      initial=z['model_means'][17,:,condition,metric]
      ax.plot(times[shown],np.maximum(initial[shown],floor),color=color,lw=.8,ls=':',alpha=.9)
      if col==0:legends.append(Line2D([0],[0],color=color,lw=1.3,label=['A: weak, no organizer','B: weak + organizer','C: moderate, no organizer','D: strong, no organizer'][condition]))
    ax.set_xscale('symlog',linthresh=1);ax.set_yscale('log');ax.set_ylim(bottom=floor/2)
    ax.set(xlim=(0,5500),xlabel='Update t',ylabel=ylabel);ax.set_xticks([0,1,16,256,4096]);ax.set_xticklabels(['0','1','16','256','4096']);ax.grid(alpha=.15)
    ax.text(.02,.02,f'Display floor: {floor:.0e}',transform=ax.transAxes,fontsize=5.5)
  fig.legend(handles=legends,loc='lower center',bbox_to_anchor=(.53,.036),ncol=2,frameon=False,fontsize=6,columnspacing=1.5)
  bottom=layout[2].subgridspec(1,2,width_ratios=[1,1.55],wspace=.3)
  ax=fig.add_subplot(bottom[0]);label(ax,'d','Organizer-induced response')
  response=z['pair_RMS'];means=response[:16].mean(2);q=np.quantile(means,[.1,.5,.9],axis=0);floor=1e-16
  for curve in means:ax.plot(times[shown],np.maximum(curve[shown],floor),color='#777',lw=.45,alpha=.25)
  ax.fill_between(times[shown],np.maximum(q[0,shown],floor),np.maximum(q[2,shown],floor),color='#666',alpha=.18,lw=0)
  ax.plot(times[shown],np.maximum(q[1,shown],floor),color='#222',lw=1.4,label='Untrained: model median')
  for k in range(4):ax.plot(times[shown],np.maximum(response[16,shown,k],floor),color=COLORS[1],ls='--',lw=.75,label='Trained: four fields' if k==0 else None)
  ax.plot(times[shown],np.maximum(response[17,shown].mean(1),floor),color='#6383a3',ls=':',label='R1 initial: field mean')
  plotted=np.r_[means.ravel(),response[16].ravel(),response[17].mean(1).ravel()]
  ax.set_xscale('symlog',linthresh=1);ax.set_yscale('log');ax.set_ylim(bottom=max(floor/2,plotted.min()*.65),top=plotted.max()*1.3);ax.set(xlim=(0,4096),xlabel='Update t',ylabel='Paired whole-field RMS');ax.grid(alpha=.15)
  ax.set_xticks([0,1,16,256,4096]);ax.set_xticklabels(['0','1','16','256','4096']);ax.legend(frameon=False,fontsize=5.2,loc='upper left')
  mg=bottom[1].subgridspec(2,4,width_ratios=[1,1,1,.12],hspace=.15,wspace=.1)
  rows=[selection[0],next(r for r in selection if r['role']=='typical')];ks=[1,3,6]
  vmax=max(float(z[r['id']+'_response'][ks].max()) for r in rows);rn=LogNorm(1e-12,max(vmax,1e-11))
  for r,row in enumerate(rows):
    for c,k in enumerate(ks):
      ax=fig.add_subplot(mg[r,c]);mesh=field(ax,z[row['id']+'_response'][k],rn,cmap='magma')
      if r==0:ax.set_title(f't = {int(z["snapshot_times"][k])}',pad=2)
      if c==0:ax.text(-.1,.5,'Trained' if r==0 else row['id'],transform=ax.transAxes,ha='right',va='center',fontsize=6)
  fig.colorbar(mesh,cax=fig.add_subplot(mg[:,3]),ticks=[1e-12,1e-8,1e-4,1],label='Cellwise A/B distance')
  fig.text(.5,.015,'Solid/bands: untrained model median and 10–90%; dots: model means.  Dashed: trained fields.  Dotted: R1 initial.',ha='center',fontsize=5.3)
  fig.text(.5,.003,'At display floor: filled downward triangle = zero; open downward triangle = positive below floor.',ha='center',fontsize=5.3)
  # High-resolution map layers avoid vector-viewer seams between true grid cells.
  # Labels, curves, ticks and panel markers remain vector in PDF and SVG.
  for suffix in ['pdf','svg','png']:fig.savefig(ROOT/f'Fig_S23.{suffix}',dpi=360 if suffix=='png' else 720)
  plt.close(fig)

if __name__=='__main__':main()
