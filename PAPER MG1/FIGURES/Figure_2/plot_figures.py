"""Main Figure2 and five supplements, exclusively from archived measurements."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator,NullLocator

HERE=Path(__file__).resolve().parent
BLUE='#24658b';ORANGE='#d87923';PURPLE='#89599d';GREEN='#3c8b75';GRAY='#777777'
COLORS={'MLP':PURPLE,'Ridge':BLUE,'Mean':GRAY,'ShuffleRidge':ORANGE,'MLP_background':GREEN}
NAMES={'MLP':'MLP','Ridge':'Ridge','Mean':'Constant','ShuffleRidge':'Shuffled Ridge','MLP_background':'White-trained MLP'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.2,'pdf.fonttype':42,'svg.fonttype':'none','path.simplify':False})

def table(name):
  with (HERE/'data'/name).open(encoding='utf-8-sig') as f:
    return list(csv.DictReader(f,delimiter='\t'))

def get(rows,**criteria):
  found=[r for r in rows if all(r.get(k)==str(v) for k,v in criteria.items())];assert len(found)==1,criteria
  return found[0]

def export(fig,name,supp=False):
  folder=HERE/('supplementary' if supp else '');folder.mkdir(exist_ok=True)
  for ax in fig.axes:
    for artist in ax.collections:
      artist.set_rasterized(False)
      if isinstance(artist,matplotlib.collections.QuadMesh):
        # Overlapping face-color edges suppress PDF viewer stitching hairlines.
        artist.set_edgecolor('face');artist.set_linewidth(.15)
  for ext in ['pdf','svg','png']:
    fig.savefig(folder/f'{name}.{ext}',dpi=360,facecolor='white')
  plt.close(fig)

def shifted(x):
  return np.roll(x,(12,12),(0,1))

def mapplot(ax,x,norm=None,cmap='viridis',axes=False,mask_zero=False):
  values=shifted(x);values=np.ma.masked_equal(values,0) if mask_zero else values
  im=ax.pcolormesh(np.arange(-12.5,12.5),np.arange(12.5,-12.5,-1),values,cmap=cmap,norm=norm,shading='flat',antialiased=False,rasterized=False,edgecolors='face',linewidth=0)
  ax.set_xlim(-12.5,11.5);ax.set_ylim(-11.5,12.5)
  if axes:
    ax.set(xticks=[-12,0,11],yticks=[-11,0,12],xlabel='u',ylabel='v');ax.tick_params(length=2,pad=1)
  else:
    ax.set_xticks([]);ax.set_yticks([])
  for s in ax.spines.values():
    s.set_visible(True);s.set_linewidth(.5);s.set_edgecolor('#777777')
  return im

def heading(fig,x,y,label,text):
  fig.text(x,y,f'({label}) {text}',fontsize=9,fontweight='bold',va='top')

def main_figure(z,stats):
  fig=plt.figure(figsize=(180/25.4,139/25.4));rect=lambda x,y,w,h:[x/180,y/139,w/180,h/139]
  cmap=plt.get_cmap('viridis').copy();cmap.set_bad('white');norm=LogNorm(1e-5,32,clip=True)
  heading(fig,4/180,135/139,'a','Spatial propagation of the organizer response')
  for j,t in enumerate(z['times_A']):
    ax=fig.add_axes(rect(9+28*j,99,23,23));im=mapplot(ax,z['D_example'][t],norm,cmap,axes=False,mask_zero=True);ax.set_title(f't = {t}',pad=3,fontsize=8.5);ax.plot(0,0,'+',c=ORANGE,ms=4,mew=.8)
    if j==0:
      ax.set(xticks=[-12,0,11],yticks=[-11,0,12],xlabel='u');ax.tick_params(labelsize=8,length=2,pad=1);ax.xaxis.labelpad=0;fig.text(2/180,110/139,'v',fontsize=8,ha='center')
  cax=fig.add_axes(rect(42,88,116,2.7));fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[1e-5,1e-3,.1,10]);cax.tick_params(labelsize=8,pad=1,length=2)
  fig.text(.56,77/139,r'Cellwise $\|\Delta\mathbf{h}_i\|_2$; white = exact zero',ha='center',fontsize=8)
  heading(fig,4/180,70/139,'b','Local anisotropy')
  ax=fig.add_axes(rect(17,20,36,39));order=[1,2,0,3];values=z['neighbor_responses'][:,order];means=values.mean(0);sd=values.std(0,ddof=1)
  ax.barh(range(4),means,color=BLUE,height=.65,xerr=sd,error_kw=dict(ecolor='black',capsize=2,lw=.8));ax.set(yticks=range(4),yticklabels=['West','North','East','South'],xlim=(0,1.18),xlabel=r'$d_i(1)$');ax.invert_yaxis();ax.xaxis.set_major_locator(MaxNLocator(3));ax.tick_params(length=2,pad=1)
  for k,mean in enumerate(means):
    ax.text(mean+sd[k]+.025,k,f'{mean:.3f}',va='center',fontsize=8)
  fig.text(17/180,62/139,'Mean ± SD; 64 pairs',fontsize=8)
  heading(fig,65/180,70/139,'c','Causal locality')
  ax=fig.add_axes(rect(76,20,39,39));a=np.ma.masked_equal(z['cone_max'],0);ax.pcolormesh(np.arange(-.5,25.5),np.arange(-.5,25.5),a,norm=norm,cmap=cmap,shading='flat',antialiased=False,edgecolors='face',linewidth=0);ax.plot([0,24],[0,24],c='black',ls='--',lw=1);ax.text(3,18,r'$d_{\rm T}=t$',fontsize=8,rotation=45);ax.set(xlabel='Time / updates',ylabel=r'Toroidal distance $d_{\rm T}$',xticks=[0,12,24],yticks=[0,12,24]);ax.tick_params(pad=1,length=2);ax.xaxis.labelpad=1;ax.yaxis.labelpad=1
  fig.text(76/180,62/139,'Maximum within each shell',fontsize=8)
  heading(fig,126/180,70/139,'d','Hidden organization')
  for j,(a,title) in enumerate([(z['target'],'Phenotype'),(z['root_D'],r'$\|F_{0,i}-W_i\|_2$')]):
    ax=fig.add_axes(rect(130+25*j,40,21,21));mapplot(ax,a,None if j==0 else norm,'gray_r' if j==0 else cmap);ax.set_title(title,fontsize=8,pad=3)
    if j:
      ax.contour(np.arange(-12,12),-np.arange(-12,12),shifted(z['target']),levels=[.5],colors='white',linewidths=.45)
  fig.text(130/180,34/139,f'{stats["root_white_hidden_count_eta1e3"]} / 556 white cells:',fontsize=8)
  fig.text(130/180,29/139,r'$\|F_{0,i}-W_i\|_2\geq10^{-3}$',fontsize=8)
  fig.text(130/180,21/139,f'{100*stats["root_energy_fraction_within_one_of_F"]:.1f}% of squared distance',fontsize=8)
  fig.text(130/180,16/139,'at F or one cell away',fontsize=8)
  export(fig,'Fig_2')

def axes_grid(rows=2,cols=2,height=119):
  fig,axes=plt.subplots(rows,cols,figsize=(180/25.4,height/25.4),constrained_layout=True,squeeze=False);return fig,axes

def line_metric(ax,rows,sigma,times,names,region='all'):
  for name in names:
    records=[get(rows,sigma=sigma,time=t,probe=name,region=region,phi='all') for t in times];y=np.array([float(r['mean_distance']) for r in records]);sd=np.array([float(r['mean_distance_sd']) for r in records]);ax.plot(times,y,'o-',ms=3,c=COLORS[name],label=NAMES[name]);ax.fill_between(times,y-sd,y+sd,color=COLORS[name],alpha=.13)
  ax.set(xscale='log',xlabel='Time / updates',ylabel='Position error / cells');ax.set_xticks(times);ax.set_xticklabels(times);ax.xaxis.set_minor_locator(NullLocator());ax.grid(alpha=.15)

def supplement1():
  rows=table('22_metrics.tsv');fig,axes=axes_grid(height=116);names=['MLP','Ridge','ShuffleRidge','Mean']
  for col,sigma in enumerate([0,10]):
    ax=axes[0,col];line_metric(ax,rows,sigma,[16,32,48,128],names);ax.set_title(f'({chr(97+col)}) Pooled-time probes; σθ={sigma}°');ax.legend(frameon=False,fontsize=8,ncol=2)
    ax=axes[1,col]
    for j,(region,color,label) in enumerate([('all',GRAY,'All cells'),('inside_F',BLUE,'F cells'),('outside_F',GREEN,'White target')]):
      rr=[get(rows,sigma=sigma,time=128,probe=name,region=region,phi='all') for name in names];y=[float(r['mean_distance']) for r in rr];sd=[float(r['mean_distance_sd']) for r in rr];ax.errorbar(np.arange(4)+(j-1)*.18,y,yerr=sd,fmt='o',markersize=3,c=color,capsize=2,label=label)
    ax.set(xticks=range(4),xticklabels=['MLP','Ridge','Shuffled','Constant'],ylabel='Position error / cells',title=f'({chr(99+col)}) Test regions at t=128; σθ={sigma}°');ax.legend(frameon=False,fontsize=8);ax.grid(axis='y',alpha=.15)
  export(fig,'Fig_S1',True)

def supplement2():
  time=table('23_metrics_time.tsv');background=table('23_metrics_background.tsv');radius=table('23_metrics_radius.tsv');cross=table('23_metrics_cross_time.tsv');times=[8,16,24,32,48,128];fig,axes=axes_grid(3,2,160)
  for col,sigma in enumerate([0,10]):
    ax=axes[0,col];line_metric(ax,time,sigma,times,['MLP','Ridge','Mean']);ax.set_title(f'({chr(97+col)}) Time-specific probes; σθ={sigma}°');ax.legend(frameon=False,fontsize=8,ncol=1,loc='lower left')
  ax=axes[1,0];conditions=[(0,32),(0,128),(10,32),(10,128)]
  for j,name in enumerate(['MLP','MLP_background','Mean']):
    rr=[get(background,sigma=s,time=t,probe=name,region='outside_F',phi='all') for s,t in conditions];ax.errorbar(np.arange(4)+(j-1)*.16,[float(r['mean_distance']) for r in rr],yerr=[float(r['mean_distance_sd']) for r in rr],fmt='o',ms=3,c=COLORS[name],capsize=2,label=NAMES[name])
  ax.set(xticks=range(4),xticklabels=['0°\n32','0°\n128','10°\n32','10°\n128'],xlabel='Angular SD / time',ylabel='Position error / cells',title='(c) Same white test cells');ax.legend(frameon=False,fontsize=8,ncol=1)
  ax=axes[1,1]
  for sigma,style in [(0,'-'),(10,'--')]:
    for name,color in [('MLP',PURPLE),('MLP_background',GREEN)]:
      rr=[get(radius,sigma=sigma,time=128,probe=name,radius=r) for r in ['0-2','3-4','5-6']];ax.errorbar(range(3),[float(r['mean_distance']) for r in rr],yerr=[float(r['mean_distance_sd']) for r in rr],fmt='o'+style,ms=3,color=color,capsize=2,label=f'{NAMES[name]}, {sigma}°')
  ax.set(xticks=range(3),xticklabels=['0–2','3–4','5–6'],xlabel='max(|u|,|v|) / cells',ylabel='Position error / cells',title='(d) White cells by radius; t=128');ax.legend(frameon=False,fontsize=8)
  vmin=min(float(r['mean_distance']) for r in cross);vmax=max(float(r['mean_distance']) for r in cross)
  for col,sigma in enumerate([0,10]):
    ax=axes[2,col];a=np.array([[float(get(cross,sigma=sigma,train_time=tr,test_time=te)['mean_distance']) for te in times] for tr in times]);im=ax.pcolormesh(np.arange(-.5,6.5),np.arange(-.5,6.5),a,vmin=vmin,vmax=vmax,cmap='magma',shading='flat',edgecolors='face',linewidth=0);ax.set(xticks=range(6),xticklabels=times,yticks=range(6),yticklabels=times,xlabel='Test time / updates',ylabel='Train time / updates',title=f'({chr(101+col)}) Cross-time MLP; σθ={sigma}°');fig.colorbar(im,ax=ax,label='Error / cells',shrink=.85,pad=.02)
  export(fig,'Fig_S2',True)

def supplement3(z):
  fig=plt.figure(figsize=(180/25.4,149/25.4),constrained_layout=True);gs=fig.add_gridspec(3,6,height_ratios=[1,1,1.5]);times=[8,16,24,32,48,128];vmax=max(z[f'spatial_s{s}_t{t}_MLP_mean_error'].max() for s in [0,10] for t in times)
  for row,sigma in enumerate([0,10]):
    for j,t in enumerate(times):
      ax=fig.add_subplot(gs[row,j]);im=ax.pcolormesh(np.arange(-6.5,7.5),np.arange(-6.5,7.5),z[f'spatial_s{sigma}_t{t}_MLP_mean_error'],vmin=0,vmax=vmax,cmap='magma',shading='flat',edgecolors='face',linewidth=0);ax.set_aspect('equal');ax.contour(np.arange(-6,7),np.arange(-6,7),z[f'spatial_s{sigma}_F_mask'],levels=[.5],colors='white',linewidths=.5);ax.set(xticks=[-6,0,6],yticks=[-6,0,6],title=f't={t}');ax.tick_params(labelsize=8,length=1,pad=1)
      if j==0:
        ax.set_ylabel(f'({chr(97+row)}) σθ={sigma}°\nv / cells')
      else:
        ax.tick_params(labelleft=False)
      if row==1:
        ax.set_xlabel('u / cells')
  fig.colorbar(im,ax=fig.axes[:12],orientation='horizontal',shrink=.65,pad=.04,label='Mean cellwise position error / cells')
  for col,sigma in enumerate([0,10]):
    limit=max(8,int(np.ceil(max(abs(z[f'spatial_s{s}_t128_representative_pred']).max() for s in [0,10])/2))*2+1)
    ax=fig.add_subplot(gs[2,3*col:3*col+3]);uv=z[f'spatial_s{sigma}_true_uv'];pred=z[f'spatial_s{sigma}_t128_representative_pred'];ax.scatter(uv[...,0],uv[...,1],s=3,c=GRAY,alpha=.4);ax.quiver(uv[...,0],uv[...,1],pred[...,0]-uv[...,0],pred[...,1]-uv[...,1],angles='xy',scale_units='xy',scale=1,color=BLUE,width=.003);ax.plot([-6,6,6,-6,-6],[-6,-6,6,6,-6],c=GRAY,lw=.5);ax.set(xlim=(-limit,limit),ylim=(-limit,limit),aspect='equal',xlabel='u / cells',ylabel='v / cells',title=f'({chr(99+col)}) True → decoded; σθ={sigma}°, t=128')
  fig.suptitle('(a,b) Spatial error maps of time-specific MLP probes',fontsize=9,fontweight='bold')
  export(fig,'Fig_S3',True)

def profiles(a,distance):
  ds=np.unique(distance);return ds,np.array([np.median(a[:,distance==d],axis=1) for d in ds]).T,np.array([a[:,distance==d].mean(1) for d in ds]).T,np.array([np.quantile(a[:,distance==d],[.1,.9],axis=1) for d in ds]).transpose(2,0,1)

def supplement4(z):
  fig,axes=axes_grid(3,2,159);a=z['localization_paired_f32_D'];b=z['localization_paired_f64_D'];reference=json.loads((HERE/'data/34_summary.json').read_text())['reference']
  for ax,metric,title,label in [(axes[0,0],'F_manhattan','Distance from F (Manhattan)','a'),(axes[0,1],'F_euclidean','Distance from F (Euclidean)','b'),(axes[1,0],'seed_manhattan','Distance from organizer','c')]:
    x,med,mean,q=profiles(a,z['geometry_'+metric]);ax.fill_between(x,q[:,:,0].mean(0),q[:,:,1].mean(0),color=BLUE,alpha=.15,label='Cell 10–90% range');ax.plot(x,med.mean(0),c=BLUE,label='Mean run median');ax.plot(x,mean.mean(0),c=ORANGE,ls='--',label='Mean run mean');xx,mm,_,_=profiles(b,z['geometry_'+metric]);ax.plot(xx,mm.mean(0),c='black',ls=':',label='Float64 (n=8)');ax.axhline(reference['primary_floor32_L2'],c=GRAY,lw=.8,ls='-.',label='Float32 control floor');ax.set(yscale='log',xlabel='Toroidal distance / cells',ylabel=r'$D_i$ / cell L2',title=f'({label}) {title}');ax.legend(frameon=False,fontsize=8)
  ax=axes[1,1];energy=table('34_energy_localization.tsv')
  for name,color,style in [('paired_f32',BLUE,'-'),('paired_f64','black','--')]:
    rr=[r for r in energy if r['reference']==name];ax.plot([float(r['distance']) for r in rr],[float(r['mean_fraction']) for r in rr],style,c=color,label=name.replace('paired_',''))
  ax.set(xlabel='Manhattan distance from F / cells',ylabel=r'Cumulative fraction of $\sum_i D_i^2$',ylim=(0,1.02),title='(d) Squared-distance localization');ax.legend(frameon=False,fontsize=8)
  ax=axes[2,0];rays=table('34_directional_profiles.tsv')
  for direction,color in zip(['+u','-u','+v','-v'],[BLUE,ORANGE,GREEN,PURPLE]):
    rr=[r for r in rays if r['reference']=='paired_f32' and r['direction']==direction];ax.plot([int(r['seed_distance']) for r in rr],[float(r['mean_D']) for r in rr],c=color,label=direction)
  ax.set(yscale='log',xlabel='Distance on cardinal ray / cells',ylabel=r'$D_i$ / cell L2',title='(e) Direction-specific decay');ax.legend(frameon=False,fontsize=8,ncol=2)
  ax=axes[2,1];fits=json.loads((HERE/'data/34_decay_primary.json').read_text());rr=[r for r in fits if r['reference']=='paired_f64' and r['metric']=='F_manhattan']
  for r,color in zip(rr,[BLUE,ORANGE,GREEN]):
    if r['fit']:
      ax.plot(r['x'],r['fit']['predicted_D'],'--',c=color,label=r['model'].replace('_',' '))
  if rr:
    ax.plot(rr[0]['x'],rr[0]['D'],'ko',ms=2.5,label='Run-mean shell median')
  ax.set(yscale='log',xlabel='Manhattan distance from F / cells',ylabel=r'$D_i$ / cell L2',title='(f) Descriptive decay fits; float64');ax.legend(frameon=False,fontsize=8)
  export(fig,'Fig_S4',True)

def supplement5(z):
  fig,axes=axes_grid(3,2,157);t=np.arange(49);colors=[BLUE,ORANGE,GREEN,PURPLE];responses=z['neighbor_responses'][:,[1,2,0,3]];ax=axes[0,0]
  for j in range(4):
    ax.scatter(j+np.linspace(-.12,.12,64),responses[:,j],s=4,c=[ORANGE,GREEN,BLUE,PURPLE][j],alpha=.45);ax.errorbar(j,responses[:,j].mean(),yerr=responses[:,j].std(ddof=1),fmt='_',ms=10,c='black',capsize=2)
  ax.set(xticks=range(4),xticklabels=['West','North','East','South'],ylabel=r'$d_i(1)$',title='(a) Individual first-neighbor responses')
  ax=axes[0,1]
  for j,direction in enumerate(['East','West','North','South']):
    values=z['ray_D'][:13,:,j,0];m=values.mean(1);sd=values.std(1,ddof=1);ax.plot(range(13),m,c=colors[j],label=direction);ax.fill_between(range(13),np.maximum(0,m-sd),m+sd,color=colors[j],alpha=.12)
  ax.set(xlabel='Time / updates',ylabel=r'Neighbor $d_i(t)$',title='(b) Neighbor dynamics: mean ± SD');ax.legend(frameon=False,ncol=2,fontsize=8)
  ax=axes[1,0];a=z['whole_L2'][:49]
  for i in range(64):
    ax.plot(t,a[:,i],c=BLUE,alpha=.1,lw=.5)
  ax.plot(t,a.mean(1),c='black');ax.set(xlabel='Time / updates',ylabel=r'Whole-grid $\|\Delta H\|_2$',title='(c) All 64 paired trajectories')
  ax=axes[1,1];D=z['cohort_D'];count=(D>=1e-3).sum((2,3));ax.fill_between(t,np.quantile(count,.05,axis=0),np.quantile(count,.95,axis=0),color=BLUE,alpha=.2,label='Replicate 5–95%');ax.plot(t,count.mean(0),c=BLUE,label='Mean');ax.set(xlabel='Time / updates',ylabel=r'Cells with $d_i\geq10^{-3}$',title='(d) Spatial extent of the response');ax.legend(frameon=False,fontsize=8)
  ax=axes[2,0];mismatch=z['binary_mismatch_count'][:49];ax.fill_between(t,mismatch.min(1),mismatch.max(1),color=ORANGE,alpha=.2,label='Min–max');ax.plot(t,mismatch.mean(1),c=ORANGE,label='Mean');ax.set(xlabel='Time / updates',ylabel='Different binary cells / 576',title='(e) Visible phenotype response');ax.legend(frameon=False,fontsize=8)
  ax=axes[2,1];front=z['front'][0,1,:,:12].astype(float);front[front<0]=np.nan
  for i in range(64):
    ax.plot(range(12),front[i],c=BLUE,alpha=.08,lw=.5)
  lo,med,hi=np.nanquantile(front,[.05,.5,.95],axis=0);ax.fill_between(range(12),lo,hi,color=BLUE,alpha=.16);ax.plot(range(12),med,c=BLUE,label='Median, 5–95%');ax.plot(range(12),range(12),'k--',label='Earliest causal time');ax.set(xlabel='Toroidal distance / cells',ylabel='First half-shell crossing / updates',title=r'(f) Threshold front: $d_i\geq10^{-3}$');ax.legend(frameon=False,fontsize=8)
  export(fig,'Fig_S5',True)

def main():
  z={k:v for k,v in np.load(HERE/'figure_data.npz').items()};stats=json.loads((HERE/'provenance.json').read_text());main_figure(z,stats)
  for f in [supplement1,supplement2]:
    f()
  for f in [supplement3,supplement4,supplement5]:
    f(z)
  files=[p for p in HERE.glob('Fig_2.*')]+list((HERE/'supplementary').glob('Fig_S*.*'))
  (HERE/'figure_manifest.json').write_text(json.dumps(dict(width_mm=180,panels='(a),(b),...',source_archive_sha256=stats['archive_SHA256'],outputs={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},all_original_measurements=True,no_simulation_or_fit_in_plotting=True),indent=2)+'\n',encoding='utf-8')
  print('Main figure and five supplementary figures exported')

if __name__=='__main__':
  main()
