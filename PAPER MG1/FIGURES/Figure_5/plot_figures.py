"""Vector Figure5 and supplementary S11--S14, from archived arrays only."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import QuadMesh
from matplotlib.ticker import NullLocator
HERE=Path(__file__).resolve().parent
BLUE='#24658b';ORANGE='#d87923';GREEN='#3c8b75';GRAY='#888888'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.1,'path.simplify':True})
def export(fig,name,supp=False):
 folder=HERE/('supplementary' if supp else '');folder.mkdir(exist_ok=True)
 for ax in fig.axes:
  for a in ax.collections:
   a.set_rasterized(False)
   if isinstance(a,QuadMesh):a.set_edgecolor('face');a.set_linewidth(.05)
 for ext in ['pdf','svg','png']:fig.savefig(folder/f'{name}.{ext}',dpi=300,facecolor='white')
 plt.close(fig)
def timeaxis(ax,end):
 ax.set_xscale('symlog',linthresh=1);ticks=[0,10,100,10000] if end==10000 else [0,10,1000,100000]
 ax.set_xlim(0,end);ax.set_xticks(ticks);ax.set_xticklabels([str(t) for t in ticks]);ax.xaxis.set_minor_locator(NullLocator());ax.tick_params(axis='x',labelsize=7)
def maskplot(ax,mask):
 ax.set(xlim=(-12.5,11.5),ylim=(-11.5,12.5),aspect='equal');ax.set_xticks([]);ax.set_yticks([])
 for r,c in np.argwhere(mask):
  u=(int(c)+12)%24-12;v=-((int(r)+12)%24-12);ax.add_patch(Rectangle((u-.5,v-.5),1,1,fc='black',ec='black',lw=.05))
 for s in ax.spines.values():s.set_visible(True);s.set_color('#aaaaaa');s.set_linewidth(.5)
def positive(values):return np.ma.masked_less_equal(values,0)
def spectrum(ax,values,color,title):
 phi=np.linspace(0,2*np.pi,400);ax.plot(np.cos(phi),np.sin(phi),c=GRAY,lw=.7);ax.scatter(values.real,values.imag,s=1,c=color,alpha=.5,edgecolors='none');ax.set(aspect='equal',xlim=(-1.05,1.05),ylim=(-1.05,1.05),xticks=[-1,0,1],yticks=[-1,0,1],xlabel='Re λ',ylabel='Im λ',title=title);ax.tick_params(length=2,pad=1,labelsize=7);ax.xaxis.labelpad=1;ax.yaxis.labelpad=0

def mainplot(z):
 H=232;fig=plt.figure(figsize=(180/25.4,H/25.4));rect=lambda x,y,w,h:[x/180,y/H,w/180,h/H]
 def head(x,y,text):fig.text(x/180,y/H,text,va='top',weight='bold',fontsize=9)
 head(4,229,'(a) Two coexisting fixed points')
 limit=max(abs(z['W']).max(),abs(z['F']).max())
 for name,x,color,res in [('W',7,BLUE,z['residual_RMS'][0]),('F',95,ORANGE,z['residual_RMS'][1])]:
  ax=fig.add_axes(rect(x,191,24,24));maskplot(ax,np.zeros((24,24),bool) if name=='W' else z['target']);ax.set_title(name+' phenotype',color=color,fontsize=8,pad=3)
  ax=fig.add_axes(rect(x+37,185,32,35));im=ax.pcolormesh(np.arange(17)-.5,np.arange(577)-.5,z[name].reshape(576,16),cmap='RdBu_r',vmin=-limit,vmax=limit,shading='flat');ax.set_ylim(575.5,-.5);ax.set(xticks=[0,7,15],xticklabels=[1,8,16],yticks=[0,575],yticklabels=[0,575],xlabel='State component',ylabel='Cell index');ax.tick_params(pad=1,length=2,labelsize=7);ax.xaxis.labelpad=1;ax.yaxis.labelpad=1
  fig.text((x+9)/180,177/H,f'R = {res:.2e}',color=color,fontsize=7.5)
 cax=fig.add_axes(rect(169,185,1.7,35));cb=fig.colorbar(im,cax=cax,ticks=[-3,0,3]);cb.ax.tick_params(pad=1,length=1,labelsize=7)
 head(4,168,'(b) Two stabilization scales');head(94,168,'(c) Original PCA: shared development')
 t=z['trajectory_times'];ax=fig.add_axes(rect(15,146,62,14));ax2=fig.add_axes(rect(15,120,62,22))
 for i in range(8):
  ax.scatter(t,z['trajectory_errors'][:,i],s=4,c=np.where(z['trajectory_errors'][:,i]==0,GREEN,GRAY),alpha=.6,edgecolors='none');ax2.plot(t,positive(z['trajectory_RMS'][:,i]),'o',ms=1.8,color=ORANGE,alpha=.55)
  zeros=z['trajectory_RMS'][:,i]==0
  if zeros.any():ax2.plot(t[zeros],np.zeros(zeros.sum()),'v',ms=3,color=ORANGE,transform=ax2.get_xaxis_transform(),clip_on=False)
 for axis in [ax,ax2]:timeaxis(axis,10000);axis.set_xlim(0,13000);axis.axvspan(16,32,color=GREEN,alpha=.12);axis.axvline(32,color=GREEN,lw=.6,ls=':')
 ax.set(ylabel='Hamming',ylim=(-1,23),yticks=[0,20]);ax.tick_params(axis='x',labelbottom=False);ax.yaxis.labelpad=1
 ax2.set(yscale='log',ylim=(1e-18,3),ylabel='RMS to F*',xlabel='Time t (updates)',yticks=[1e-16,1e-8,1]);ax2.yaxis.set_minor_locator(NullLocator());ax2.yaxis.labelpad=1;ax2.xaxis.labelpad=1
 ax=fig.add_axes(rect(106,122,64,38));scores=z['pca_scores'];v=z['pca_variance']*100
 for i in range(8):
  for j in range(len(t)-1):
   good=(z['trajectory_errors'][j:j+2,i]==0).all();ax.plot(scores[j:j+2,i,0],scores[j:j+2,i,1],color=GREEN if good else GRAY,lw=.6,alpha=.6)
  good=z['trajectory_errors'][:,i]==0;ax.scatter(scores[~good,i,0],scores[~good,i,1],c=GRAY,s=4,alpha=.5);ax.scatter(scores[good,i,0],scores[good,i,1],c=GREEN,s=5,alpha=.5)
 ax.plot(*z['pca_F'],'*',ms=6,c=ORANGE,zorder=4);ax.annotate('F*',z['pca_F'],xytext=(4,4),textcoords='offset points',fontsize=8,color=ORANGE);ax.set(xlabel=f'PC 1 ({v[0]:.2f}%)',ylabel=f'PC 2 ({v[1]:.2f}%)');ax.xaxis.labelpad=1;ax.yaxis.labelpad=1;ax.tick_params(pad=1,labelsize=7)
 head(4,110,'(d) Residual PCA: individual deviations');head(94,110,'(e) Microscopic individuality')
 rz=np.load(HERE/'Residual_PCA/residual_analysis.npz');assert np.array_equal(rz['times'],t);rs=rz['residual_scores'];rv=rz['residual_variance_ratio']*100;colors=plt.get_cmap('tab10').colors
 ax=fig.add_axes(rect(15,65,62,33));handles=[]
 for i in range(8):
  line,=ax.plot(rs[:,i,0],rs[:,i,1],'-o',c=colors[i],lw=.75,ms=1.7,alpha=.85,label=str(i));handles.append(line)
  for tj,marker,ms in [(0,'o',3.5),(16,'D',3),(10000,'s',2.5)]:
   j=list(t).index(tj);ax.plot(rs[j,i,0],rs[j,i,1],marker=marker,ms=ms,mfc='white' if tj==0 else colors[i],mec=colors[i],mew=.7,zorder=3)
 ax.axhline(0,color='#cccccc',lw=.4,zorder=0);ax.axvline(0,color='#cccccc',lw=.4,zorder=0);ax.plot(0,0,'+',c='black',ms=5,zorder=5);ax.set(xlabel=f'Residual PC 1 ({rv[0]:.2f}%)',ylabel=f'Residual PC 2 ({rv[1]:.2f}%)');ax.tick_params(labelsize=7,pad=1);ax.xaxis.labelpad=1;ax.yaxis.labelpad=1;ax.margins(.1)
 fig.legend(handles,[str(i) for i in range(8)],loc='upper center',bbox_to_anchor=(46/180,104/H),ncol=8,frameon=False,fontsize=7,handlelength=1,handletextpad=.2,columnspacing=.7,borderpad=0)
 ax=fig.add_axes(rect(108,65,67,35));V=rz['V'];reference=rz['ulp_squared_scale'][-1];valid=V>0
 ax.plot(t[valid],V[valid],':',c=BLUE,lw=.7,alpha=.6);ax.scatter(t[valid],V[valid],s=9,c=BLUE,zorder=3);ax.axhline(reference,c=GRAY,ls='--',lw=.6,label='Late one-ULP² reference')
 ax.set(xscale='symlog',yscale='log',xlim=(-.15,14000),ylim=(V[valid].min()*.12,V.max()*100),xlabel='Time t (updates)',ylabel='V(t)',yticks=[1e-30,1e-20,1e-10,1]);ax.set_xticks([0,10,1000,10000]);ax.set_xticklabels(['0','10','1000','10000']);ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator());ax.tick_params(labelsize=7,pad=1);ax.xaxis.labelpad=1;ax.yaxis.labelpad=1
 ax.annotate('t=16: +80.8%',(16,V[list(t).index(16)]),xytext=(.04,.73),textcoords='axes fraction',fontsize=7,color=BLUE,arrowprops=dict(arrowstyle='-',color=BLUE,lw=.6));ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,.1),fontsize=7,handlelength=1.5,borderpad=.1)
 if (~valid).any():ax.plot(t[~valid],np.zeros((~valid).sum()),'v',c=BLUE,transform=ax.get_xaxis_transform(),clip_on=False)
 head(4,52,'(f) Complete linear stability spectra');head(106,52,'(g) Nonlinear return to the same root')
 for name,x,values,color,rho in [('W',10,z['W_eigenvalues'].ravel(),BLUE,z['rhos'][0]),('F',54,z['F_eigenvalues'],ORANGE,z['rhos'][1])]:
  ax=fig.add_axes(rect(x,9,33,34));spectrum(ax,values,color,f'{name}: ρ={rho:.6f}')
 ax=fig.add_axes(rect(117,9,59,34))
 for name,color in [('W',BLUE),('F0',ORANGE)]:
  n=int(z[name+'__control']);random=z[name+'__random'];values=z[name+'__RMS']
  for i in range(n):ax.plot(np.arange(4097),positive(values[:,i]),color=color,lw=.5,alpha=.42,ls='-' if random[i] else '--')
  ax.plot([],[],color=color,label=f'{"F" if name=="F0" else "W"}: {n}/{n} returned')
 ax.axhline(1e-10,color=GRAY,lw=.65,ls=':');ax.set(yscale='log',ylim=(1e-18,1e-2),xlim=(0,4096),xlabel='Time after perturbation',ylabel='RMS to same root',xticks=[0,2048,4096],yticks=[1e-16,1e-10,1e-4]);ax.tick_params(labelsize=7,pad=1);ax.legend(frameon=False,fontsize=7,loc='upper right',handlelength=1.5);ax.yaxis.set_minor_locator(NullLocator());ax.xaxis.labelpad=1;ax.yaxis.labelpad=1
 export(fig,'Fig_5')

def supp11(z):
 fig,a=plt.subplots(2,2,figsize=(180/25.4,140/25.4),constrained_layout=True);ks=np.fft.fftshift(np.fft.fftfreq(24)*24);rho=np.fft.fftshift(z['W_rho']);ax=a[0,0];im=ax.pcolormesh(np.arange(-12.5,12.5),np.arange(-12.5,12.5),rho,cmap='viridis',shading='flat');ax.set(aspect='equal',xlabel='Signed Fourier index nx',ylabel='Signed Fourier index ny',title='(a) Spectral radius in all 576 wavevectors');fig.colorbar(im,ax=ax,label='ρ(k)')
 nx,ny=np.meshgrid(np.fft.fftfreq(24)*24,np.fft.fftfreq(24)*24);radius=np.sqrt(nx*nx+ny*ny);a[0,1].scatter(np.repeat(radius.ravel(),16),abs(z['W_eigenvalues']).ravel(),s=2,c=BLUE,alpha=.25,edgecolors='none');a[0,1].set(xlabel='Wavevector index magnitude',ylabel='Eigenvalue modulus',title='(b) All 9216 Fourier eigenvalues',ylim=(0,1));a[0,1].axhline(1,c=GRAY,ls='--')
 for ax,title,values in [(a[1,0],'(c) ky=0; 16 modulus ranks',z['W_eigenvalues'][0]),(a[1,1],'(d) kx=0; 16 modulus ranks',z['W_eigenvalues'][:,0])]:
  for j in range(16):ax.plot(ks,np.fft.fftshift(abs(values[:,j])),'.-',ms=2,lw=.6,alpha=.7,c=BLUE)
  ax.set(xlabel='Signed wavevector index',ylabel='Eigenvalue modulus',title=title,ylim=(0,1));ax.axhline(1,c=GRAY,ls='--')
 export(fig,'Fig_S11',True)
def supp12(z):
 fig,a=plt.subplots(2,2,figsize=(180/25.4,140/25.4),constrained_layout=True);ax=a[0,0];ax.scatter(range(9),z['residual_RMS'],c=[BLUE]+[ORANGE]*8,s=15);ax.set(yscale='log',xticks=range(9),xticklabels=['W']+[f'F{i}' for i in range(8)],ylabel='Fixed-point residual RMS',title='(a) Full 9216D residuals')
 ax=a[0,1];im=ax.pcolormesh(np.arange(9)-.5,np.arange(9)-.5,z['pair_RMS']*1e16,cmap='viridis',shading='flat');ax.set(aspect='equal',xticks=range(8),yticks=range(8),xlabel='F candidate ID',ylabel='F candidate ID',title='(b) Pairwise root distance');ax.set_ylim(7.5,-.5);fig.colorbar(im,ax=ax,label='Component RMS × 10¹⁶')
 ax=a[1,0]
 for name,color in [('W',BLUE),('F0',ORANGE)]:
  values=z[name+'__relu_abs'];ax.plot(values,np.arange(1,len(values)+1)/len(values),c=color,label='F' if name=='F0' else 'W')
 ax.set(xscale='log',xlabel='Absolute ReLU preactivation',ylabel='Empirical cumulative fraction',title='(c) Distance to ReLU switching surfaces');ax.legend(frameon=False)
 checks=json.loads((HERE/'data/35_derivative_checks.json').read_text());ax=a[1,1]
 for name,color in [('W',BLUE),('F0',ORANGE)]:
  for direction,ls in [('random','-'),('localized','--')]:
   rows=[r for r in checks[name] if r['direction']==direction];ax.plot([r['eps'] for r in rows],[r['FD_relative'] for r in rows],'o',c=color,ms=3,label=f'{name}, {direction}');ax.plot([r['eps'] for r in rows],[r['FD_relative'] for r in rows],c=color,ls=ls,lw=.8)
 ax.set(xscale='log',yscale='log',xlabel='Central-difference step ε',ylabel='Relative derivative error',title='(d) Independent derivative checks');ax.legend(frameon=False,fontsize=6.5)
 export(fig,'Fig_S12',True)
def supp13(z):
 fig,a=plt.subplots(2,2,figsize=(180/25.4,140/25.4),constrained_layout=True);colors=['#777777',BLUE,ORANGE]
 for col,name in enumerate(['W','F0']):
  amps=z[name+'__amplitude'];random=z[name+'__random'];ax=a[0,col];ax2=a[1,col]
  for amp,color in zip([1e-7,1e-5,1e-3],colors):
   select=random&(amps==amp);assert select.sum()==8;nonlinear=z[name+'__RMS'][:129,select];linear=z[name+'__linear_RMS'][:129,select]
   ax.plot(np.arange(129),nonlinear.mean(1),c=color,label=f'RMS₀={amp:g}');ax.plot(np.arange(129),linear.mean(1),c=color,ls='--')
   errors=z[name+'__linear_relative_error'][:129,select];valid=nonlinear>1e-13;masked=np.where(valid,errors,np.nan);count=np.sum(valid,1);mean=np.divide(np.nansum(masked,1),count,out=np.full(129,np.nan),where=count>0);ax2.plot(np.arange(129),positive(mean),c=color,label=f'RMS₀={amp:g}')
  title='F' if name=='F0' else 'W';ax.set(yscale='log',xlabel='Time after perturbation',ylabel='Mean RMS distance',title=f'({chr(97+col)}) {title}: nonlinear solid, linear dashed');ax.legend(frameon=False,fontsize=7)
  ax2.set(yscale='log',xlabel='Time after perturbation',ylabel='Mean relative vector error',title=f'({chr(99+col)}) {title}: resolvable nonlinear signals only');ax2.legend(frameon=False,fontsize=7)
 export(fig,'Fig_S13',True)
def supp14(z):
 fig,a=plt.subplots(2,2,figsize=(180/25.4,140/25.4),constrained_layout=True);t=z['long_t'];e=z['long_errors'];ax=a[0,0];ax.plot(t,e.mean(1),c=ORANGE,label='Mean; n=64');ax.fill_between(t,e.min(1),e.max(1),color=ORANGE,alpha=.2,label='Full organism range');timeaxis(ax,100000);ax.set(ylabel='F Hamming error / 576',xlabel='Absolute time t',title='(a) All 64 remain correct after confirmation');ax.legend(frameon=False,fontsize=7)
 tt=z['hidden_t'];select=tt>=max(z['confirmations']);tt=tt[select]
 for ax,key,title,ylabel in [(a[0,1],'hidden_step','(b) Microscopic single-update motion','Step component RMS'),(a[1,0],'hidden_drift','(c) Drift from each confirmation state','Component RMS to confirmation')]:
  values=z[key][select];q=np.quantile(values,[.1,.5,.9],axis=1);ax.plot(tt,positive(q[1]),c=ORANGE);ax.fill_between(tt,positive(q[0]),positive(q[2]),color=ORANGE,alpha=.18);timeaxis(ax,100000);ax.set(yscale='log',xlabel='Absolute time t',ylabel=ylabel,title=title)
 ax=a[1,1];selected=t>=max(z['confirmations']);v=z['long_margin'][selected];q=np.quantile(v,[.1,.5,.9],axis=1);ax.plot(t[selected],q[1],c=GREEN,label='Median and 10–90%');ax.fill_between(t[selected],q[0],q[2],color=GREEN,alpha=.18);ax.plot(t[selected],v.min(1),c=GRAY,ls=':',label='Minimum over organisms');ax.axhline(0,c='black',lw=.6);timeaxis(ax,100000);ax.set(xlabel='Absolute time t',ylabel='Minimum correct readout margin',title='(d) Positive phenotype margins');ax.legend(frameon=False,fontsize=7)
 export(fig,'Fig_S14',True)
def main():
 z=dict(np.load(HERE/'figure_data.npz'));mainplot(z)
 p=HERE/'figure_manifest.json';meta=json.loads(p.read_text());meta.update(panels=7,panel_order=['fixed points','two stabilization scales','original PCA','residual PCA','V(t)','complete spectra','nonlinear return'],width_mm=180,height_mm=232,residual_source_sha256=hashlib.sha256((HERE/'Residual_PCA/residual_analysis.npz').read_bytes()).hexdigest())
 for ext in ['pdf','svg','png']:meta['outputs']['Fig_5.'+ext]=hashlib.sha256((HERE/('Fig_5.'+ext)).read_bytes()).hexdigest()
 p.write_text(json.dumps(meta,indent=2)+'\n');print('Exported seven-panel Figure5; supplementary graphics retained.')
if __name__=='__main__':main()
