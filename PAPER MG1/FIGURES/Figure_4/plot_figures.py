"""Scientific vector plots from archived arrays only."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator,ScalarFormatter
HERE=Path(__file__).resolve().parent
BLUE='#24658b';ORANGE='#d87923';GREEN='#3c8b75';PURPLE='#89599d';GRAY='#777777';COLORS=[BLUE,ORANGE,GREEN,PURPLE,GRAY]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.2,'path.simplify':False})
def export(fig,name,supp=False):
 folder=HERE/('supplementary' if supp else '');folder.mkdir(exist_ok=True)
 for ext in ['pdf','svg','png']:fig.savefig(folder/f'{name}.{ext}',dpi=300,facecolor='white')
 plt.close(fig)
def grid(ax,mask,pulse=False):
 ax.set(xlim=(-12.5,11.5),ylim=(-11.5,12.5),aspect='equal');ax.set_xticks([]);ax.set_yticks([])
 for r,c in np.argwhere(mask):
  u=(int(c)+12)%24-12;v=-((int(r)+12)%24-12);ax.add_patch(Rectangle((u-.5,v-.5),1,1,fc='black',ec='black',lw=.05))
 if pulse:ax.add_patch(Rectangle((-.5,-.5),1,1,fill=False,ec=ORANGE,lw=1))
 for s in ax.spines.values():s.set_visible(True);s.set_color('#999999');s.set_linewidth(.5)
def semitime(ax,max_t=1024):
 ax.set_xscale('symlog',linthresh=1);ax.set_xlim(0,max_t);ticks=[0,1,10,100,1000] if max_t<=1024 else [0,1,10,100,1000,10000]
 ax.set_xticks(ticks);ax.set_xticklabels([str(v) for v in ticks]);ax.xaxis.set_minor_locator(NullLocator());ax.tick_params(axis='x',labelsize=7)
def energy(ax,t,values,color,label,ls='-'):
 assert np.all(values>0)
 q=np.quantile(values,[.1,.5,.9],axis=1);ax.plot(t,q[1],c=color,ls=ls,label=label);ax.fill_between(t,q[0],q[2],color=color,alpha=.14)
def mainplot(z):
 H=165;fig=plt.figure(figsize=(180/25.4,H/25.4));rect=lambda x,y,w,h:[x/180,y/H,w/180,h/H]
 fig.text(4/180,161/H,'(a) Same stimulus, different outcomes',weight='bold',fontsize=9,va='top')
 for j,title in enumerate(['Before pulse','Pulse; τ = 0','τ = 10','τ = 40']):fig.text((30+38*j+13.5)/180,150/H,title,ha='center',fontsize=8.5)
 for row,age in enumerate([0,16]):
  y=116-33*row;fig.text(4/180,(y+13.5)/H,f'T = {age}',fontsize=8.5,va='center')
  for j,mask in enumerate(z[f'age{age}_add_f32__frames']):
   ax=fig.add_axes(rect(30+38*j,y,27,27));grid(ax,mask,j==1)
   if j<3:fig.text((62+38*j)/180,(y+13.5)/H,'→',ha='center',va='center',fontsize=10)
 for x,title in [(4,'(b) Developmental competence'),(65,'(c) Hidden maturation'),(126,'(d) Organizer response')]:fig.text(x/180,76/H,title,fontsize=9,weight='bold',va='top')
 ax=fig.add_axes(rect(20,21,35,47));x=np.arange(10);p=z['competence_counts']/64;ci=z['competence_ci'];ax.errorbar(x,p,yerr=np.stack((p-ci[:,0],ci[:,1]-p)),fmt='o',ms=3,c=BLUE,capsize=2)
 ax.set(xticks=x,xticklabels=z['ages'],yticks=[0,.5,1],yticklabels=['0%','50%','100%'],ylim=(-.06,1.18),xlim=(-.6,9.6),ylabel='F formation success');ax.tick_params(axis='x',rotation=50,labelsize=7,pad=1);ax.tick_params(axis='y',pad=1)
 ax.text(4.5,1.08,'64/64 at T=0,1',ha='center',fontsize=7)
 ax.text(5.4,.12,'0/64 at each\ntested T ≥ 4',ha='center',fontsize=7,color=BLUE)
 fig.text(34/180,5/H,'Tissue age T (discrete conditions)',ha='center',fontsize=8)
 ax=fig.add_axes(rect(75,21,40,47));values=z['maturation_norm'];m=values.mean(1);sd=values.std(1,ddof=1);ax.plot(z['maturation_t'],m,c=BLUE,label='Mean ± SD; n=64');ax.fill_between(z['maturation_t'],m-sd,m+sd,color=BLUE,alpha=.2);ax.axhline(np.linalg.norm(z['root']),c=GRAY,ls='--',lw=.9,label='White fixed point');semitime(ax,10000);ax.set_xticks([0,1,10,100,10000]);ax.set_xticklabels(['0','1','10','100','10000']);ax.set(ylabel='Norm of spatial mean state',xlabel='Tissue age T',ylim=(0,10.5));ax.legend(frameon=False,loc='lower right',fontsize=6.8,handlelength=1.2)
 ax=fig.add_axes(rect(137,21,39,47));energy(ax,z['early64_t'],z['early64_energy'],BLUE,'T=0; n=4, float64');energy(ax,np.arange(1025),z['age10000_add_f64__energy'][:1025],ORANGE,'T=10,000; n=8, float64');ax.set(yscale='log',xlim=(0,1024),ylim=(1e-28,1e5),xlabel='Time after pulse τ',ylabel='Squared response S(τ;T)',xticks=[0,512,1024],yticks=[1e-24,1e-16,1e-8,1,1e4]);ax.legend(frameon=False,fontsize=6.7,loc='upper right',handlelength=1.2,handletextpad=.3);ax.yaxis.set_minor_locator(NullLocator());ax.grid(axis='y',alpha=.12)
 export(fig,'Fig_4')
def controls(ax,z,names,labels,title,ns=None):
 for j,(name,label) in enumerate(zip(names,labels)):
  values=z[name+'__energy'][:1025];values=values[:,:ns] if ns else values
  energy(ax,np.arange(1025),values,COLORS[j%5],label)
 semitime(ax);ax.set(yscale='log',xlabel='Time after pulse τ',ylabel='Squared response S',title=title);ax.legend(frameon=False,fontsize=7,loc='lower left');ax.grid(alpha=.12);ax.yaxis.set_minor_locator(NullLocator())
 ax.text(.98,.96,'No exact F by τ=1024',ha='right',va='top',transform=ax.transAxes,fontsize=7)
def supp9(z):
 fig,axes=plt.subplots(2,2,figsize=(180/25.4,142/25.4),constrained_layout=True)
 names=['age512_add_f32','age512_replace_f32','age10000_add_f32','age10000_replace_f32'];labels=['T=512, add','T=512, replace','T=10,000, add','T=10,000, replace'];controls(axes[0,0],z,names,labels,'(a) Entire organizer-state replacement')
 names=['dose0.5_age10000_f32','dose1_age10000_f32','age10000_add_f32','dose3_age10000_f32','dose4_age10000_f32'];controls(axes[0,1],z,names,['a=0.5','a=1','a=2 (reused)','a=3','a=4'],'(b) Additive pulse amplitude; T=10,000',8)
 names=['age10000_add_f32','noise0.01_age10000_f32','noise0.05_age10000_f32'];controls(axes[1,0],z,names,[r'$\sigma_{\mathrm{noise}}=0$ (reused)',r'$\sigma_{\mathrm{noise}}=0.01$',r'$\sigma_{\mathrm{noise}}=0.05$'],'(c) Weak noise before pulse; T=10,000',8)
 controls(axes[1,1],z,['uniform_root_add_f64','uniform_root_replace_f64'],['Add; one deterministic field','Replace; 8 organizer vectors'],'(d) Homogeneous white fixed point')
 export(fig,'Fig_S9',True)
def supp10(z):
 fig,axes=plt.subplots(2,2,figsize=(180/25.4,142/25.4),constrained_layout=True)
 ax=axes[0,0];energy(ax,np.arange(129),z['age0_add_f32__energy'][:129,:4],BLUE,'float32; IDs 0–3');energy(ax,z['early64_t'],z['early64_energy'],ORANGE,'float64; same IDs');ax.set(title='(a) Early pulse; T=0',xlabel='Time after pulse τ',ylabel='Squared response S',yscale='log',xlim=(0,128));ax.legend(frameon=False,fontsize=7)
 for ax,panel,protocol in [(axes[0,1],'b','add'),(axes[1,0],'c','replace')]:
  for precision,color in [('f32',BLUE),('f64',ORANGE)]:
   name=f'age10000_{protocol}_{precision}';assert np.all(z[name+'__horizon'][:8]==10000)
   energy(ax,np.arange(10001),z[name+'__energy'][:,:8],color,'float32' if precision=='f32' else 'float64')
  ax.set(yscale='log',title=f'({panel}) Late {"additive" if protocol=="add" else "replacement"} pulse; T=10,000',xlabel='Time after pulse τ',ylabel='Squared response S');semitime(ax,10000);ax.yaxis.set_minor_locator(NullLocator());ax.legend(frameon=False,fontsize=7)
 ax=axes[1,1]
 for name,label,color,ls in [('age512_add_f64','T=512, add',BLUE,'-'),('age512_replace_f64','T=512, replace',BLUE,'--'),('age10000_add_f64','T=10,000, add',ORANGE,'-'),('age10000_replace_f64','T=10,000, replace',ORANGE,'--')]:
  values=z[name+'__errors'];assert values.shape==(10001,8);ax.plot(np.arange(10001),values.mean(1),color=color,ls=ls,label=label)
 ax.set(title='(d) Long observation: all 8 precision cases',xlabel='Time after pulse τ',ylabel='Mean F Hamming error / 576',ylim=(0,24),yticks=[0,10,20]);semitime(ax,10000);ax.legend(frameon=False,fontsize=7);ax.text(.98,.96,'0/8 exact F in each condition',ha='right',va='top',transform=ax.transAxes,fontsize=7)
 for ax in axes.flat:ax.grid(alpha=.12)
 export(fig,'Fig_S10',True)
def main():
 z=dict(np.load(HERE/'figure_data.npz'));mainplot(z);supp9(z);supp10(z)
 files=[HERE/f'Fig_4.{ext}' for ext in ['pdf','svg','png']]+list((HERE/'supplementary').glob('Fig_S*.*'))
 manifest=dict(outputs={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},width_mm=180,panels='lowercase (a),(b),...')
 (HERE/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('Exported Figure4 and supplementary S9--S10.')
if __name__=='__main__':main()
