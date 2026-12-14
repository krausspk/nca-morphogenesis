# -*- coding: utf-8 -*-
"""Scientific figures; direct norm/channel maps, no fitted PCA."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm,TwoSlopeNorm
from prepare import ROOT

def save(fig,name):
  fig.savefig(ROOT/name,dpi=160,bbox_inches='tight');plt.close(fig)

def centered(x):
  return np.roll(x,(12,12),(0,1))

def field(time):
  if time<=128:
    z=np.load(ROOT/'dense/organism_00.npz');return z['h'][:,time],z['logits'][:,time]
  z=np.load(ROOT/'checkpoints'/f'state_{time:05d}.npz');return z['h'][:,0],z['logits'][:,0]

def time_axis(ax,last=10000):
  ax.set_xscale('symlog',linthresh=16);ax.set_xlim(0,last);ax.set_xlabel('Update t');ax.grid(alpha=.15)

def figures(s,v,arrival,fronts,summary):
  plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
  t=s['t'];fig,axes=plt.subplots(3,2,figsize=(14,12))
  for a in range(16):
    axes[0,0].plot(t,s['mu'][:,0,:,a].mean(1),lw=1,label=str(a))
  axes[0,0].set_title('NO_SEED: räumliche16D-Mittelwerte, Kohortenmittel');axes[0,0].legend(ncol=8,fontsize=6);axes[0,0].set_ylabel('h-Komponenten')
  for i in range(64):
    axes[0,1].plot(t,np.maximum(s['variance'][:,0,i],1e-20),color='#277bb0',alpha=.12,lw=.5)
    axes[1,0].plot(t[1:],np.maximum(s['step_component_RMS'][1:,0,i],1e-20),color='#277bb0',alpha=.12,lw=.5)
  axes[0,1].plot(t,np.maximum(s['variance'][:,0].mean(1),1e-20),color='black',lw=1.5)
  axes[0,1].set_yscale('log');axes[0,1].set_title('Räumliche Varianz pro Komponente\n64 Individuen und Mittel; Boden10⁻²⁰')
  axes[1,0].plot(t[1:],np.maximum(s['step_mean_L2'][1:,0].mean(1),1e-20),color='#c37e25',label='mittlere Zell-L2')
  axes[1,0].plot(t[1:],np.maximum(s['step_max_L2'][1:,0].mean(1),1e-20),color='#b24d56',label='max. Zell-L2, Kohortenmittel')
  axes[1,0].set_yscale('log');axes[1,0].set_title('Update t−1→t: RMS blau, Zell-L2 separat; Boden10⁻²⁰');axes[1,0].legend(fontsize=8)
  axes[1,1].plot(v['t'],v['black_counts'][:,0].mean(1),label='Mittel');axes[1,1].plot(v['t'],v['black_counts'][:,0].max(1),ls='--',label='Maximum')
  axes[1,1].set_ylim(0,max(1,int(v['black_counts'][:,0].max())));axes[1,1].set_title('Spontan schwarze Zellen, alle576 Pixel geprüft');axes[1,1].legend(fontsize=8)
  for q,label in [(0,'Minimum'),(1,'5%-Quantil'),(2,'Median'),(3,'95%-Quantil'),(4,'Maximum')]:
    axes[2,0].plot(t,s['white_margin_quantiles'][:,0,:,q].mean(1),label=label)
  axes[2,0].axhline(0,color='gray',ls=':');axes[2,0].set_title('Weiß-Marge=−Logit, je Gitter dann Kohortenmittel');axes[2,0].set_ylabel('Logit-Einheiten');axes[2,0].legend(ncol=3,fontsize=7)
  for j,label in enumerate(['Ost','Nord']):
    axes[2,1].plot(t,s['neighbor_covariance'][:,0,:,j].mean(1),label=label)
  axes[2,1].set_yscale('symlog',linthresh=1e-16);axes[2,1].set_title('Deskriptive Nächste-Nachbar-Kovarianz');axes[2,1].legend(fontsize=8)
  for ax in axes.flat:
    time_axis(ax)
  fig.suptitle('Autonome Hintergrunddynamik ohne Seed · unverändertes F-R1 · n=64 unabhängige Felder',fontsize=14)
  fig.tight_layout(rect=(0,0,1,.97));save(fig,'01_background_dynamics.png')
  times=[0,1,4,8,16,32,48,128,512,10000];data=[field(x) for x in times]
  component=[x[0][0,:,:,0] for x in data];structure=[np.sqrt(((x[0][0].astype('float64')-x[0][0].astype('float64').mean((0,1)))**2).mean(-1)) for x in data];logs=[x[1][0] for x in data]
  fig,axes=plt.subplots(3,10,figsize=(21,7));fig.subplots_adjust(left=.035,right=.94,top=.84,wspace=.05,hspace=.05)
  for row,(maps,label,cmap) in enumerate([(component,'Kanal0','viridis'),(structure,'räumliches RMS','magma'),(logs,'Logit','coolwarm')]):
    lo=min(x.min() for x in maps);hi=max(x.max() for x in maps)
    if row==2:
      hi=max(abs(lo),abs(hi));lo=-hi
    for j,x in enumerate(maps):
      ax=axes[row,j];im=ax.imshow(centered(x),cmap=cmap,vmin=lo,vmax=hi);ax.set_xticks([]);ax.set_yticks([])
      if row==0:
        ax.set_title('t='+str(times[j]),fontsize=9)
      if j==0:
        ax.set_ylabel(label,fontsize=9)
    position=axes[row,-1].get_position();bar=fig.add_axes([.95,position.y0,.007,position.height]);fig.colorbar(im,cax=bar)
  fig.suptitle('NO_SEED, vorab gewählte Realisierung0 · direkte16D-Komponente, räumliche Abweichung, tatsächlicher Readout\nPro Zeile gleiche Farbgrenzen für alle Zeiten; Bilder am markierten Bezugsort zentriert (u rechts, v oben).',fontsize=12)
  save(fig,'02_background_maps.png')
  times=[0,1,2,4,8,12,24,48,128,512,10000];data=[field(x) for x in times];weights=np.load(ROOT/'influence_maps.npz')
  D=[];dl=[];binary=[]
  for time,(h,logit) in zip(times,data):
    if time<=128:
      D.append(weights['dense_D'][0,time]);dl.append(weights['dense_delta_logit'][0,time])
    else:
      j=list(weights['late_t']).index(time);D.append(weights['late_D'][j,0]);dl.append(weights['late_delta_logit'][j,0])
    binary.append((logit[1]>0)!=(logit[0]>0))
  fig,axes=plt.subplots(4,len(times),figsize=(22,9));fig.subplots_adjust(left=.035,right=.94,top=.87,wspace=.05,hspace=.05)
  norm=LogNorm(vmin=1e-6,vmax=max(x.max() for x in D));limit=max(abs(x).max() for x in dl)
  for j,time in enumerate(times):
    im0=axes[0,j].imshow(centered(np.maximum(D[j],1e-6)),norm=norm,cmap='viridis')
    im1=axes[1,j].imshow(centered(dl[j]),vmin=-limit,vmax=limit,cmap='coolwarm')
    im2=axes[2,j].imshow(centered(np.maximum(abs(dl[j]),1e-6)),norm=LogNorm(vmin=1e-6,vmax=limit),cmap='magma')
    im3=axes[3,j].imshow(centered(binary[j]),vmin=0,vmax=1,cmap='Greys')
    axes[0,j].set_title('t='+str(time),fontsize=9)
    for a in range(4):
      axes[a,j].set_xticks([]);axes[a,j].set_yticks([])
  for a,label in enumerate(['||Δh||₂','ΔLogit','|ΔLogit|','Binärmismatch']):
    axes[a,0].set_ylabel(label,fontsize=9)
  for a,im in enumerate([im0,im1,im2,im3]):
    position=axes[a,-1].get_position();bar=fig.add_axes([.95,position.y0,.007,position.height]);fig.colorbar(im,cax=bar)
  fig.suptitle('Endliche Seed-Interventionsantwort · Paar0 · gleiche Farblimits über alle Zeiten\nD und |ΔLogit| nur grafisch mindestens10⁻⁶ in ihren eigenen Einheiten. Abt12 treffen entgegengesetzte Toruswege zusammen.',fontsize=12)
  save(fig,'03_seed_influence_maps.png')
  fig,axes=plt.subplots(2,2,figsize=(13,10));early=t<=128
  heat=s['radial_D'][early,:,:,0].mean(1).T
  im=axes[0,0].imshow(np.maximum(heat,1e-8),origin='lower',aspect='auto',extent=(0,128,-.5,24.5),norm=LogNorm(vmin=1e-8,vmax=heat.max()),cmap='viridis')
  fig.colorbar(im,ax=axes[0,0],label='mittleres Zell-L2');axes[0,0].plot([0,24],[0,24],color='white',ls=':',lw=1)
  axes[0,0].axvline(12,color='gray',ls='--',lw=.8);axes[0,0].set(xlabel='t',ylabel='periodischer Manhattan-Abstand d',title='D(d,t), Schalenmittel je Organismus dann64er-Mittel')
  for time in [4,16,48,128]:
    j=int(np.flatnonzero(t==time)[0]);axes[0,1].plot(range(25),s['radial_D'][j,:,:,0].mean(0),label='t='+str(time))
  axes[0,1].set(xlabel='d',ylabel='Zell-L2',title='Radialprofile (unterschiedliche Schalengrößen)');axes[0,1].legend(fontsize=8)
  colors=['#287bb2','#ba812d','#a94d65']
  for q,eta in enumerate([1e-6,1e-3,.1]):
    front=fronts[0,q,:,:12].astype('float64');front[front<0]=np.nan
    for i in range(64):
      axes[1,0].plot(range(12),front[i],color=colors[q],alpha=.07,lw=.5)
    med=[np.median(front[np.isfinite(front[:,j]),j]) if np.isfinite(front[:,j]).any() else np.nan for j in range(12)]
    axes[1,0].plot(range(12),med,color=colors[q],label='η='+str(eta))
    axes[1,1].plot(range(25),(fronts[0,q]>=0).mean(0),color=colors[q],label='η='+str(eta))
  axes[1,0].plot(range(12),range(12),color='black',ls=':',label='kausal frühestens t=d')
  axes[1,0].set(xlabel='d≤11; Zeiten ab12 bereits torusbeeinflusst',ylabel='erster Halb-Schalen-Übertritt (Updates)',title='Median beobachteter Übertritte; Erreichungsanteil rechts');axes[1,0].legend(fontsize=8)
  axes[1,1].set(xlabel='periodischer Abstand d',ylabel='Anteil der64 Paare',ylim=(0,1.05),title='Halbe Schale erreicht bis10.000; −1=beobachtet nicht erreicht');axes[1,1].legend(fontsize=8)
  fig.suptitle('Kein universeller Frontspeed: kausale Grenze, messbare Schwellen und sichtbare Änderung sind verschiedene Größen',fontsize=12)
  fig.tight_layout(rect=(0,0,1,.96));save(fig,'04_radial_and_arrival_fronts.png')
  fig,axes=plt.subplots(2,2,figsize=(13,9));response=np.linalg.norm(s['first_neighbor_vectors'],axis=-1);labels=['+u','−u','+v','−v']
  for j in range(4):
    axes[0,0].scatter(np.full(64,j)+np.linspace(-.15,.15,64),response[:,j],s=8,alpha=.45)
    axes[0,0].plot(j,response[:,j].mean(),'_',color='black',ms=16)
  axes[0,0].set_xticks(range(4));axes[0,0].set_xticklabels(labels);axes[0,0].set_title('Erste Nachbarantwort bei t=1, d=1');axes[0,0].set_ylabel('16D-L2-Effekt')
  for j,label in enumerate(labels):
    mean=s['ray_D'][:,:,j,0].mean(1);sd=s['ray_D'][:,:,j,0].std(1,ddof=1);mask=t<=16
    axes[0,1].plot(t[mask],mean[mask],label=label);axes[0,1].fill_between(t[mask],np.maximum(mean[mask]-sd[mask],0),mean[mask]+sd[mask],alpha=.1)
  axes[0,1].set(xlabel='t',ylabel='16D-L2-Effekt',title='Direkte Nachbarn: Mittel ± SD');axes[0,1].legend(fontsize=8)
  j=int(np.flatnonzero(t==4)[0])
  for ray,label in enumerate(labels):
    axes[1,0].plot(range(1,12),s['ray_D'][j,:,ray].mean(0),label=label)
  axes[1,0].set(xlabel='Distanz entlang Strahl',ylabel='16D-L2-Effekt',title='Vier Strahlen bei festgelegtem t=4');axes[1,0].legend(fontsize=8)
  axes[1,1].axis('off');lines=['Vorab festgelegte gepaarte Vorzeichentests bei t=1:']
  for result in summary['anisotropy_tests']:
    lines.append(result['contrast']+'\nΔMittel='+format(result['mean_difference'],'.3g')+', Holm-p='+format(result['Holm_p'],'.3g'))
  axes[1,1].text(0,.95,'\n\n'.join(lines),va='top',fontsize=9)
  fig.suptitle('Anisotropie im festen θ=0°-Bezugsrahmen · n=64 Paare, keine spontane Symmetriebrechung daraus ableiten',fontsize=12)
  fig.tight_layout(rect=(0,0,1,.96));save(fig,'05_directional_anisotropy.png')
  fig,axes=plt.subplots(2,3,figsize=(16,9));colors=['#287bb2','#ba812d','#a94d65']
  for i in range(64):
    axes[0,0].plot(t,s['paired_whole_L2'][:,i],color='#287bb2',alpha=.12,lw=.5)
    axes[0,1].plot(t,s['orthogonal_energy_fraction'][:,i],color='#287bb2',alpha=.12,lw=.5)
  axes[0,0].plot(t,s['paired_whole_L2'].mean(1),color='black');axes[0,0].set_title('Ganzgitter-||Δh||₂ (nicht erhaltene Größe)')
  axes[0,1].plot(t,s['orthogonal_energy_fraction'].mean(1),color='black');axes[0,1].set_ylim(0,1);axes[0,1].set_title('Anteil orthogonaler verborgener Energie')
  for q,eta in enumerate([1e-6,1e-3,.1]):
    axes[0,2].plot(t,s['hidden_cell_counts'][:,:,q].mean(1),color=colors[q],label='D≥'+str(eta))
    axes[1,0].plot(t,s['logit_cell_counts'][:,:,q].mean(1),color=colors[q],label='|Δl|≥'+str(eta))
  axes[0,2].set_title('Zellen mit verborgenem Effekt');axes[0,2].legend(fontsize=8)
  axes[1,0].set_title('Zellen mit Readout-Effekt (Logit-Einheiten)');axes[1,0].legend(fontsize=8)
  influence=np.load(ROOT/'influence_maps.npz');wt=np.r_[np.arange(129),influence['late_t']]
  wc=np.concatenate([influence['white_both_hidden_counts'],influence['late_white_both_hidden_counts']]).mean(1)
  axes[1,1].plot(wt,wc,label='D≥10⁻³, beide weiß');axes[1,1].plot(t,s['binary_mismatch_count'].mean(1),label='Binärmismatches');axes[1,1].set_title('Verborgener Einfluss trotz gleichem Weiß');axes[1,1].legend(fontsize=8)
  axes[1,2].plot(t,s['template_logit_contrast'].mean(1),label='Δl schwarz − Δl weiß');axes[1,2].axhline(0,color='gray',ls=':');axes[1,2].set_title('Kontrast der unveränderten F-Zielvorlage');axes[1,2].set_ylabel('Logit-Einheiten')
  for ax in axes.flat:
    time_axis(ax)
  fig.suptitle('Kausale Seedantwort: verborgene Norm, linearer Readout und Binärschwelle getrennt · Mittel über64 Paare',fontsize=12)
  fig.tight_layout(rect=(0,0,1,.96));save(fig,'06_hidden_effect_and_visibility.png')
