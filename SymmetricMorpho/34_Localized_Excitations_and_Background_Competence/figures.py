# -*- coding: utf-8 -*-
"""Static scientific plots from archived Task34 arrays only."""
import csv
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm,TwoSlopeNorm
from common import ROOT,AGES
from analysis import profiles

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})


def save(fig,name,title):
  fig.suptitle(title,fontsize=15);fig.savefig(ROOT/name,bbox_inches='tight');plt.close(fig)


def shifted(x):
  return np.roll(x,(12,12),(0,1))


def mapplot(ax,z,target,**kwargs):
  im=ax.imshow(shifted(z),extent=(-12.5,11.5,-11.5,12.5),**kwargs)
  u=np.arange(-12,12);v=-np.arange(-12,12)
  ax.contour(u,v,shifted(target),levels=[.5],colors=['#d54c4c'],linewidths=.65)
  ax.plot(0,0,'*',color='limegreen',markersize=6,markeredgecolor='black',markeredgewidth=.4)
  ax.set_xticks([-12,-6,0,6,11]);ax.set_yticks([-11,-6,0,6,12]);ax.set_xlabel('u [Gitterabstände]');ax.set_ylabel('v [Gitterabstände]')
  return im


def read_table(name):
  with (ROOT/name).open(encoding='utf-8') as f:
    return list(csv.DictReader(f,delimiter='\t'))


def main(spatial_only=False):
  summary=json.loads((ROOT/('spatial_summary.json' if spatial_only else 'summary.json')).read_text());ref=dict(np.load(ROOT/'reference.npz'))
  maps=dict(np.load(ROOT/'localization_maps.npz'));geo=dict(np.load(ROOT/'geometry.npz'));target=ref['target']
  a=summary['reference'];rng=np.random.default_rng(340100);boot=rng.integers(0,64,(2000,64))
  fig,axs=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
  axs[0].plot(range(16),ref['hstar'],'o-',label='empirisches h*')
  axs[0].plot(range(16),ref['root'],'x',label='float64-Nullstelle');axs[0].set(xlabel='Komponente',ylabel='h [Zustandseinheiten]');axs[0].legend()
  axs[1].plot(range(16),(ref['root']-ref['hstar'])*1e6,'o-');axs[1].set(xlabel='Komponente',ylabel='(Nullstelle − h*) × 10⁶')
  residuals=np.sqrt(np.mean((ref['bg_next64']-ref['seedless_endpoint'].astype(float))**2,axis=(1,2,3)))
  axs[2].plot(range(64),residuals,'o',ms=3,label='float64-Schritt ab float32-Endzustand')
  axs[2].axhline(0,color='black',label='float32-Stagnation');axs[2].set(xlabel='unabhängiger Hintergrund',ylabel='Ein-Schritt-Komponenten-RMS');axs[2].legend(fontsize=8)
  save(fig,'01_homogeneous_reference.png','Homogener Hintergrund: numerische Referenz und lokale Nullstellenverfeinerung')
  fig,axs=plt.subplots(3,4,figsize=(15,11),constrained_layout=True)
  for row,(label,stat) in enumerate([('paired_f32','mean'),('paired_f32','sd'),('paired_f64','mean')]):
    arrays=[maps[label+'_D'],maps[label+'_D'],maps[label+'_dl'],maps[label+'_orth']]
    names=['D [Zell-L2]','log₁₀ D; Darstellungsboden 10⁻⁷','ΔLogit','readout-orthogonale Norm [Zell-L2]']
    for col,(array,name) in enumerate(zip(arrays,names)):
      z=array.mean(0) if stat=='mean' else array.std(0,ddof=1)
      if col==1:
        z=np.log10(np.maximum(z,1e-7));kw=dict(vmin=-7,vmax=1.4,cmap='viridis')
      elif col==2 and stat=='mean':
        limit=max(abs(maps[tag+'_dl'].mean(0)).max() for tag in ['paired_f32','paired_f64'])
        kw=dict(norm=TwoSlopeNorm(0,vmin=-limit,vmax=limit),cmap='coolwarm')
      else:
        kw=dict(cmap='viridis',vmin=0)
        if stat=='mean':
          key='_D' if col==0 else '_orth'
          kw['vmax']=max(maps[tag+key].mean(0).max() for tag in ['paired_f32','paired_f64'])
      im=mapplot(axs[row,col],z,target,**kw);fig.colorbar(im,ax=axs[row,col],shrink=.75)
      axs[row,col].set_title(f"{label} · {'Mittel' if stat=='mean' else 'SD über Läufe'}\n{name}",fontsize=10)
  save(fig,'02_mature_localization_maps.png','Reifes F bei t=10.000: rot = Zielkontur, grün = ursprünglicher Seed; Torus')
  fig,axs=plt.subplots(2,3,figsize=(16,9),constrained_layout=True)
  for ax,(metric,title) in zip(axs[0], [('F_manhattan','Abstand zum F: Manhattan'),('F_euclidean','Abstand zum F: euklidisch'),('seed_manhattan','Abstand zum Seed: Manhattan')]):
    p=profiles(maps['paired_f32_D'],geo[metric]);x=p['distance'];med=p['median'].mean(0)
    ci=np.quantile(p['median'][boot].mean(1),[.025,.975],axis=0)
    ax.fill_between(x,p['q10'].mean(0),p['q90'].mean(0),alpha=.17,label='zelluläre 10–90%-Quantile, Laufmittel')
    ax.plot(x,med,'o-',ms=3,label='Mittel der Lauf-Mediane')
    ax.plot(x,p['mean'].mean(0),'--',label='Mittel der Lauf-Mittelwerte')
    ax.fill_between(x,ci[0],ci[1],color='black',alpha=.3,label='95%-Laufbootstrap; fast deckungsgleich')
    ax.axhline(a['primary_floor32_L2'],color='red',ls=':',label='primärer Kontroll-Präzisionsboden')
    ax.set(yscale='log',xlabel='minimaler periodischer Abstand [Gitterabstände]',ylabel='D [Zell-L2]',title=title);ax.legend(fontsize=7)
  energy=read_table('energy_localization.tsv')
  for label in ['paired_f32','common_f32','paired_f64']:
    rows=[r for r in energy if r['reference']==label]
    axs[1,0].plot([float(r['distance']) for r in rows],[float(r['mean_fraction']) for r in rows],'o-',ms=3,label=label)
  axs[1,0].set(xlabel='minimaler Manhattan-Abstand zum F',ylabel='kumulativer Anteil Σ D²',ylim=(0,1.02));axs[1,0].legend(fontsize=8)
  whites=read_table('white_thresholds.tsv');thresholds=[.1,.01,.001,1e-6]
  for label in ['all_white','adjacent_white','remote_white_dge4','remote_white_dge8']:
    rows=[next(r for r in whites if r['reference']=='paired_f32' and r['region']==label and float(r['threshold_L2'])==th) for th in thresholds]
    axs[1,1].plot(range(4),[float(r['mean_fraction']) for r in rows],'o-',label=f"{label} (nZelle={rows[0]['cells']})")
  axs[1,1].set(xticks=range(4),xticklabels=['10⁻¹','10⁻²','10⁻³','10⁻⁶'],xlabel='Schwelle [Zell-L2]',ylabel='Anteil weißer Zellen',ylim=(-.02,1.02));axs[1,1].legend(fontsize=7)
  rays=read_table('directional_profiles.tsv')
  for direction in ['+u','-u','+v','-v']:
    rows=[r for r in rays if r['reference']=='paired_f32' and r['direction']==direction]
    axs[1,2].plot([int(r['seed_distance']) for r in rows],[float(r['mean_D']) for r in rows],'o-',ms=3,label=direction)
  axs[1,2].set(yscale='log',xlabel='Seed-Abstand entlang kardinalem Strahl (0…11)',ylabel='D [Zell-L2]',title='Anisotropie; festes F ist nicht radial');axs[1,2].legend()
  save(fig,'03_profiles_energy_and_direction.png','Räumliche Abnahme und Lokalisierung; Zellen sind keine unabhängigen Replikate')
  fits=json.loads((ROOT/'decay_primary.json').read_text())
  fig,axs=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
  for col,label in enumerate(['paired_f32','paired_f64']):
    selected=[r for r in fits if r['reference']==label and r['metric']=='F_manhattan']
    for row in selected:
      if row['fit'] is None:
        continue
      f=row['fit'];x=np.array(row['x']);axs[0,col].plot(x,f['predicted_D'],'--',label=f"{row['model']}: logRMSE={f['log_RMSE']:.3g}")
      axs[1,col].plot(x,f['log_residuals'],'o-',ms=3,label=row['model'])
    if selected and selected[0]['D']:
      axs[0,col].plot(selected[0]['x'],selected[0]['D'],'ko',ms=4,label='Laufgemittelte Schalenmediane')
    axs[0,col].set(yscale='log',xlabel='Manhattan-Abstand zum F [Gitterabstände]',ylabel='D [Zell-L2]',title=label);axs[0,col].legend(fontsize=8)
    axs[1,col].axhline(0,color='black',lw=.7);axs[1,col].set(xlabel='Manhattan-Abstand zum F',ylabel='ln(D) − ln(Modell)');axs[1,col].legend(fontsize=8)
  save(fig,'04_decay_model_comparison.png','Deskriptive Fits: identische Schalen und logarithmische Fehler, d≥1 über Kontrollboden')
  if spatial_only:
    return
  cohorts={row['name']:row for row in summary['cohorts']}
  fig,axs=plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
  values=np.array([cohorts[f'age{age}_add_f32']['successes_by1024']/64 for age in AGES]);cis=np.array([cohorts[f'age{age}_add_f32']['Wilson95'] for age in AGES])
  axs[0,0].errorbar(AGES,values,yerr=np.stack((values-cis[:,0],cis[:,1]-values)),fmt='o-',capsize=3,label='additiv, n=64 je Alter')
  for age in [512,10000]:
    row=cohorts[f'age{age}_replace_f32'];v=row['successes_by1024']/64;ci=row['Wilson95']
    axs[0,0].errorbar(age,v,yerr=[[v-ci[0]],[ci[1]-v]],fmt='s',color='tab:orange',capsize=4,label='Ersatz' if age==512 else None)
  axs[0,0].set(xscale='symlog',xlabel='Gewebealter T vor Seed [Updates]',ylabel='exaktes F bis τ=1024',ylim=(-.05,1.05));axs[0,0].legend()
  for age in AGES:
    data=dict(np.load(ROOT/'cohorts'/f'age{age}_add_f32.npz'));v=data['first_correct'];v=v[(v>=0)&(v<=1024)]
    if len(v):
      axs[0,1].scatter(np.full(len(v),age),v,s=12,alpha=.3)
    else:
      axs[0,1].annotate('0/64',(age,1024),fontsize=8,rotation=45)
  axs[0,1].set(xscale='symlog',yscale='log',xlabel='Gewebealter T [Updates]',ylabel='erste korrekte Maske τ [Updates]',ylim=(10,1600),title='Nichtbildner bei 1024 zensiert, kein Bildungszeitpunkt')
  axs[0,1].set_xlim(-.1,15000)
  axs[0,1].set_xticks([0,1,4,16,64,512,10000]);axs[0,1].set_xticklabels(['0','1','4','16','64','512','10000'])
  for age in [0,1,4,16,64,512,10000]:
    data=dict(np.load(ROOT/'cohorts'/f'age{age}_add_f32.npz'));tau=np.arange(1025)
    axs[1,0].plot(tau,data['errors'][:1025].mean(1),label=f'T={age}')
    axs[1,1].plot(tau,np.maximum(data['energy'][:1025].mean(1),1e-28),label=f'T={age}')
  axs[1,0].set(xscale='symlog',xlabel='Zeit nach Seed τ [Updates]',ylabel='mittlerer vollständiger Hammingfehler /576');axs[1,0].legend(fontsize=8)
  axs[1,1].set(xscale='symlog',yscale='log',xlabel='Zeit nach Seed τ [Updates]',ylabel='Σᵢ Dᵢ² [Zustand²]; Plotboden 10⁻²⁸');axs[1,1].legend(fontsize=8)
  save(fig,'05_delayed_seeding_competence.png','Kompetenz für den Standardmarker: gepaarte Kohorte, Wilson-95%-Intervalle')
  chosen=['age0_add_f32','age4_add_f32','age512_add_f32','age512_replace_f32','age10000_add_f32','age10000_replace_f32','uniform_root_add_f64','uniform_root_replace_f64']
  chosen += [name for name in ['noise0.01_age10000_f32','noise0.05_age10000_f32'] if name in cohorts]
  chosen=[name for name in chosen if name in cohorts];times=[0,1,2,4,16,32,128,1024]
  fig,axs=plt.subplots(len(chosen),len(times)+1,figsize=(15,len(chosen)*1.55),constrained_layout=True)
  for row,name in enumerate(chosen):
    data=dict(np.load(ROOT/'cohorts'/f'{name}.npz'));horizon=int(data['horizon'][0]);mask=np.unpackbits(data['packed_masks'][:,:,0],axis=-1).reshape(-1,2,24,24)
    for col,t in enumerate(times+[horizon]):
      ax=axs[row,col];ax.imshow(shifted(mask[t,1]),vmin=0,vmax=1,cmap='gray_r',interpolation='nearest')
      ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'τ={t}' if col<8 else f'Ende τ={t}',fontsize=8)
      if col==0:
        ax.set_ylabel(name.replace('_','\n'),fontsize=7)
  save(fig,'06_representative_masks.png','Vollständige Binärmasken: Realisierung 0, seedzentrierter Torus; τ in Updates')
  chosen=[name for name in ['age0_add_f32','age4_add_f32','age10000_add_f32','age10000_replace_f32','uniform_root_add_f64','noise0.05_age10000_f32'] if name in cohorts]
  times=[1,2,4,8,16,32,64,128];fig,axs=plt.subplots(len(chosen),len(times),figsize=(17,len(chosen)*2.1),constrained_layout=True)
  for row,name in enumerate(chosen):
    data=dict(np.load(ROOT/'cohorts'/f'{name}.npz'))
    for col,t in enumerate(times):
      k=list(data['early_times']).index(t);h=data['early_h'][k,:,0].astype(float);D=np.linalg.norm(h[1]-h[0],axis=-1)
      im=mapplot(axs[row,col],np.maximum(D,1e-7),target,cmap='viridis',norm=LogNorm(1e-7,25))
      axs[row,col].set_title(f'τ={t}',fontsize=9);axs[row,col].set_xlabel('');axs[row,col].set_ylabel(name.replace('_','\n') if col==0 else '',fontsize=7)
      axs[row,col].set_xticks([]);axs[row,col].set_yticks([])
  fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.6,label='D [Zell-L2]; Darstellungsboden 10⁻⁷')
  save(fig,'07_early_intervention_spread.png','Frühe Intervention gegenüber fortgesetztem Hintergrund; Realisierung 0, τ in Updates')
  fig,axs=plt.subplots(1,3,figsize=(16,5),constrained_layout=True)
  values=np.linalg.norm(ref['seeded_endpoint'][:8].astype(float)-np.load(ROOT/'reconstruction64.npz')['h_10000'][1],axis=-1)
  im=mapplot(axs[0],values.mean(0),target,cmap='magma');fig.colorbar(im,ax=axs[0],label='Zell-L2; Mittel über IDs0…7');axs[0].set_title('Vollständige Rekonstruktion: float32 − float64')
  chosen=[name for name in cohorts if name.startswith('dose') or name.startswith('noise')]
  chosen=['age10000_add_f32','age10000_replace_f32']+chosen
  for name in chosen:
    data=dict(np.load(ROOT/'cohorts'/f'{name}.npz'));v=data['errors'][:1025,:8].mean(1)
    axs[1].plot(np.arange(1025),v,label=name.replace('_age10000_f32',''))
  axs[1].set(xscale='symlog',xlabel='τ [Updates]',ylabel='Hammingfehler /576, Mittel IDs0…7',title='Bedingte späte Kontrollen');axs[1].legend(fontsize=7)
  for protocol in ['add','replace']:
    for dtype in ['f32','f64']:
      name=f'age10000_{protocol}_{dtype}';data=dict(np.load(ROOT/'cohorts'/f'{name}.npz'))
      axs[2].plot(np.arange(1025),data['energy'][:1025,:8].mean(1),label=f'{protocol}, {dtype}, IDs0…7')
  axs[2].set(xscale='symlog',yscale='log',xlabel='τ [Updates]',ylabel='Σᵢ Dᵢ² [Zustand²]',title='Späte Intervention: Präzisionsvergleich');axs[2].legend(fontsize=8)
  save(fig,'08_precision_and_conditional_controls.png','Numerische Robustheit und vorab begrenzte Zusatzkontrollen')
  from common import PREV
  delayed=dict(np.load(ROOT/'cohorts/age1_add_f32.npz'));ordinary=np.load(PREV/'checkpoints/state_01024.npz')['h'][1].astype(float)
  diff=delayed['h_1024'][1].astype(float)-ordinary;cell=np.linalg.norm(diff,axis=-1);rms=np.sqrt(np.mean(diff**2,axis=(1,2,3)))
  fig,axs=plt.subplots(2,3,figsize=(16,10),constrained_layout=True)
  axs[0,0].scatter(range(64),rms,s=20);axs[0,0].axhspan(min(a['seed32_64_component_RMS']),max(a['seed32_64_component_RMS']),color='grey',alpha=.3,label='gewöhnliches F: float32↔64 bei10000')
  axs[0,0].set(yscale='log',xlabel='unabhängiger Hintergrund / Paar-ID',ylabel='Komponenten-RMS zum gewöhnlichen F',title='Gleiche korrekte Maske, gleicher τ=1024');axs[0,0].legend(fontsize=8)
  axs[0,1].scatter(rms,delayed['residual_component_RMS'][1],s=20)
  axs[0,1].set(xscale='log',yscale='log',xlabel='Komponenten-RMS der Zustandsdifferenz',ylabel='ausgehender Ein-Schritt-Komponenten-RMS',title='Endliche Beobachtung, keine Attraktor-Klassifikation')
  for ax,organism in zip([axs[0,2],axs[1,0],axs[1,1],axs[1,2]],range(4)):
    im=mapplot(ax,np.maximum(cell[organism],1e-7),target,cmap='viridis',norm=LogNorm(1e-7,2))
    ax.set_title(f'vorab bestimmte ID {organism}; D zwischen beiden F')
    fig.colorbar(im,ax=ax,shrink=.8,label='Zell-L2; Darstellungsboden10⁻⁷')
  save(fig,'09_delayed_F_microscopic_comparison.png','T=1: F-Maske bei 64/64 erhalten, innere Felder bei τ=1024 nicht überall numerisch gleich')
  print('9 figures written')


if __name__=='__main__':
  parser=argparse.ArgumentParser();parser.add_argument('--spatial-only',action='store_true');main(parser.parse_args().spatial_only)
