"""Four source-only figures and explicit A/B/C conclusions, no new fitting."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm,SymLogNorm
from analyze import tsv
from prepare import ROOT,SOURCE,sha,write

def read(name):
  import csv
  with (ROOT/name).open(encoding='utf-8') as f:
    return list(csv.DictReader(f,delimiter='\t'))
def table(headers,rows):
  cell=lambda x:('—' if x is None else str(x)).replace('|','\\|')
  return '\n'.join(['| '+' | '.join(cell(x) for x in headers)+' |','|'+'|'.join(['---']*len(headers))+'|',
    *['| '+' | '.join(cell(x) for x in row)+' |' for row in rows]])

def main():
  r=json.loads((ROOT/'results.json').read_text());plan=json.loads((ROOT/'plan.json').read_text());audit=json.loads((ROOT/'audit.json').read_text())
  assert r['plan_sha256']==sha(ROOT/'plan.json') and audit['exact48_count']==32
  arc=np.load(ROOT/'aggregates.npz');A={key:arc[key] for key in arc.files};p=np.load(ROOT/'residual_pca.npz');null=np.load(ROOT/'memory_nulls.npz')
  rt=read('region_time.tsv');g=read('global_basis_residual_variance.tsv');pc=read('residual_eigenvalues.tsv');examples=read('example_pair.tsv')
  idx=A['local_indices'];uv=A['local_uv'];mask=A['target_mask'][idx].reshape(13,13);times=plan['map_times'];names=('F','seed','local_background','full_grid')
  labels={'F':'F (20)','seed':'Seed (1)','local_background':'lokaler Hintergrund (149)','full_grid':'gesamtes Grid (576)'}
  colors={'F':'#0072b2','seed':'#111111','local_background':'#d55e00','full_grid':'#009e73'}
  def decorate(ax):
    ax.contour(np.arange(-6,7),np.arange(-6,7),mask,levels=[.5],colors='black',linewidths=.6)
    ax.plot(0,0,'o',mfc='none',mec='black',ms=4);ax.set_xticks((-6,0,6));ax.set_yticks((-6,0,6));ax.tick_params(labelsize=7)
  def localmap(ax,values,**kwargs):
    im=ax.imshow(values,origin='lower',extent=(-6.5,6.5,-6.5,6.5),**kwargs);decorate(ax);return im
  # Figure1: common log scale preserves absolute late differences without autoscaling.
  fig=plt.figure(figsize=(16,7.5),constrained_layout=True);outer=fig.add_gridspec(2,1,height_ratios=[1,1.2]);top=outer[0].subgridspec(1,7);bottom=outer[1].subgridspec(1,3)
  values=A['position_RMS'][times][:,idx].reshape(7,13,13);positive=values[values>0];vmin=float(positive.min());vmax=float(values.max());axes=[]
  for j,t in enumerate(times):
    ax=fig.add_subplot(top[j]);axes.append(ax);im=localmap(ax,np.ma.masked_less_equal(values[j],0),cmap='viridis',norm=LogNorm(vmin=vmin,vmax=vmax));ax.set_title(f't={t}',fontsize=10)
  fig.colorbar(im,ax=axes,shrink=.8,label='Positions-RMS (Logskala)')
  bx=[fig.add_subplot(bottom[j]) for j in range(3)]
  for name in names:
    rows=[v for v in rt if v['region']==name];xx=[int(v['time']) for v in rows]
    bx[0].plot(xx,[float(v['rms_residual']) for v in rows],color=colors[name],label=labels[name])
    bx[2].plot(xx,[float(v['pairRMS_over_fixed_F_spatial_RMS']) for v in rows],color=colors[name],label=labels[name])
  for name in ('F','local_background'):
    rows=[v for v in rt if v['region']==name];xx=[int(v['time']) for v in rows]
    bx[1].plot(xx,[float(v['pair_mean_euclidean']) for v in rows],color=colors[name],label=labels[name]+' Mittel Distanz')
    bx[1].plot(xx,[float(v['pair_RMS_distance']) for v in rows],'--',color=colors[name],label=labels[name]+' RMS Distanz')
  bx[0].set(title='Streuung ist nicht monoton fallend',xlabel='t',ylabel='RMS um Positionsmittel');bx[1].set(title='Alle496 Paare: verschiedene Normmittel',xlabel='t',ylabel='Distanz [h-Einheiten]');bx[2].set(title='Fixe räumliche F-Kontrastnorm bei48',xlabel='t',ylabel='Paar-RMS / räumlicher F-RMS')
  for ax in bx:
    ax.grid(alpha=.2);ax.legend(fontsize=7);ax.set_yscale('log')
  fig.suptitle('32 bereits gespeicherte Task25-Organismen · same-position Streuung · alle Endmasken exakt F\nKarten lokal13×13; Kurven Regionen mit gleichen Zellgewichten, Seed separat (zugleich Teil des Hintergrunds)',fontsize=12)
  fig.savefig(ROOT/'individuality_time.png',dpi=160,facecolor='white');plt.close(fig)
  # Figure2: residual axes, readout fractions, global basis; fixed individual examples.
  fig=plt.figure(figsize=(15,12),constrained_layout=True);outer=fig.add_gridspec(3,1,height_ratios=[1.1,2,1]);top=outer[0].subgridspec(1,3);middle=outer[1].subgridspec(2,5);bottom=outer[2].subgridspec(1,4)
  ax=fig.add_subplot(top[0])
  for name in ('F','local_background'):
    ax.plot(range(1,17),p[name+'_eigenvalues'],'o-',ms=3,label=labels[name],color=colors[name])
  ax.set_yscale('log');ax.set(title='Residualspektren, absolute λ',xlabel='Residual-PC',ylabel='h² pro Zelle',xticks=(1,4,8,12,16));ax.legend(fontsize=7);ax.grid(alpha=.2)
  ax=fig.add_subplot(top[1]);fractions=[r['residual_PCA'][n]['readout_parallel_fraction'] for n in ('F','local_background')]
  ax.bar(range(2),fractions,label='parallel zu w');ax.bar(range(2),1-np.array(fractions),bottom=fractions,label='orthogonales15D-Komplement');ax.axhline(1/16,color='gray',ls=':',label='1/16 isotrop')
  ax.set_xticks(range(2));ax.set_xticklabels(['F','Hintergrund']);ax.set(title='Energieanteil, nicht Logitgleichheit',ylabel='Anteil an Residualvarianz',ylim=(0,1.02));ax.legend(fontsize=7)
  ax=fig.add_subplot(top[2])
  for name in ('F','local_background'):
    rows=[v for v in g if v['region']==name];ax.plot(range(1,17),[float(v['fraction']) for v in rows],'o-',ms=3,label=labels[name],color=colors[name])
  ax.set(title='Projektion auf feste globale Task25-PCs',xlabel='globale PC (kein Neufit)',ylabel='Anteil Residualvarianz',xticks=(1,4,8,12,16));ax.legend(fontsize=7);ax.grid(alpha=.2)
  for row,name in enumerate(('F','local_background')):
    positions=p[name+'_indices'];scores=p[name+'_scores'];visible=np.isin(idx,positions).reshape(13,13)
    example=np.full((4,576),np.nan);example[:,positions]=scores[:4,:,0]
    limit=float(np.nanmax(abs(example)));sd=np.full(576,np.nan);sd[positions]=scores[:,:,0].std(0,ddof=1)
    axrow=[]
    for col in range(5):
      ax=fig.add_subplot(middle[row,col]);axrow.append(ax)
      vals=example[col,idx].reshape(13,13) if col<4 else sd[idx].reshape(13,13)
      im=localmap(ax,np.ma.masked_invalid(vals),cmap='coolwarm' if col<4 else 'viridis',vmin=-limit if col<4 else 0,vmax=limit if col<4 else float(np.nanmax(sd)))
      ax.set_title(f'{labels[name]} · '+(f'ID{col}: RPC1' if col<4 else 'SD RPC1,32 IDs'),fontsize=8)
      if col==0:
        signed_im=im
    fig.colorbar(signed_im,ax=axrow[:4],shrink=.7,pad=.01,label='RPC1, fest pro Region')
    fig.colorbar(im,ax=axrow[4],shrink=.7,pad=.01,label='SD')
  for j,(name,k) in enumerate((('F',1),('F',2),('local_background',1),('local_background',2))):
    sd=np.full(576,np.nan);sd[p[name+'_indices']]=p[name+'_scores'][:,:,k].std(0,ddof=1)
    ax=fig.add_subplot(bottom[j]);im=localmap(ax,np.ma.masked_invalid(sd[idx].reshape(13,13)),cmap='viridis',vmin=0,vmax=float(np.nanmax(sd)))
    ax.set_title(f'{labels[name]} · SD RPC{k+1}',fontsize=9);fig.colorbar(im,ax=ax,shrink=.7,label='SD')
  fig.suptitle('Positionweise zentrierte Residuen bei48 · regionale PCA nur der Unterschiede, nicht der F-Geometrie\nBeispiele IDs0,1,2,3 vorab festgelegt; Hauptbasis alle32 explorativ, ursprünglicher24/8-Split separat geprüft.',fontsize=12)
  fig.savefig(ROOT/'residual_directions.png',dpi=150,facecolor='white');plt.close(fig)
  # Figure3: primary endpoint plus explicitly exploratory context and organism uncertainty.
  primary=r['primary_memory'];fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
  vals=null['F_t48_S_null'];axes[0,0].hist(vals,bins=35,color='#999999',label='999 ganze-Feld-Permutationen');axes[0,0].axvline(primary['S_observed'],color=colors['F'],lw=2,label='echte Zuordnung')
  axes[0,0].set(title=f"Primär F48: S={primary['S_observed']:.4f}, p={primary['p_two_sided']:.3f}",xlabel='normierte Kovarianz S',ylabel='Permutationenzahl');axes[0,0].legend(fontsize=7)
  for name in ('F','seed','local_background'):
    rows=[v for v in r['memory_tests'] if v['region']==name];tt=[0]+[v['time'] for v in rows];ss=[1]+[v['S_observed'] for v in rows]
    axes[0,1].plot(tt,ss,'o-',ms=3,color=colors[name],label=labels[name])
    late=[v for v in rows if v['time']>=16];axes[0,2].plot([v['time'] for v in late],[v['S_observed'] for v in late],'o-',color=colors[name],label=labels[name])
    axes[0,2].fill_between([v['time'] for v in late],[v['null_q025'] for v in late],[v['null_q975'] for v in late],color=colors[name],alpha=.1)
  axes[0,1].set(title='Zerfall gleicher-Position-Zuordnung',xlabel='t',ylabel='S gegen t=0');axes[0,1].legend(fontsize=7)
  axes[0,2].set(title='Späte Werte, Band: Permutationsnull95%',xlabel='t',ylabel='S');axes[0,2].legend(fontsize=7)
  ind=read('memory_organisms.tsv')
  for j,name in enumerate(('F','seed','local_background')):
    values=[float(v['field_cosine']) for v in ind if v['region']==name and v['time']=='48'];axes[1,0].scatter(np.full(32,j)+np.linspace(-.16,.16,32),values,color=colors[name],s=12)
  axes[1,0].set_xticks(range(3));axes[1,0].set_xticklabels(['F','Seed','Hintergrund']);axes[1,0].set(title='32 Organismus-Kosinuswerte bei48',ylabel='signierter Feld-Kosinus')
  late=[v for v in r['memory_tests'] if v['time']==48]
  axes[1,1].errorbar(range(3),[v['pair_field_cosine_mean'] for v in late],yerr=[v['pair_mean_organism_jackknife_SE'] for v in late],fmt='o',capsize=4,color='black')
  axes[1,1].set_xticks(range(3));axes[1,1].set_xticklabels(['F','Seed','Hintergrund']);axes[1,1].set(title='Paar-Richtung: Mean ± Org.-Jackknife-SE',ylabel='Kosinus von Δh(0),Δh(48)')
  boot=null['bootstrap_F48'];axes[1,2].hist(boot,bins=35,color='#88bbee');axes[1,2].axvline(0,color='black',ls=':');axes[1,2].axvline(primary['S_observed'],color=colors['F'],lw=2)
  for q in (primary['bootstrap_CI025'],primary['bootstrap_CI975']):
    axes[1,2].axvline(q,color=colors['F'],ls='--')
  axes[1,2].set(title='F48:1000 gepaarte Organismus-Bootstraps',xlabel='S, positionsweise neu zentriert',ylabel='Resamplingzahl')
  for ax in axes.flat:
    if ax not in (axes[0,0],axes[1,2]):
      ax.axhline(0,color='gray',ls=':',lw=.7)
  fig.suptitle('B verbleibende Unterschiede ≠ C Anfangsgedächtnis · F48 vorab primär, Seed/Hintergrund explorativ\nKeine496 unabhängigen Paarreplikate; p-Auflösung1/1000. Hintergrund-Signal ist klein, aber über der Blocknull.',fontsize=12)
  fig.savefig(ROOT/'memory_permutation.png',dpi=160,facecolor='white');plt.close(fig)
  # Figure4: fixed pair0,1; show same phenotype without silently equating logits/h.
  fig,axes=plt.subplots(3,6,figsize=(16,8),constrained_layout=True);pt=plan['pair_times']
  hn=A['example_pair_difference_norm'][pt][:,idx];positive=hn[hn>0];hmin=float(positive.min());hmax=float(hn.max())
  dl=A['example_pair_logit_difference'][pt][:,idx];lmax=float(abs(dl).max())
  for col,t in enumerate(pt):
    imh=localmap(axes[0,col],np.ma.masked_less_equal(hn[col].reshape(13,13),0),cmap='viridis',norm=LogNorm(vmin=hmin,vmax=hmax));axes[0,col].set_title(f't={t}: ||h0−h1||',fontsize=9)
    iml=localmap(axes[1,col],dl[col].reshape(13,13),cmap='coolwarm',norm=SymLogNorm(linthresh=1e-6,vmin=-lmax,vmax=lmax));axes[1,col].set_title(f't={t}: Logit0−Logit1',fontsize=8)
  fig.colorbar(imh,ax=axes[0,:],shrink=.7,pad=.01,label='16D-Distanz, gemeinsame Logskala')
  cb=fig.colorbar(iml,ax=axes[1,:],shrink=.7,pad=.01,label='ΔLogit (symlog)',ticks=[-1,-1e-2,-1e-4,0,1e-4,1e-2,1]);cb.minorticks_off()
  for col in (0,1):
    localmap(axes[2,col],A['original_black48'][col,idx].reshape(13,13),cmap='gray_r',vmin=0,vmax=1);axes[2,col].set_title(f'ID{col} bei48: exaktes F',fontsize=9)
  vmax_ll=float(abs(A['original_logit48'][:2,idx]).max())
  for col,n in ((2,0),(3,1)):
    im=localmap(axes[2,col],A['original_logit48'][n,idx].reshape(13,13),cmap='coolwarm',vmin=-vmax_ll,vmax=vmax_ll);axes[2,col].set_title(f'ID{n}: Original-Logit48',fontsize=8)
  fig.colorbar(im,ax=axes[2,2:4],shrink=.7,pad=.01,label='Logit')
  scores=p['F_scores'];lim=float(abs(scores[:2,:,0]).max())
  for col,n in ((4,0),(5,1)):
    values=np.full(576,np.nan);values[p['F_indices']]=scores[n,:,0]
    im=localmap(axes[2,col],np.ma.masked_invalid(values[idx].reshape(13,13)),cmap='coolwarm',vmin=-lim,vmax=lim);axes[2,col].set_title(f'ID{n}: F-Residual-PC1',fontsize=8)
  fig.colorbar(im,ax=axes[2,4:6],shrink=.7,pad=.01,label='RPC1')
  fig.suptitle('Vorab festgelegtes Paar IDs0 und1, keine Auswahl nach Effekt · alle Karten lokal13×13\nVolle24×24-Endmasken32/32 exakt; identische Binärbilder erlauben verschiedene Logits und h-Felder.',fontsize=12)
  fig.savefig(ROOT/'fixed_pair_0_1.png',dpi=160,facecolor='white');plt.close(fig)
  # Main numerical narrative explicitly preserves primary/exploratory distinction.
  final={v['region']:v for v in r['final_region_stats']};late={v['region']:v for v in r['memory_tests'] if v['time']==48};fmt=lambda x:f'{float(x):.6g}'
  loading_rows=[];top_loading_table=[]
  for name in ('F','local_background'):
    axes0=p[name+'_axes'];ev=p[name+'_eigenvalues']
    for k in range(16):
      for channel in range(16):
        loading_rows.append(dict(region=name,residual_PC=k+1,h_channel=channel,loading=float(axes0[channel,k])))
      if k<3:
        top=np.argsort(abs(axes0[:,k]))[::-1][:3]
        top_loading_table.append([labels[name],k+1,f'{ev[k]:.6g}',f'{100*ev[k]/ev.sum():.3f}',', '.join(f'h{j}: {axes0[j,k]:+.3f}' for j in top)])
  tsv('residual_loadings.tsv',loading_rows)
  pca=r['residual_PCA'];source=np.load(SOURCE/'raw_full.npz');endll=source['logits'][:,-1].reshape(32,576);target=A['target_mask']
  marginF=float(endll[:,target].min());marginBG=float(endll[:,~target].max())
  selected=[[name,t,next(v for v in rt if v['region']==name and int(v['time'])==t)] for name in names for t in times]
  peak={name:max((float(v['rms_residual']),int(v['time'])) for v in rt if v['region']==name) for name in names}
  lines=['# Task28: Verborgene Individualität und Anfangsgedächtnis','',
    '**Alle32 sichtbaren Endfiguren sind exakt F, die vollständigen h-Felder bleiben verschieden.** Der vorab primäre F-Test zeigt bei48 **keinen Nachweis einer Anfang-Ende-Zuordnung** (S≈0,0106,p=0,265). Im lokalen Hintergrund gibt es dagegen einen kleinen, klar über der Permutationsnull liegenden **explorativen** Zuordnungsrest (S≈0,0582,p=0,001). Versteckte Individualität und Gedächtnis werden daher ausdrücklich getrennt. „Karma“ bleibt eine Metapher, kein Mechanismus.','',
    '## 1. Gleiches F, wie ähnliche innere Zustände?','',
    f"Vollständige576-Zellen-Endmasken:32/32 exakt, keine Ausnahmen oder ausgeschlossenen Organismen. Finale h-Felder sind als float32-Arrays {r['unique_final_h_fields']}/32 unterschiedlich. Die Quelle ist bereits seedrelativ; sie wurde nicht erneut verschoben. Der Seed ist Hintergrund, F20 Pixel, lokaler Hintergrund149; die Seed-Zeile ist eine zusätzliche überlappende Einzelzellkontrolle. Diese Regionen werden nicht aufsummiert.",'',
    table(['Region','Zellen','V Mittel bei48','RMS um Positionsmittel','mittlere Paardistanz','RMS-Paardistanz','Logit-RMS um Positionsmittel'],
      [[labels[name],final[name]['n_cells'],fmt(final[name]['mean_V']),fmt(final[name]['rms_residual']),fmt(final[name]['pair_mean_euclidean']),fmt(final[name]['pair_RMS_distance']),fmt(final[name]['logit_population_RMS'])] for name in names]),'',
    f"Die anschauliche Normierung ist vorab fest: RMS-Distanz zwischen verschiedenen mittleren F-Zellzuständen bei48 = {r['fixed_spatial_F_RMS_denominator']:.6f} (190 räumliche Paare). Die F-Paar-RMS-Distanz0,2042 beträgt davon {100*final['F']['pairRMS_over_fixed_F_spatial_RMS']:.3f}%. Das macht die Unterschiede im Verhältnis zum räumlichen F-Kontrast klein, aber keineswegs exakt null. Mittlere euklidische Paardistanz0,1401 und RMS-Paardistanz0,2042 sind wegen Heterogenität unterschiedliche Größen; beide verwenden alle496 ungeordneten Paare und die gleiche feste Zellposition. Die Normierung bleibt über alle Zeiten/Regionen konstant.",'',
    'Jede Zelle zählt innerhalb ihrer Region gleich; Regionen werden nicht nach ihrer Zellzahl vermischt. Der volle Gridwert wird zusätzlich ausgewiesen, aber nicht anstelle der F-/lokalen Hintergrundwerte interpretiert. Die407 fernen Zellen können Gesamtwerte stark beeinflussen.','',
    '## 2. Konvergenz ist räumlich ungleich und nicht monoton','',
    table(['Region','t','RMS um Positionsmittel','mittlere Paardistanz'],[[labels[name],t,f"{float(v['rms_residual']):.6f}",f"{float(v['pair_mean_euclidean']):.6f}"] for name,t,v in selected]),'',
    f"Im F steigt die Streuung zunächst von {float(next(v['rms_residual'] for v in rt if v['region']=='F' and v['time']=='0')):.4f} auf {peak['F'][0]:.4f} bei t={peak['F'][1]} und fällt erst später auf0,1421. Im Hintergrund liegt das Maximum bei t={peak['local_background'][1]} mit {peak['local_background'][0]:.4f}. Der Seed kontrahiert dagegen von0,1963 auf0,01039. Damit gibt es spätere Annäherung, aber keine gleichmäßig monotone Konvergenz und keinen Nachweis eines einzigen identischen inneren Endzustands.",'',
    'V(r,t) ist die Population-Varianz über32 Organismen an **derselben** Position, Σüber16 Kanäle. Region-RMS=sqrt(mean_r V), nicht mean_r sqrt(V); beide stehen in region_time.tsv. Paar-RMS²=2·32/31·V wird positionsweise numerisch geprüft. Die496 Paare sind keine496 unabhängigen Organismen. Kurven sind reine Deskription, Einzelorganismuswerte zusätzlich gespeichert. Task25s über Raum UND0…48 gepoolter „Organismusanteil“ wird hier nicht als aktuelle Streuung bei48 ausgegeben.','',
    '## 3. Welche Richtungen tragen die Residuen?','',
    'Vor jeder Residual-PCA wird das Organismusmittel pro POSITION bei48 abgezogen. Die Kovarianz enthält deshalb Restabweichungen, nicht die durchschnittliche F-Geometrie. Alle32 Organismen, gleiche Zellgewichte, Populationsnenner; explorative beschreibende Achsen, keine eigenständigen dynamischen Moden.','',
    table(['Region','absolute Spur(C)','Residual-PR','PC1–3 Varianz %','parallel zu w:Varianz / Anteil','orthogonal:Varianz','parallel/orthogonal RMS'],
      [[labels[name],fmt(pca[name]['trace']),f"{pca[name]['participation_ratio']:.3f}",f"{100*sum(float(v['variance_fraction']) for v in pc if v['region']==name and int(v['pc'])<=3):.3f}",
        f"{pca[name]['readout_parallel_variance']:.6g} / {100*pca[name]['readout_parallel_fraction']:.3f}%",fmt(pca[name]['orthogonal_variance']),f"{pca[name]['parallel_RMS']:.6f} / {pca[name]['orthogonal_RMS']:.6f}"] for name in ('F','local_background')]),'',
    'Etwa85% der Restvarianz liegen im15D-Komplement des Readouts, aber rund14–15% in der einzelnen Readout-Richtung. Gegenüber einer isotropen16D-Verteilung (1/16=6,25% pro Richtung) ist dies kein besonders „neutraler“ Unterraum. Die Original-Logits streuen tatsächlich: F-Logit-RMS0,08559, Hintergrund0,06351. Gleiche Binärmasken bedeuten daher nicht gleiche Logits. Die kleinste positive F-Endlogit liegt bei '+f'{marginF:.4f}'+', der größte Hintergrund-Endlogit bei '+f'{marginBG:.4f}'+': Die Reststreuung überschreitet hier nicht die Schwarzschwelle.','',
    'Die Residuen liegen deutlich über der konservativen float32-ULP-RMS-Skala (regional ungefähr1,1–1,4×10⁻⁶); kein ausgewerteter Fall ist als numerisch nullnah markiert. Dies beweist numerisch echte Unterschiede in den gespeicherten Zuständen, keine biologische/funktionelle Relevanz. Kleinste Residual-Eigenwerte und absolute Skalen werden gespeichert; nach der vorab definierten1e−6-Gap-Regel sind die Haupt-Residualspektren nicht beinahe entartet.','',
    'Zur Identifikation der ersten drei Residualrichtungen folgen deren jeweils drei betragsgrößte Kanalladungen (h-Kanäle0…15). Die vollständigen16D-Achsen stehen in residual_pca.npz/residual_loadings.tsv; diese Kanalnamen haben keine vorgegebene biologische Bedeutung.','',
    table(['Region','Residual-PC','absoluter Eigenwert','Residualvarianz %','drei größte signed Ladungen'],top_loading_table),'',
    table(['Region','unveränderte globale PCs1–3:Restvarianz %','eigene Residual-PCs1–3 %','24-Fit-Basis auf8:Restenergie PC1–3 %'],
      [[labels[name],f"{100*sum(float(v['fraction']) for v in g if v['region']==name and int(v['global_PC'])<=3):.3f}",f"{100*sum(float(v['variance_fraction']) for v in pc if v['region']==name and int(v['pc'])<=3):.3f}",f"{100*pca[name]['heldout8_energy_PC1_3']:.3f}"] for name in ('F','local_background')]),'',
    'Die ursprüngliche Task25-Aufteilung wird offengelegt: Die Haupt-Residual-PCAs nutzen alle32 deskriptiv. Eine ergänzende24-Fit-PCA entfernt nur deren Positionsmittel und wird unverändert auf IDs24…31 angewendet; die8er-Restenergie ist ein Transfercheck, keine neue unabhängige Validierung oder Signifikanzprüfung. Die Beispiele IDs0…3 und das Paar0/1 waren vorab fixiert, nicht nach Effektstärke gewählt.','',
    '## 4. Gedächtnistest: F primär, Seed und Hintergrund explorativ','',
    'Primärstatistik S=sum(e(0)·e(t))/sqrt(sum||e(0)||²·sum||e(t)||²), über Organismen/Zellen/Kanäle der vorab festgelegten Region. Positionsmittel vor Vergleich entfernt; gemeinsame Seedmarkierung und deterministische räumliche Mittelstruktur tragen somit nicht zum Test bei. Kein künstlicher Epsilon-Nenner. Die Nenner sind hier stets positiv; bei echter Nullvarianz wäre S undefiniert.','',
    '999 reproduzierbare Zufallspermutationen kompletter Endorganismusfelder (PCG64-Seed280028), identische Blockzuordnung über alle Zellen/Kanäle und dieselben Permutationen an allen Endpunkten. Keine Zellpermutation. Primär F48, zweiseitig nach|S|. Endliche p-Auflösung1/1000: p=(1+#|S_perm|≥|S_obs|)/1000. Der signierte Perzentilwert und ein ergänzender positiver einseitiger p-Wert stehen separat in memory_tests.tsv; sie ersetzen den primären Test nicht.','',
    table(['Endpunkt bei48','S echt','Null Mittel ± SD','Differenz zur Null','standardisierter Effekt','zweiseitiger p'],
      [[labels[name]+(' **primär**' if name=='F' else ' explorativ'),f"{late[name]['S_observed']:+.6f}",f"{late[name]['null_mean']:+.6f} ± {late[name]['null_sd']:.6f}",f"{late[name]['difference_from_null']:+.6f}",f"{late[name]['standardized_effect']:+.3f}",f"{late[name]['p_two_sided']:.3f}"] for name in ('F','seed','local_background')]),'',
    f"**F48:** S={primary['S_observed']:.6f}, zweiseitig p={primary['p_two_sided']:.3f}; signiertes Perzentil {primary['percentile_signed']:.2f}%. 95%-Bootstrapintervall über1000 gepaarte Organismus-Resamplings mit erneuter Positionszentrierung: [{primary['bootstrap_CI025']:.6f}, {primary['bootstrap_CI975']:.6f}]. Damit **kein Nachweis eines Anfangsgedächtnisses im F mit diesem Test**. Kein Beweis vollständiger Informationslöschung.",'',
    '**Lokaler Hintergrund:** Der vorab als explorativ eingeordnete Rest S≈0,0582 ist klein, liegt aber klar oberhalb der Blocknull (p=0,001, untere Monte-Carlo-Auflösungsgrenze). Sein großer standardisierter Effekt entsteht auch durch die enge Nullverteilung; er bedeutet nicht, dass viel Anfangsinformation oder funktionell relevantes Gedächtnis gemessen wurde. Der primäre F-Test wird dadurch nicht nachträglich positiv umdefiniert. Der Seed zeigt keinen solchen Nachweis.','',
    table(['Region','t','S','p zweiseitig (außerF48 explorativ)'],[[labels[v['region']],v['time'],f"{v['S_observed']:+.6f}",f"{v['p_two_sided']:.3f}"] for v in r['memory_tests']]),'',
    'Die frühe Zuordnung ist erwartungsgemäß hoch und nimmt ab. Bei F32 ist noch eine Zuordnung erkennbar, bei48 im primären Test nicht mehr; dies ist eine zeitpunktspezifische Aussage, keine exakt bestimmte Vergessenszeit. Andere Regionen/Zeiten sind ergänzend und nicht anhand maximaler Signifikanz ausgewählt; keine post-hoc stärkste Region als Hauptergebnis.','',
    '### Differenzfeld-Richtungen und abhängige Paare','',
    table(['Region bei48','Paar-Differenzfeld-Kosinus Mittel','SD überPaare rein deskriptiv','SE aus32 Organismus-Jackknifes','Blocknull95%'],
      [[labels[name],f"{late[name]['pair_field_cosine_mean']:+.6f}",f"{late[name]['pair_field_cosine_sd_descriptive']:.6f}",f"{late[name]['pair_mean_organism_jackknife_SE']:.6f}",f"[{late[name]['pair_null_q025']:+.6f},{late[name]['pair_null_q975']:+.6f}]"] for name in ('F','seed','local_background')]),'',
    'Die496 Richtungsvergleiche teilen Organismen und sind nicht unabhängig. Unsicherheit wird deshalb per Leave-one-organism-out des Paarmittelwerts behandelt. Paar-Richtungskosinus über das ganze jeweilige Differenzfeld und Mittel der16D-Zellkosinus werden getrennt gespeichert. Ebenso pro Organismus Feldkosinus und Mittel positionsweiser16D-Kosinus, ohne hohe Gemeinsamkeiten durch den Seedmarker hineinzurechnen. Diese Nebenstatistiken ersetzen S nicht.','',
    '## 5. Vorab festgelegtes Paar0/1 und offene Fragen','',
    table(['Region, t=48','Mittel ||h0−h1||','RMS ||h0−h1||','Logit-Differenz RMS','sichtbar verschiedene Pixel'],
      [[labels[v['region']],f"{float(v['mean_distance']):.6f}",f"{float(v['RMS_distance']):.6f}",f"{float(v['logit_difference_RMS']):.6f}",v['visible_pixel_difference']] for v in examples if v['time']=='48']),'',
    'Für dieses feste Paar sind Phänotypen identisch, vollständige Zustände und Logits verschieden. Die Karten vergleichen0,2,6,16,32,48 mit gemeinsamen logarithmischen bzw. ausdrücklich symmetrisch-logarithmischen Skalen; keine unabhängige Autoskalierung und keine Glättung. Das Beispiel ist nur Illustration, die Zahlen stammen aus allen32 Organismen.','',
    '**A — Konvergenz:** Nach anfänglicher Verstärkung nähern sich gleichpositionale Zustände in den betrachteten Regionen wieder an, am Seed besonders stark. Bis48 wird keine exakte innere Identität erreicht und keine Aussage über einen eindeutigen asymptotischen Attraktor möglich. Sättigung oder kontraktive Dynamik können zum Abbau beitragen; diese rein beobachtende Auswertung trennt solche Mechanismen nicht.','',
    '**B — Versteckte Individualität:** Ja, numerisch klar aufgelöste positionelle h-Reste und auch Logitreste bleiben trotz gleicher Binärmasken. Die residualen Unterräume beschreiben diese Unterschiede, nicht automatisch dynamische Eigenmoden.','',
    '**C — Anfangsgedächtnis:** Im vorab primären F48-Test kein Nachweis; im lokalen Hintergrund ein kleiner explorativer positiver Zuordnungsrest. Eine direkte gleichpositionale lineare Ähnlichkeit kann nicht ausschließen, dass Information gedreht, nichtlinear, auf andere Zellen verteilt oder in schwachen Richtungen erhalten bleibt. Funktionsrelevanz, Langzeitpersistenz nach48 und Folgen für Robustheit/Regeneration bleiben ungeprüft.','',
    f"Alle Analysen verwenden ausschließlich Task25-Dateien, insgesamt32 Originalorganismen und0…48. Neue NCA-Rollouts0, Gewichtsänderungen0, Interventionen0, neuronale Fits0. Laufzeit der numerischen Auswertung {r['elapsed_seconds']:.3f}s auf lokaler CPU; Originaldaten/Quelldateien unverändert, Hashes und separate Verifikation liegen vor. Ergebnisse werden zusätzlich im entsprechenden Research-PC-Ordner abgelegt.",'',
    '![Zeitliche Streuung](individuality_time.png)','',
    '![Residuale Richtungen](residual_directions.png)','',
    '![Gedächtnis und Permutation](memory_permutation.png)','',
    '![Festes Beispielpaar](fixed_pair_0_1.png)','',
    '**Task28 abgeschlossen und zur Besprechung bereit. Keine neuen Rollouts und kein automatischer Task29.**','']
  import re
  text=re.sub(r'\b(Alle|alle|aller|allen|über|von|bei|bis|auf|aus|mit|nach|vor|den|die|der|des|dem|etwa|rund|nur|zwischen|Genau|genau|je|und|keine|Keine|im|zum|unter|um|in)(?=\d)',r'\1 ','\n'.join(lines))
  (ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
  write('figure_metadata.json',dict(time_RMS_log_limits=[vmin,vmax],fixed_pair_h_log_limits=[hmin,hmax],fixed_pair_logit_symlog_max=lmax,symlog_linthresh=1e-6,
    fixed_examples=[0,1,2,3],fixed_pair=[0,1],smoothing=False))
  print('Four figures and source-only German report written. No new simulation or fit.')

if __name__=='__main__':
  main()
