"""Five focused figures and explicit separation of observations/algebra/hypotheses."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analyze import read,ix,tsv
from prepare import ROOT,write,sha

def table(headers,rows):
  cell=lambda x:('—' if x is None else str(x)).replace('|','\\|')
  return '\n'.join(['| '+' | '.join(cell(x) for x in headers)+' |','|'+'|'.join(['---']*len(headers))+'|',
    *['| '+' | '.join(cell(x) for x in row)+' |' for row in rows]])

def main():
  r=json.loads((ROOT/'results.json').read_text());plan=json.loads((ROOT/'plan.json').read_text());sim=json.loads((ROOT/'simulation.json').read_text())
  archive=np.load(ROOT/'early_fields.npz');f={key:archive[key] for key in archive.files};mask=f['target_mask'];black=f['black_rate']
  assert r['plan_sha256']==sha(ROOT/'plan.json') and sim['max_time']==6 and sim['organisms']==32
  metadata={}
  def overlay(ax,t):
    grid=np.arange(-6,7)
    ax.contour(grid,grid,mask,levels=[.5],colors='black',linewidths=.4)
    current=black[t]>.5
    if current.any() and not current.all():
      ax.contour(grid,grid,current,levels=[.5],colors='#00a040',linewidths=.7)
    ax.plot([-4,-3,-2,-1,0,1],[1]*6,'D',ms=2,mfc='none',mec='#666666',mew=.5)
    ax.plot(0,0,'o',mfc='none',mec='black',ms=4,mew=.7);ax.plot(0,1,'*',mfc='#fff000',mec='black',ms=5,mew=.4)
    ax.plot(-1,4,'x',color='#c000a0',ms=4,mew=.8)
    ax.set_xticks((-6,0,6));ax.set_yticks((-6,0,6));ax.tick_params(labelsize=6)
  # Figure1: every mean field and every SD, same scale within PC/view.
  fig,axes=plt.subplots(6,7,figsize=(15,12),constrained_layout=True)
  limits=[]
  for k in range(3):
    for mode in range(2):
      row=2*k+mode;data=f['score_mean'][:,:,:,k] if mode==0 else f['score_sd'][:,:,:,k]
      limit=float(abs(data).max());limits.append(limit)
      for t in range(7):
        ax=axes[row,t];im=ax.imshow(data[t],origin='lower',extent=(-6.5,6.5,-6.5,6.5),vmin=-limit if mode==0 else 0,vmax=limit,cmap='coolwarm' if mode==0 else 'viridis')
        overlay(ax,t)
        if row==0:
          ax.set_title(f't={t}',fontsize=10)
        if t==0:
          ax.set_ylabel(f'PC{k+1} {"Mittel" if mode==0 else "SD"}\nv',fontsize=9)
        if row==5:
          ax.set_xlabel('u',fontsize=8)
      fig.colorbar(im,ax=axes[row,:],shrink=.7,pad=.01,label=f'PC{k+1} {"z" if mode==0 else "SD(z)"}')
  fig.suptitle('Feste globale Task25-PCA · 32 neue Organismen · keine Skalierung der h-Kanäle\nSchwarz: spätere F-Maske; Grün: aktuell mehrheitlich schwarz; ○ Seed, ★ A, ◇ mittlerer Balken, × (−1,+4)',fontsize=11)
  fig.savefig(ROOT/'early_field_mean_sd.png',dpi=150,facecolor='white');plt.close(fig);metadata['field_mean_sd_limits']=limits
  # Figure2: increments and actual signed contributions, not variance shares.
  fig,axes=plt.subplots(6,7,figsize=(15,11.5),constrained_layout=True);limits=[]
  for k in range(3):
    for view in (0,1):
      row=k if view==0 else k+3;data=f['delta_mean'][:,:,:,k] if view==0 else f['contribution_mean'][:,:,:,k]
      limit=float(abs(data).max());limits.append(limit)
      for t in range(7):
        ax=axes[row,t]
        if view==0 and t==6:
          ax.axis('off');continue
        im=ax.imshow(data[t],origin='lower',extent=(-6.5,6.5,-6.5,6.5),vmin=-limit,vmax=limit,cmap='coolwarm');overlay(ax,t+1 if view==0 else t)
        if t==0:
          ax.set_ylabel(f'{"Δz" if view==0 else "c"}{k+1}\nv',fontsize=9)
        ax.set_title(f'{t}→{t+1}' if view==0 else f't={t}',fontsize=8)
        if row==5:
          ax.set_xlabel('u',fontsize=8)
      fig.colorbar(im,ax=axes[row,:],shrink=.7,pad=.01,label=f'{"Δz" if view==0 else "a·z"} PC{k+1}')
  fig.suptitle('Änderungsfelder Δz (oben) und vorzeichenbehaftete Readout-Beiträge c=a·z (unten)\nMittel über32 Organismen; je Zeile feste symmetrische Skala. Grün: Readout am Ende des gezeigten Schritts.',fontsize=11)
  fig.savefig(ROOT/'increments_readout_maps.png',dpi=150,facecolor='white');plt.close(fig);metadata['increment_contribution_limits']=limits
  # Figure3: all middle-bar cells, with organism sample SD.
  series=read(ROOT/'early_cell_summary.tsv');bar=read(ROOT/'bar_first_on.tsv');changes=read(ROOT/'neighbor_change_summary.tsv');ns=read(ROOT/'neighbor_summary.tsv')
  colors={0:'#d55e00',-1:'#0072b2',-2:'#009e73',-3:'#b03291',1:'#aa8800',-4:'#555555'}
  fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
  for ax,key in zip(axes.flat,('z1','z2','z3','logit')):
    for uu in (0,-1,-2,-3,1,-4):
      rows=sorted([v for v in series if v['cell']=='bar_'+str(uu)],key=lambda v:int(v['time']))
      mean=np.array([float(v[key+'_mean']) for v in rows]);sd=np.array([float(v[key+'_sd']) for v in rows])
      ax.plot(range(7),mean,'o-',ms=3,color=colors[uu],label=f'u={uu}, v=+1');ax.fill_between(range(7),mean-sd,mean+sd,color=colors[uu],alpha=.12)
    ax.axhline(0,color='gray',lw=.5,ls='--');ax.set(title=key,xlabel='t',ylabel='Mittel ± SD, n=32',xticks=range(7));ax.grid(alpha=.15)
  axes[0,0].legend(fontsize=8,ncol=2)
  fig.suptitle('Beginn des mittleren Balkens · Vorzeichen unverändert aus Task25\nPC1-Maximum ist kein Schwarz-Schwellenkriterium: a1<0. Fensterende ist kein nachgewiesener Gipfel.',fontsize=12)
  fig.savefig(ROOT/'middle_bar_traces.png',dpi=160,facecolor='white');plt.close(fig)
  # Figure4: early asymmetry, algebra at A and each observed middle crossing, negative controls.
  fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
  neighbor_names=('above','below','left','right');N={'above':'oben','below':'unten','left':'links','right':'rechts'}
  comp=['delta_c1','delta_c2','delta_c3','delta_rest'];component_colors=['#0072b2','#d55e00','#009e73','#777777']
  for j,key in enumerate(comp):
    vals=[float(next(v[key+'_mean'] for v in changes if v['neighbor']==name and v['transition']=='1')) for name in neighbor_names]
    axes[0,0].bar(np.arange(4)+(j-1.5)*.18,vals,.17,color=component_colors[j],label=key)
  axes[0,0].set_xticks(range(4));axes[0,0].set_xticklabels([N[n] for n in neighbor_names]);axes[0,0].set(title='Vier Seednachbarn: Beiträge zur Änderung1→2',ylabel='ΔLogit-Einheiten');axes[0,0].legend(fontsize=7,ncol=2);axes[0,0].axhline(0,color='gray',lw=.5)
  A=sorted([v for v in series if v['cell']=='bar_0'],key=lambda v:int(v['time']))
  axes[0,1].plot(range(7),[float(v['logit_mean']) for v in A],color='black',lw=2,label='Logit')
  for key,color in zip(('c1','c2','c3','rest_contribution'),component_colors):
    axes[0,1].plot(range(7),[float(v[key+'_mean']) for v in A],color=color,label=key)
  axes[0,1].axhline(r['b_eff'],color='gray',ls='--',label='b_eff konstant');axes[0,1].axhline(0,color='gray',lw=.5);axes[0,1].set(title='A=(0,+1): exakte Beitragsebenen',xlabel='t',ylabel='Logit-Einheiten');axes[0,1].legend(fontsize=7,ncol=2)
  cross=read(ROOT/'bar_crossings.tsv');counts=[]
  for j,key in enumerate(('delta_c1_at_crossing','delta_c2_at_crossing','delta_c3_at_crossing','delta_rest_at_crossing')):
    means=[];sds=[]
    for uu in (0,-1,1,-2):
      vals=[float(v[key]) for v in cross if int(v['u'])==uu and v[key]!=''];means.append(np.mean(vals));sds.append(np.std(vals,ddof=1))
    axes[1,0].bar(np.arange(4)+(j-1.5)*.18,means,.17,yerr=sds,capsize=2,color=component_colors[j],label=key.replace('_at_crossing',''))
  for uu in (0,-1,1,-2):
    counts.append(sum(int(v['u'])==uu and v['first_on_to6']!='-1' for v in cross))
  axes[1,0].set_xticks(range(4));axes[1,0].set_xticklabels([f'u={uu}\nn={n}' for uu,n in zip((0,-1,1,-2),counts)]);axes[1,0].set(title='Eigener Crossing-Schritt je Organismus, bis6',ylabel='Δ Beitrag Mittel ± SD');axes[1,0].axhline(0,color='gray',lw=.5)
  patterns=r['pattern_summary'];groups=[v['group'] for v in patterns];labels=['F-Crossing','BG transient','BG nie schwarz']
  for j,(key,label) in enumerate((('z1_decreases','z1 fällt'),('z2_sign_flip','z2 Vorzeichenwechsel'),('z3_sign_flip','z3 Vorzeichenwechsel'))):
    axes[1,1].bar(np.arange(3)+(j-1)*.24,[v[key+'_mean'] for v in patterns],.23,label=label)
  axes[1,1].set_xticks(range(3));axes[1,1].set_xticklabels(labels,fontsize=8);axes[1,1].set(title='Historische8: Muster sind nicht F-spezifisch',ylabel='Anteil, erst je Organismus gemittelt',ylim=(0,1.12));axes[1,1].legend(fontsize=7)
  fig.suptitle('Algebraische Readout-Zerlegung und räumliche Asymmetrie, keine Zerlegung des Update-Mechanismus\nHistorische Crossing-Kontrolle unten rechts: vorhandene Task25-Testorganismen, kein neuer Langzeitlauf.',fontsize=11)
  fig.savefig(ROOT/'readout_asymmetry.png',dpi=160,facecolor='white');plt.close(fig)
  # Figure5: planned predictor comparison; no best-test-model selection.
  pm=[v for v in r['prediction_summary'] if v['split']=='test'];order=['all_white','z1','z1_z2','z1_z2_z3','c1_c2_c3'];lookup={v['model']:v for v in pm}
  pp=np.load(ROOT/'prediction_probabilities.npz');fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
  for j,key in enumerate(('ROC_AUC','AP')):
    axes[0,0].bar(np.arange(5)+(j-.5)*.35,[lookup[n][key+'_mean'] for n in order],.34,label=key)
  axes[0,0].set_xticks(range(5));axes[0,0].set_xticklabels(['weiß','z1','z12','z123','c123']);axes[0,0].set(title='Rangprüfung: 8 gehaltene Testorganismen',ylim=(0,1.12));axes[0,0].legend(fontsize=8)
  for j,key in enumerate(('precision','recall','F1')):
    axes[0,1].bar(np.arange(5)+(j-1)*.24,[lookup[n][key+'_mean'] for n in order],.23,label=key)
  axes[0,1].set_xticks(range(5));axes[0,1].set_xticklabels(['weiß','z1','z12','z123','c123']);axes[0,1].set(title='Feste Schwelle0,5; klassengewichteter Fit',ylim=(0,1.12));axes[0,1].legend(fontsize=8)
  for ax,name in zip(axes[1],('z1','z1_z2_z3')):
    image=ax.imshow(pp[name][24:].mean(0).reshape(13,13),origin='lower',extent=(-6.5,6.5,-6.5,6.5),vmin=0,vmax=1,cmap='viridis');overlay(ax,2)
    ax.set(title=name+': mittlerer Testscore aus t=1',xlabel='u',ylabel='v')
  fig.colorbar(image,ax=axes[1],shrink=.8,label='Logistischer Score (nicht kalibriert)')
  fig.suptitle('Einzelzell-Vorhersage „schwarz bei2“ · global feste PCs bei1 · keine Koordinaten/Masken als Inputs\n16 Fit /8 Validation /8 Test, nach Organismen; kein Tuning. Ein positives Pixel unter169 je Organismus.',fontsize=11)
  fig.savefig(ROOT/'simple_prediction.png',dpi=160,facecolor='white');plt.close(fig)
  write('figure_metadata.json',metadata)
  # Compact report and tables tie early evidence to fixed historical reference times.
  reference=read(ROOT/'historical_reference_summary.tsv');fmt=lambda x:f'{float(x):.3f}'
  tuplez=lambda row,stage:'('+', '.join(f"{float(row['z'+str(k)+'_'+stage+'_mean']):+.2f}" for k in (1,2,3))+')'
  tupled=lambda row:'('+', '.join(f"{float(row['delta_z'+str(k)+'_mean']):+.2f}" for k in (1,2,3))+')'
  A1=next(v for v in A if v['time']=='1');A2=next(v for v in A if v['time']=='2')
  nd=lambda name,t:next(v for v in changes if v['neighbor']==name and v['transition']==str(t))
  lines=['# Task27: Beginn der F-Morphogenese im festen PCA-Raum','',
    '**Frühes Muster:** Der Beginn des mittleren Balkens lässt sich als gerichtete, räumlich versetzte Entwicklung weniger beobachteter Felder beschreiben. In dieser Basis ist die readoutfördernde PC1-Bewegung ein **Fallen von z1**, weil a1<0. PC3 unterstützt die frühe Logitzunahme, PC2 wirkt in der algebraischen Summe meist dagegen. Das ist keine kausale Zerlegung des nichtlinearen Update-Schritts.','',
    '## Daten, feste Basis und Reichweite','',
    '32 neue unabhängige Organismen, Pose0°,σ0°, Original-F-R1 (Task20, Update2500), exakt t=0…6. Unveränderte globale PCA aus Task25, kein Neufit und keine Frühzeit-PCA. Hauptkarten/Statistiken über alle32 Organismen; Streuung ist Stichproben-SD über Organismen, keine Zell-Pseudoreplikation. Für spätere Crossings der20 Zielzellen werden ausschließlich vorhandene8 gehaltene Task25-Organismen benutzt. Diese historische Ergänzung wird nicht als Verlängerung oder als neue Replikation der32er-Kohorte ausgegeben.','',
    f"Die algebraische Prüfung auf allen frühen Vollgittern liefert max|Δh|={r['checks']['h_reconstruction_max_abs']:.3g}, max|ΔLogit|={r['checks']['logit_reconstruction_max_abs']:.3g}, keine binären Abweichungen. Globaler Mittelwert und Vorzeichen unverändert; homogene Offsets bei0 stammen aus der zeitübergreifenden Zentrierung. Die Prädiktor-Standardisierung ist davon getrennt und ändert die PCA-Felder nicht.",'',
    '## A. Frühe Felder und gerichtete Balkenbildung','',
    'Alle32 Starts bleiben bis1 weiß und zeigen bei2 ausschließlich A=(0,+1) schwarz. Danach wird zuerst die linke Nachbarzelle(−1,+1), später die rechte(+1,+1) und die weiter linke(−2,+1) sichtbar. Die Entwicklung ist räumlich asymmetrisch, nicht einfach eine nur nach links laufende oder überall gleich schnelle Front.','',
    table(['Balken u, v=+1','bis6 aktiviert /32','first_on Median [Min–Max] beobachtet','Median argmax z1 in0…6','Median argmin z1','kleinstes Δz1: Median Übergang','min. mittleres Δz1'],
      [[v['u'],v['n_observed_by6'],f"{v['first_median']} [{v['first_min']}–{v['first_max']}]" if v['n_observed_by6'] else 'bis6 unbeobachtet',v['z1_argmax_median'],v['z1_argmin_median'],f"{v['strongest_fall_transition_median']}→{v['strongest_fall_transition_median']+1}",f"{f['delta_mean'][:,7,int(v['u'])+6,0].min():+.3f}"] for v in r['bar_first']]),'',
    'Die Maxima von z1 liegen typischerweise bei0 an A, bei1 links davon, bei2 rechts und bei3 an(−2,+1). Das ist eine kleine anfängliche Gegenbewegung vor dem späteren Fallen und **kein** universelles PC1-Maximum-Schwellenkriterium. Bei u=−3/−4 liegt das Maximum am rechten Fensterrand6; ein eigentlicher Gipfel ist dort nicht beobachtet. Auch die Minima mehrerer aktiver Zellen bei6 sind randzensiert. Bei diesen Grenzen darf keine vollständige laufende Welle mit gemessener Geschwindigkeit behauptet werden.','',
    'Δz1 und Δz3 machen lokale, mit Verzögerung räumlich weiterreichende Veränderungen deutlicher sichtbar als die absolut zentrierten Felder. Vor der Schwarzschwelle existieren bereits kleine Feldänderungen. Zunahme von z2 kann einem positiven Readout vorangehen, ist bei a2<0 aber selbst ein negativer Beitrag. Ein solches Vorläufersignal ist weder ein eigener universeller Schwellwert noch ein Beweis kausaler Vorbereitung der Figur. Mittelwert- und SD-Karten sowie Inkremente und deren SD liegen vollständig vor.','',
    'Bei den bis6 noch nicht aktiven Balkenzellen u=−3/−4 steigt z1 im Mittel während des ganzen Fensters: Dort ist der Index des kleinsten Inkrements kein wirkliches „stärkstes Fallen“. An A wechselt der Mittelwert von z3 erst bei4 und von z2 erst bei5 das Vorzeichen, also nach first_on=2. Frühere Amplitudenänderung und später Vorzeichenwechsel sind verschiedene Beobachtungen. Der obere Balken ist in0…6 noch keine vollständige vorgezeichnete F-Struktur; die markierte empfindliche Zelle(−1,+4) bleibt in allen32 Starts bis6 weiß (Task24-Referenz-first_on=12). Ihre Feldwerte sind in early_cell_series.tsv enthalten.','',
    '## B. Warum A bei2 die Readoutschwelle überschreitet — exakt algebraisch','',
    f"a1={r['a'][0]:+.6f}, a2={r['a'][1]:+.6f}, a3={r['a'][2]:+.6f}; b_eff={r['b_eff']:+.6f}. Für die32 neuen Starts steigt A im Mittel von Logit {float(A1['logit_mean']):+.3f} bei1 auf {float(A2['logit_mean']):+.3f} bei2. Es gilt exakt Δℓ=Δc1+Δc2+Δc3+ΔRest; die Baseline ändert sich um0.",'',
    table(['Seednachbar','Schritt','Δz1','Δz2','Δz3','Δc1','Δc2','Δc3','ΔRest','Δℓ'],
      [[v['neighbor'],f"{v['transition']}→{int(v['transition'])+1}",*[f"{float(v[key+'_mean']):+.4f}" for key in ('delta_z1','delta_z2','delta_z3','delta_c1','delta_c2','delta_c3','delta_rest','delta_logit')]] for v in changes]),'',
    'An A ist der positive Beitrag des fallenden z1 bereits0→1 am stärksten;1→2 liefert er ungefähr+1,045 Logiteinheiten, PC3 ungefähr+0,252, PC2 ungefähr−0,091 und der Rest+0,043. Unterhalb/rechts des Seeds ist Δc1 im zweiten Schritt negativ; links ist Δc1 positiv, wird aber stark durch Δc2 kompensiert. Das beschreibt die unterschiedliche Readoutprojektion der gemessenen Zustandsänderungen. Es erklärt noch nicht, warum der Update-MLP genau diese h-Änderungen produziert.','',
    'Für A, die folgenden Balkenzellen und alle vier Seednachbarn liegen z1/z2/z3, signed Beiträge und Logits als Einzelorganismusreihen und Mittel±SD vor. bar_crossings.tsv zerlegt den eigenen ersten Crossing-Schritt nur dort, wo er bis6 tatsächlich beobachtet ist (A32/32, links32/32, rechts32/32, weiter links25/32); fehlende Ereignisse werden nicht auf6 gesetzt.','',
    '### Vier unmittelbare Seednachbarn bei0/1/2','',
    table(['Nachbar','t','(z1,z2,z3) Mittel','Logit Mittel ± SD'],[[v['neighbor'],v['time'],'('+', '.join(f"{float(v['z'+str(k)+'_mean']):+.3f}" for k in (1,2,3))+')',f"{float(v['logit_mean']):+.3f} ± {float(v['logit_sd']):.3f}"] for v in ns]),'',
    '## C. Alle20 F-Zellen: Brücke zu den Task24-Aktivierungszeiten','',
    'Die folgende Tabelle benutzt ausdrücklich die sigma0-Mediane aus Task24 als **feste Referenzzeiten**, ausgewertet in den8 vorhandenen Task25-Testorganismen. Ein Task24-Median muss dort nicht mit dem first_on jedes einzelnen Organismus zusammenfallen. Deshalb werden ergänzend tatsächliche organismusspezifische Crossings getrennt ausgewertet; keine erfundenen t>6-Werte der neuen Kohorte. Mittelwerte hier über8 historische Organismen; alle SD/Einzelwerte in TSV.','',
    table(['Pixel','(u,v)','Task24 t_on','z bei t_on−1','z bei t_on','Δz','z bei t_on+1'],[[v['pixel'],f"({v['u']},{v['v']})",v['task24_median_first'],tuplez(v,'before'),tuplez(v,'at'),tupled(v),tuplez(v,'after')] for v in reference]),'',
    'Ein eigener Crossing-Vergleich dieser8 historischen Organismen zeigt: z1 fällt an allen160 F-Erstcrossings. Ein z2-Vorzeichenwechsel tritt aber nur in durchschnittlich3,125% der F-Crossings auf, bei z3 in14,375%. Ein universeller PC2-Vorzeichenwechsel ist damit nicht zu sehen. Diese Prozentsätze wurden erst je Organismus und dann über8 gemittelt.','',
    table(['Historische Kontrollgruppe','z1 fällt, Anteil Mittel ± SD','z2 wechselt Vorzeichen','z3 wechselt Vorzeichen'],
      [[v['group'],f"{v['z1_decreases_mean']:.4f} ± {v['z1_decreases_sd']:.4f}",f"{v['z2_sign_flip_mean']:.4f}",f"{v['z3_sign_flip_mean']:.4f}"] for v in r['pattern_summary']]),'',
    'Das Fallen von z1 ist **nicht F-spezifisch**: Es tritt auch bei sämtlichen vorübergehenden Hintergrund-Erstcrossings auf. Diese Zellen sind bei48 wieder weiß; nur Stabilität bis zum Beobachtungsende wird damit beurteilt. Nie schwarze Hintergrundzellen werden an denselben unterschiedlichen Task24-Referenzzeiten verglichen (nicht an erfundenen Crossings). Dort fällt z1 nur bei etwa5,7% der Zell-Zeit-Beobachtungen. Die Kontrollgruppen besitzen unterschiedliche Positions-/Ereignisverteilungen; dies sind keine kausalen oder exakt zeit-/positionsgematchten Tests.','',
    '## D. Kleine Vorhersageprüfung t=1→2','',
    'Vier vorab festgelegte logistische Modelle, Inputs ausschließlich derselben Zelle bei1. Organismus-Split16 Fit/8 Validation/8 Test; keine Optimierung anhand Validation/Test, feste L2=0,01 und Scoregrenze0,5. Fitfeature-Standardisierung nur aus16 Fitorganismen. Klassenbalancierte Lossgewichte verhindern Dominanz der weißen Klasse; die Scores sind deshalb **keine kalibrierten Wahrscheinlichkeiten** der seltenen Schwarzereignisse.','',
    table(['Modell','ROC-AUC','Average precision','Balanced accuracy','Precision','Recall','F1','Falsche Positive/Organismus'],
      [[name,*[f"{lookup[name][key+'_mean']:.4f} ± {lookup[name][key+'_sd']:.4f}" for key in ('ROC_AUC','AP','balanced_accuracy','precision','recall','F1','FP')]] for name in order]),'',
    'Bei jedem Testorganismus ist genau ein Pixel unter169 bei2 schwarz. „Alles weiß“ erreicht deshalb schon99,41% gewöhnliche Accuracy, aber Recall0 und Balanced Accuracy0,5; gewöhnliche Accuracy allein ist hier irreführend. Bereits z1 ordnet A in allen8 Testorganismen an Rang1 (AUC/AP=1). Die feste0,5-Grenze liefert jedoch zusätzliche falsche Positive: mittlere Precision0,6875 mit z1,0,875 mit z123. Drei Felder verbessern in diesem kleinen Test die Abgrenzung, ohne die ohnehin perfekte Rangordnung zu verbessern.','',
    f"c123 und z123 sind nach Fitstandardisierung bis auf Vorzeichen dieselbe invertierbare Darstellung: Ihre Scores unterscheiden sich maximal {r['checks']['c123_z123_predictor_max_abs']:.3g}. Das ist kein unabhängiger zusätzlicher Informationsgewinn der Beiträge. Die beiden anderen PC-Kombinationen werden ebenfalls vollständig berichtet; kein bestes Modell anhand Test ausgewählt.",'',
    'Die Prüfung betrifft ausschließlich eine frühe einzelne Schwarzstelle bei fester Pose0°/σ0°. Sie belegt weder Vorhersage des ganzen F noch Orientierungsgeneralisierung, Positionsdekodierung, einen kausalen PC1-Mechanismus oder spätere Schwärzungswellen. Acht gehaltene Testorganismen und eine gemeinsame geometrische Bedingung begrenzen die Generalisierung.','',
    '## Drei Interpretationsebenen','',
    '**A — Beobachtete Feldmuster:** Reproduzierbare lokale Änderungen beginnen am Seedumfeld und erreichen benachbarte Balkenzellen zu unterschiedlichen Zeiten. Links und rechts sind nicht symmetrisch; innerhalb0…6 sieht man den Beginn einer gerichteten Entwicklung, keine vollständig rekonstruierte Frontdynamik.','',
    '**B — Exakte algebraische Readout-Zerlegung:** Vorzeichen und Summe aₖzₖ erklären quantitativ, weshalb die beobachteten h-Zustände die schwarze Schwelle überschreiten. Global-PC1 fällt dabei typischerweise; PC2 muss nicht sein Vorzeichen wechseln, und ähnliche Crossing-Muster existieren im transient schwarzen Hintergrund.','',
    '**C — Mechanistische Hypothesen:** Die Kopplung der verborgenen Felder könnte eine gerichtete Verstärkung/Verschiebung im Seedumfeld erzeugen. Diese Analyse bestimmt aber weder die kausalen Beiträge der Wahrnehmungs-/MLP-Terme noch natürliche Eigenmoden oder die Notwendigkeit einzelner PCs. Es gibt hier keine neue Intervention und kein Zerlegen des Update-Mechanismus. Task26 ist kein Ersatz für einen solchen Nachweis pro beobachtetem frühen Feld.','',
    f"Budget und Kontrolle: genau32 neue Rollouts bis6, {sim['elapsed_seconds']:.3f}s auf physischer GPU1,32 eindeutige Startzustände mit Seeds271000…271031. Winkel in jedem Schritt bitgleich, Checkpoint/Basis unverändert. Keine32→64-Erweiterung,σ10-Kontrolle oder PCA-Neufits. Historische Daten nur lesend benutzt; Originalaufgaben unverändert. Vollständige Rohdaten, alle Karten/SD/Inkremente, Crossing- und Prädiktortabellen sind gespeichert.",'',
    '![Frühe Felder und Streuung](early_field_mean_sd.png)','',
    '![Inkremente und signed Beiträge](increments_readout_maps.png)','',
    '![Balkenzellen über Zeit](middle_bar_traces.png)','',
    '![Readout und Asymmetrie](readout_asymmetry.png)','',
    '![Einfache Prädiktoren](simple_prediction.png)','',
    '**Task27 abgeschlossen. Keine automatische Folgeaufgabe.**','']
  import re
  text=re.sub(r'\b(Alle|alle|aller|allen|über|von|bei|bis|auf|aus|mit|nach|vor|den|die|der|des|dem|etwa|rund|nur|zwischen|Genau|genau|je|und|keine|Keine|im|zum|unter|um|in)(?=\d)',r'\1 ','\n'.join(lines))
  (ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
  print('Five focused figures and German report written; no simulation or predictor refitting.')

if __name__=='__main__':
  main()
