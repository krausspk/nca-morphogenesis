"""Scientific figure and German report from fixed, saved activation counts."""
import csv
import json
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import stats,events,uv,tsv
from simulate import EXPECTED,sha,NEIGHBORS

ROOT=Path(__file__).resolve().parent

def read(name):
    with (ROOT/name).open(encoding='utf-8') as f:return list(csv.DictReader(f,delimiter='\t'))

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',
        *['| '+' | '.join('—' if v is None else str(v) for v in row)+' |' for row in rows]])

def main():
    r=json.loads((ROOT/'results.json').read_text());simulation=json.loads((ROOT/'simulation.json').read_text());audit=json.loads((ROOT/'audit.json').read_text())
    assert r['plan_sha256']==sha(ROOT/'plan.json')==audit['plan_sha256']
    assert r['simulation_sha256']==sha(ROOT/'simulation.json')
    assert simulation['nca_weights_bitwise_unchanged'] and simulation['theta_bitwise_frozen_all_steps']
    assert simulation['h0_unique_count']==192
    assert sha(ROOT.parent/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt')==EXPECTED
    targetrows=read('target_organisms.tsv');summary=read('target_summary.tsv');neighbor=read('neighbors.tsv');bgrows=read('background_summary.tsv');pairrows=read('pair_order.tsv');orgrows=read('organism_events.tsv')
    checks=0;transient_tables={};bg_tables={};extra={};minblackconfidence=[]
    for sigma,n in ((0,128),(10,64)):
        raw=np.load(ROOT/f'raw_sigma{sigma}.npz')
        assert sha(ROOT/f'raw_sigma{sigma}.npz')==r['raw_sha256'][str(sigma)]
        on=np.unpackbits(raw['black_packed'],axis=-1,count=576,bitorder='little').astype(bool)
        ti=raw['target_indices'];mask=raw['target_mask'];watch=raw['watch_indices'];ll=raw['watch_logits']
        assert np.array_equal(on[:,:,watch],ll>0)
        # Independent per-trajectory event checks against stored tables (not a new rollout).
        for row in [x for x in targetrows if int(x['sigma'])==sigma]:
            i=int(row['organism']);j=int(row['pixel'])-1;index=ti[j];trajectory=on[i,:,index]
            times=np.flatnonzero(trajectory);first=int(times[0]) if len(times) else -1
            offs=np.flatnonzero(~trajectory);stable=(int(offs[-1])+1 if len(offs) else 0) if trajectory[-1] else -1
            assert (first,stable)==(int(row['first_on']),int(row['stable_on']))
            assert int(row['transitions'])==int(np.count_nonzero(np.diff(trajectory.astype(int))))
            checks+=1
        for row in [x for x in orgrows if int(x['sigma'])==sigma]:
            i=int(row['organism']);bg=on[i][:,~mask];ex=np.all(on[i]==mask,axis=1)
            assert int(row['max_simultaneous_false_black'])==int(bg.sum(1).max())
            assert int(row['ever_black_background_count'])==int(bg.any(0).sum())
            assert int(row['background_black_samples_total'])==int(bg.sum())
            observed=np.flatnonzero(ex);first=int(observed[0]) if len(observed) else -1
            assert int(row['first_exact'])==first
            assert (row['continuous_exact_after_first']=='True')==bool(first>=0 and ex[first:].all())
        for row in [x for x in summary if int(x['sigma'])==sigma]:
            values=np.array([int(v[row['event']]) for v in targetrows if int(v['sigma'])==sigma and v['pixel']==row['pixel']])
            st=stats(values)
            for key,value in st.items():
                assert row[key]=='' if value is None else np.isclose(float(row[key]),value)
        prs=[x for x in pairrows if int(x['sigma'])==sigma]
        for row in prs:
            assert int(row['A_before_B'])+int(row['tie'])+int(row['A_after_B'])==int(row['n_both_observed'])
        affected=[x for x in summary if int(x['sigma'])==sigma and x['event']=='stable_on' and int(x['transient_count'])>0]
        transient_tables[sigma]=affected
        bg_tables[sigma]=sorted([x for x in bgrows if int(x['sigma'])==sigma and int(x['ever_black_count'])>0],key=lambda x:(-int(x['ever_black_count']),float(x['u']),float(x['v'])))
        extra[sigma]=dict(background_positions_ever_any=len(bg_tables[sigma]),
            background_positive_at128=sum(int(x['black128_count']) for x in bg_tables[sigma]),
            background_positions_outside_local13=sum(abs(int(x['u']))>6 or abs(int(x['v']))>6 for x in bg_tables[sigma]))
        for row in affected:
            values=[v for v in targetrows if int(v['sigma'])==sigma and v['pixel']==row['pixel'] and v['transient_before_stable']=='True']
            delays=[int(v['stable_on'])-int(v['first_on']) for v in values if int(v['stable_on'])>=0]
            row['max_delay']=max(delays) if delays else None
            row['mean_delay_affected']=float(np.mean(delays)) if delays else None
    fig,axes=plt.subplots(2,5,figsize=(17,7),constrained_layout=True,gridspec_kw={'width_ratios':[1,1,1,1.35,1.1]})
    upper=max(float(v['median']) for v in summary if v['median'])
    upper_sd=max(float(v['sd']) for v in summary if v['event']=='stable_on' and v['sd'])
    palette={'seed':'#111111','above':'#d55e00','below':'#0072b2','left':'#009e73','right':'#b03291'}
    labels={'seed':'Seed','above':'oben','below':'unten','left':'links','right':'rechts'}
    for row,s in enumerate((0,10)):
        mask=np.array([[c=='1' for c in text] for text in __import__('targets').GLYPH])
        for col,(event,metric,title,vmax,cmap) in enumerate((('first_on','median','Median first_on',upper,'viridis'),('stable_on','median','Median stable_on',upper,'viridis'),('stable_on','sd','SD stable_on',upper_sd,'magma'))):
            values=np.full((8,8),np.nan);missing=np.zeros((8,8),bool)
            for v in summary:
                if int(v['sigma'])==s and v['event']==event:
                    rr=4-int(v['v']);cc=int(v['u'])+4
                    values[rr,cc]=float(v[metric]) if v[metric] else np.nan;missing[rr,cc]=int(v['n_missing'])>0
            ax=axes[row,col];im=ax.imshow(np.ma.masked_invalid(values),vmin=0,vmax=vmax,cmap=cmap,origin='upper')
            for rr,cc in zip(*mask.nonzero()):
                value=values[rr,cc];text=(f'{value:g}' if metric=='median' else f'{value:.1f}')+('*' if missing[rr,cc] else '')
                ax.text(cc,rr,text,ha='center',va='center',fontsize=7,color='white' if value/vmax<.55 else 'black')
            ax.scatter([4],[3],facecolors='none',edgecolors='#e41a1c',s=160,lw=1.4)
            ax.set(title=f'σ={s}° · {title}',xticks=(0,4,7),xticklabels=(-4,0,3),yticks=(0,3,7),yticklabels=(4,1,-3),xlabel='u',ylabel='v')
            if col==0:timeim=im
            if col==2:sdi=im
        ax=axes[row,3]
        for name in NEIGHBORS:
            rows=sorted([x for x in neighbor if int(x['sigma'])==s and x['cell']==name and int(x['time'])<=8],key=lambda v:int(v['time']))
            xx=[int(v['time']) for v in rows];yy=[float(v['logit_mean']) for v in rows]
            ax.plot(xx,yy,'o-',ms=3,label=labels[name],color=palette[name]);ax.fill_between(xx,[float(v['logit_q10']) for v in rows],[float(v['logit_q90']) for v in rows],alpha=.14,color=palette[name])
        ax.axhline(0,color='gray',ls='--',lw=.8);ax.set(title=f'σ={s}° · Nachbar-Logits',xlabel='t',ylabel='Logit-Mittel; Band: 10–90%',xticks=(0,2,4,6,8));ax.grid(alpha=.15)
        if row==0:ax.legend(fontsize=7,ncol=2,loc='upper left')
        # Same neighbor y-scale for both noise conditions, selected below from both rows.
        values=np.zeros((13,13));targetlocal=np.zeros((13,13),bool)
        for v in bgrows:
            if int(v['sigma'])==s and abs(int(v['u']))<=6 and abs(int(v['v']))<=6:values[int(v['v'])+6,int(v['u'])+6]=float(v['ever_black_rate'])
        for r0,c0 in np.array(__import__('targets').offsets('cpu')[0]).T:
            targetlocal[-r0+6,c0+6]=True
        ax=axes[row,4];bgim=ax.imshow(np.ma.array(values,mask=targetlocal),origin='lower',extent=(-6.5,6.5,-6.5,6.5),vmin=0,vmax=1,cmap='Reds')
        ax.contour(np.arange(-6,7),np.arange(-6,7),targetlocal,levels=[.5],colors='black',linewidths=.6)
        ax.set(title=f'σ={s}° · Hintergrund je schwarz',xlabel='u',ylabel='v',xticks=(-6,0,6),yticks=(-6,0,6))
    low=min(axes[j,3].get_ylim()[0] for j in range(2));high=max(axes[j,3].get_ylim()[1] for j in range(2))
    for j in range(2):axes[j,3].set_ylim(low,high)
    fig.colorbar(timeim,ax=axes[:,:2],orientation='horizontal',shrink=.65,pad=.07,label='Automatenschritt (nur beobachtete Ereignisse)')
    fig.colorbar(sdi,ax=axes[:,2],orientation='horizontal',shrink=.85,pad=.07,label='SD [Schritte]')
    fig.colorbar(bgim,ax=axes[:,4],orientation='horizontal',shrink=.85,pad=.07,label='Anteil Organismen [0,1]')
    fig.suptitle('F-R1: zeitliche Schwarzfärbung · 128 Starts bei 0°, 64 bei 10° · φ=0°\nRot: (u=0,v=+1); * fehlende stable_on-Werte separat ausgewiesen · stabil nur bis t=128',fontsize=12)
    fig.savefig(ROOT/'activation_timing.png',dpi=160,facecolor='white');plt.close(fig)
    c=r['cohorts'];fmt=lambda x:f'{x:.3f}'
    lines=['# Task24: Zeitliche Morphogenese-Karte des F','',
        '**Die Video-Hypothese bestätigt sich im Primärtest:** In allen128 unabhängigen Starts ist (u=0,v=+1) bei t=2 die einzige erste schwarze Zelle — sowohl unter den20 F-Zellen als auch im gesamten576-Zellen-Grid. Bei10° bleibt diese Zelle in allen64 Starts die einzige erste Zelle;63-mal bei2 und einmal bereits bei1.','',
        '## 1. Was bedeutet schwarz und stabil?','',
        'Schwarz genau bei Logit>0 (Sigmoid>0,5); Gleichheit bleibt weiß. t=0 wird mitgemessen. first_on ist der erste schwarze Zeitpunkt. stable_on ist der früheste Zeitpunkt, ab dem die Zelle in jedem erfassten Schritt bis einschließlich128 schwarz bleibt. Das ist keine unbegrenzte Stabilität. Fehlende Werte sind−1. Statistiken werden pro festem Pixel über Organismen berechnet, nicht mit Zellen als unabhängigen Replikaten.','',
        'Die Originalgeometrie ist geprüft: u rechts, v oben, (row,col)=(-v,u). Der mittlere Querbalken liegt bei v=+1 und u=−4…+1; die Zelle über dem Seed gehört dazu. Die Seedzelle selbst ist Hintergrund. Alle Starts haben bei t=0 ein vollständig weißes Readout.','',
        '## 2. Erste Zelle und frühe Nachbarwerte','',
        table(['σ','Starts','oben allein zuerst im F','oben allein zuerst im Grid','first_on oben =2','first_on oben =1','zuerst Hintergrund'],
            [[s,c[str(s)]['n'],c[str(s)]['above']['above_unique_first_F'],c[str(s)]['above']['above_unique_first_grid'],c[str(s)]['above']['first_on_exactly2'],
              c[str(s)]['above']['first_on']['n_observed']-c[str(s)]['above']['first_on_exactly2'],c[str(s)]['organisms_first_grid_contains_background']] for s in (0,10)]),'',
        table(['σ','Logit oben bei2 Mittel','10–90%','Min–Max','Sigmoid Mittel'],[[s,fmt(c[str(s)]['above']['logit2_mean']),f"{c[str(s)]['above']['logit2_q10']:.3f}…{c[str(s)]['above']['logit2_q90']:.3f}",
            f"{c[str(s)]['above']['logit2_min']:.3f}…{c[str(s)]['above']['logit2_max']:.3f}",fmt(c[str(s)]['above']['sigmoid2_mean'])] for s in (0,10)]),'',
        'Bei t=2 liegt diese Zelle in allen Starts klar über der0-Schwelle; das mittlere Sigmoid von etwa0,72 bedeutet aber keine nahezu1 gesättigte Schwarz-Konfidenz. Im einzigen10°-Start mit first_on=1 beträgt der Logit bei1 ungefähr0,133 (Sigmoid≈0,533), also eine frühe, noch schwellennahe Überschreitung. Es wird keine neue Schwelle eingeführt. Die fünf Nachbar-Logitkurven zeigen Messwerte, keine Zerlegung in Updatebeiträge.','',
        'Alle Zeitpunkte0…128 mit Mittel/SD, Median,10–90%, Min/Max, Sigmoidwerten und Schwarzquoten für Seed/oben/unten/links/rechts stehen in neighbors.tsv. Die Figur zeigt0…8 mit identischen Achsen. Als Zahlenkontrolle bei1/2:','',
        table(['σ','t','Zelle','schwarz / n','Logit Median','10–90%'],[[s,t,name,f"{v['black_count']}/{v['n']}",f"{float(v['logit_median']):.3f}",f"{float(v['logit_q10']):.3f}…{float(v['logit_q90']):.3f}"] for s in (0,10) for t in (1,2) for name in NEIGHBORS for v in neighbor if (int(v['sigma']),int(v['time']),v['cell'])==(s,t,name)]),'',
        '## 3. Räumliche Reihenfolge: überwiegend reproduzierbare partielle Ordnung','',
        table(['σ','Ungeordnete Paare','Relation in allen Starts identisch','Paare mit irgendeinem Gleichstand','Paare mit beiden strikten Reihenfolgen','Mittlere modale Relationshäufigkeit'],
            [[s,190,c[str(s)]['pair_order']['fixed_relation_all_organisms'],c[str(s)]['pair_order']['pairs_any_tie'],c[str(s)]['pair_order']['pairs_both_strict_orders'],fmt(c[str(s)]['pair_order']['mean_modal_relation_fraction'])] for s in (0,10)]),'',
        'Die20 Pixel liefern190 unterschiedliche ungeordnete Paare. Vergleichsrelation ist jeweils<,= oder>; eine Relation kann in allen Starts identisch auch dann sein, wenn sie ein Gleichstand ist. Viele Paare sind fest geordnet, nahe beieinander liegende Aktivierungszeiten zeigen Gleichstände und Vertauschungen. Deshalb wird kein eindeutiges Totalranking erzwungen. Paarzahlen sind deskriptive Merkmale dieser Organismen, keine190 unabhängigen statistischen Replikate. pair_order.tsv enthält beide Richtungen, alle Rohzählungen, explizite Nenner/Fehlwerte und P(<),P(=),P(>). Alle frühesten Gleichstände sind vollständig in results.json/earliest_events dokumentiert.','',
        '### Pro Zielpixel: erste und bis128 stabile Schwarzfärbung','',
        table(['σ','Pixel','(u,v)','first Median [10–90%]','stable Median [10–90%]','first Mittel ± SD','stable Mittel ± SD','nie / nicht stabil','transient / n'],
            [[s,j,f"({ff['u']},{ff['v']})",f"{float(ff['median']):g} [{float(ff['q10']):g}–{float(ff['q90']):g}]",f"{float(ss['median']):g} [{float(ss['q10']):g}–{float(ss['q90']):g}]",
              f"{float(ff['mean']):.2f} ± {float(ff['sd']):.2f}",f"{float(ss['mean']):.2f} ± {float(ss['sd']):.2f}",f"{ff['n_missing']}/{ss['n_missing']}",f"{ss['transient_count']}/{ss['n']}"]
             for s in (0,10) for j in range(1,21)
             for ff in summary if int(ff['sigma'])==s and int(ff['pixel'])==j and ff['event']=='first_on'
             for ss in summary if int(ss['sigma'])==s and int(ss['pixel'])==j and ss['event']=='stable_on']),'',
        'Mittel/SD/Quantile werden nur unter beobachteten Ereignissen berechnet; fehlende Werte werden nicht auf128 gesetzt. Bei10° fehlen zwei stable_on-Werte der unteren Stammzelle(u=−4,v=−3), also2/64 bzw.3,125% für dieses Pixel. Alle first_on-Werte sind beobachtet. Quantile sind linear interpoliert und dürfen daher nichtganzzahlig sein. Vollständige Fehlerraten und Wechselzahlen stehen in target_summary.tsv/target_organisms.tsv.','',
        '## 4. first_on ist nicht immer stable_on','',
        f"Bei0° zeigen {c['0']['target_cells_ever_transient']} von2560 Pixel-Organismus-Paaren in {c['0']['organisms_any_transient_target']}/128 Organismen vorübergehende Zielaktivierung; bei10° {c['10']['target_cells_ever_transient']} von1280 Paaren in {c['10']['organisms_any_transient_target']}/64 Organismen. Gemeint ist first_on<stable_on oder first_on beobachtet, aber stable_on fehlend.",'',
        table(['σ','(u,v)','betroffene Starts','stable fehlt','Max. Verzögerung bei Rückkehr','Mean Wechsel insgesamt / Max'],
            [[s,f"({v['u']},{v['v']})",f"{v['transient_count']}/{v['n']}",v['n_missing'],v['max_delay'],f"{float(v['mean_transitions']):.3f} / {v['max_transitions']}"] for s in (0,10) for v in transient_tables[s]]),'',
        'Im Primärtest beschränkt sich dies auf die obere Querbalkenzelle(−1,+4):8/128 Starts, jeweils drei Wechsel Weiß→Schwarz→Weiß→Schwarz. Die Median-Karten können seltene Episoden verdecken; deshalb sind SD, Einzelwerte und Übergangszahlen mitgeliefert. Bei10° sind mehrere obere Balkenzellen betroffen und in zwei Starts verliert die unterste Stammzelle ihre Schwarzfärbung ohne Rückkehr bis128.','',
        '## 5. Vorübergehend schwarze Hintergrundzellen','',
        table(['σ','je Organismus irgendwann schwarz, Mittel [Min–Max]','max. gleichzeitig falsch schwarz [Min–Max]','größter Anteil von556','Hintergrundpositionen jemals in Kohorte','Hintergrund schwarz bei128'],
            [[s,f"{c[str(s)]['ever_background_count']['mean']:.3f} [{c[str(s)]['ever_background_count']['min']}–{c[str(s)]['ever_background_count']['max']}]",
              f"{c[str(s)]['max_simultaneous_background']['mean']:.3f} [{c[str(s)]['max_simultaneous_background']['min']}–{c[str(s)]['max_simultaneous_background']['max']}]",
              f"{100*c[str(s)]['max_simultaneous_background_fraction']:.3f}%",extra[s]['background_positions_ever_any'],extra[s]['background_positive_at128']] for s in (0,10)]),'',
        'In jeder Kohorte gibt es zeitweilige falsche Schwarzfärbung, aber nie einen Hintergrundpixel vor oder gleich früh mit dem allerersten F-Pixel. Bei128 sind sämtliche556 Hintergrundzellen aller Starts wieder weiß. Das sind unerwünschte Readouts, keine als Zielaktivierung umgedeuteten Hintergrundereignisse. Die556 Positionen umfassen auch den Seed und nicht nur die nahe F-Umgebung.','',
        'Häufigste Hintergrundpositionen (gleich häufige werden nach Koordinate geordnet, keine Auswahl einzelner Organismen):','',
        table(['σ','(u,v)','jemals schwarz / n','first Median beobachtet','schwarze Samples Mittel / Max'],[[s,f"({v['u']},{v['v']})",f"{v['ever_black_count']}/{v['n']}",v['first_on_median_observed'],f"{float(v['mean_black_samples']):.3f} / {v['max_black_samples']}"] for s in (0,10) for v in bg_tables[s][:12]]),'',
        'Dauer wird als Zahl schwarzer Beobachtungen unter129 Stichproben t=0…128 gezählt, nicht als kontinuierliche Zeitdauer. Unterbrechungen bleiben über die vollständigen binären Trajektorien und Wechselzahlen rekonstruierbar. background_organisms.tsv enthält first_on, Gesamtdauer und Wechsel je Organismus/Position; background_summary.tsv enthält alle556 Positionen einschließlich nie schwarzer Zellen. time_summary.tsv enthält mittlere/SD/maximale gleichzeitig falsche Pixel je Zeitpunkt.','',
        '## 6. Vollständiges F und Wirkung von10°','',
        table(['σ','erste exakte Maske Median [Min–Max]','durchgehend exakt ab erster Bildung','exakt bei48','exakt bei128','irgendwann später dauerhaft exakt bis128'],
            [[s,f"{c[str(s)]['first_exact']['median']:g} [{c[str(s)]['first_exact']['min']}–{c[str(s)]['first_exact']['max']}]",f"{c[str(s)]['continuous_exact_after_first']}/{c[str(s)]['n']}",f"{c[str(s)]['exact48']}/{c[str(s)]['n']}",f"{c[str(s)]['exact128']}/{c[str(s)]['n']}",f"{c[str(s)]['stable_exact']['n_observed']}/{c[str(s)]['n']}"] for s in (0,10)]),'',
        'Alle Starts bilden irgendwann bis46 die exakte F-Maske, im Primärtest schon bis29. Bei0° bleibt sie ab ihrer ersten exakten Bildung in allen128 Starts erhalten. Bei10° bleiben59/64 ab ihrer ersten Bildung durchgehend exakt; drei weitere werden später erneut dauerhaft exakt und zwei sind am Ende wegen der weißen unteren Stammzelle fehlerhaft. Endexaktheit62/64 und kontinuierliche Erhaltung59/64 sind verschiedene Kriterien. Die Pixel-Mediane sind nicht der Gesamtbildungszeitpunkt: Fehlende F-Pixel und zusätzliche Hintergrundpixel müssen gleichzeitig verschwunden sein.','',
        '10° erhält die eindeutige erste Zelle und das frühe Grundmuster, erhöht aber Vertauschungen, Transienten, Hintergrundstreuung und die Streuung der Gesamtbildungszeit. Die Kohorten enthalten verschiedene unabhängige Starts und sind unterschiedlich groß; keine gepaarten Signifikanzbehauptungen.','',
        '## Beobachtungen für eine mögliche Task25','',
        'Die eindeutige frühe Schwellenüberschreitung oberhalb des Seeds, die vorhersagbare spätere räumliche Reihenfolge, die wiederkehrenden vorübergehenden Hintergrundpositionen sowie der instabilere obere Balken motivieren gezielte spätere Fragen nach den zugehörigen Zustands-/Updateverläufen. Zwei späte Verluste der unteren Stammzelle bei10° sind eine weitere konkrete Beobachtung. Diese zeitlichen Korrelationen identifizieren weder einen Mechanismus noch kausale Beiträge. Hier wurden keine Beiträge zerlegt, keine Zustände manipuliert und Task25 nicht gestartet.','',
        '## Audit, Daten und Budget','',
        f"Original-F-R1-Checkpoint bei2500, SHA {EXPECTED}; Modell/protocol/targets byteidentisch zu Task20. Seedtranslation an allen576 Orten, C4-Maskenrotation, mittlerer Querbalken, h-Form und t=0-Readout vor dem ersten Modellschritt geprüft. Unveränderte Initialisierung SD0,05/+2 auf vier Seedkanälen; gemessene Rausch-SD {simulation['initial_noise_sd']:.6f}. θ in jedem Schritt bitgleich, alle NCA-Gewichte vor/nachher bitgleich. Genau192 unabhängige Rollouts bis128 auf physischer GPU1, PyTorch {audit['torch']}, gesamte Simulationszeit {simulation['elapsed_seconds']:.3f}s. Keine Trainings-/Probe-Modelle, zusätzlichen Bedingungen oder längeren Rollouts.",'',
        'Rohdaten raw_sigma*.npz: vollständiges seedrelatives binäres Readout aller576 Zellen und129 Zeiten, mit packbits/little komprimiert; Logits für die Vereinigung aus20 Zielpixeln und Seed/vier Nachbarn (24 eindeutige Positionen), Seedpositionen, feste individuelle RNG-Seeds, Initialzustands-/Winkelhashes. Sigmoidwerte sind aus den gespeicherten float32-Logits rekonstruierbar. Bei anderen Zielpixeln können die in target_organisms.tsv gespeicherten Erst-Logits nahe0 liegen: Deren diskrete first_on-Zeiten können daher schwellenempfindlich sein. Die Hauptschwelle bleibt unverändert0. Keine16D-Vollgitter-Zeitreihen. plan.json wurde vor Simulation festgeschrieben; audit.json und verification.json dokumentieren Herkunft und Zählprüfungen. Alte Aufgaben unverändert.','',
        '![Aktivierungszeiten des F](activation_timing.png)','',
        '**Diagnosepilot abgeschlossen. Vollständig STOPP; keine automatische Folgeaufgabe.**','']
    text='\n'.join(lines)
    text=re.sub(r'\b(allen|aller|unter|über|von|bei|bis|auf|am|ab|mit|nach|vor|den|die|der|des|dem|aus|etwa|rund|nur|zwischen|Genau|genau|je|und|keine|Keine|Zeitpunkte|Nahe|nahe|unverändert)(?=\d)',r'\1 ',text)
    (ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
    (ROOT/'verification.json').write_text(json.dumps(dict(passed=True,pixel_trajectory_checks=checks,rollouts=192,max_time=128,
        t0_included=True,black_and_watch_logits_consistent=True,independent_background_count_checks=True,
        per_pixel_summary_checked=True,pair_counts_sum_to_denominator=True,no_new_rollouts=True,checkpoint_sha256=EXPECTED),indent=2)+'\n',encoding='utf-8')
    print('PASS: independent raw event/count checks; one figure and German report written.')

if __name__=='__main__':main()
