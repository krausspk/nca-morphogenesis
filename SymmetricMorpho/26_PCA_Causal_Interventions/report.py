"""Three descriptive figures, paired summaries, no simulation or direction fit."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import tsv,index,distances
from prepare import ROOT,sha,write

def read(name):
    with (ROOT/name).open(encoding='utf-8') as f:return list(csv.DictReader(f,delimiter='\t'))
def table(headers,rows):
    cell=lambda v:('—' if v is None else str(v)).replace('|','\\|')
    return '\n'.join(['| '+' | '.join(cell(v) for v in headers)+' |','|'+'|'.join(['---']*len(headers))+'|',
        *['| '+' | '.join(cell(v) for v in row)+' |' for row in rows]])

def main():
    r=json.loads((ROOT/'results.json').read_text());plan=json.loads((ROOT/'plan.json').read_text());sim=json.loads((ROOT/'simulation.json').read_text())
    assert r['plan_sha256']==sha(ROOT/'plan.json') and r['simulation_sha256']==sha(ROOT/'simulation.json')
    assert sim['complete'] and sim['branch_trajectories']==432 and sim['max_time']==48
    counts={v['name']:v for v in r['counts']};summary={v['condition']:v for v in r['summary']}
    act=read('activation_summary.tsv');hidden=read('hidden_summary.tsv');logits=read('logit_summary.tsv');effects=read('organism_effects.tsv');shifts=read('activation_shifts.tsv')
    hiddenlookup={(v['condition'],int(v['time']),v['shell']):v for v in hidden}
    condition_names=[v['name'] for v in r['counts'] if v['branch']>=2]
    # A delayed per-pixel crossing is not conflated with whole-F formation time.
    context=[];rawcache={}
    for v in shifts:
        if v['delta_first_on'] and abs(int(v['delta_first_on']))>1:
            i=int(v['organism']);rawcache.setdefault(i,np.load(ROOT/'raw'/f'organism_{i:02d}.npz'))
            raw=rawcache[i];b=int(v['branch']);idx=int(raw['target_indices'][int(v['pixel'])-1]);on=raw['logits'].reshape(18,49,576)>0
            def stable(a):
                if not a[-1]:return -1
                offs=np.flatnonzero(~a);return int(offs[-1]+1) if len(offs) else 0
            context.append(dict(organism=i,condition=v['condition'],pixel=int(v['pixel']),u=int(v['u']),v=int(v['v']),
                first_control=int(v['first_on_control']),first_intervention=int(v['first_on_intervention']),delta_first=int(v['delta_first_on']),
                stable_control_to48=stable(on[0,:,idx]),stable_intervention_to48=stable(on[b,:,idx])))
    tsv('large_shift_context.tsv',context)
    # Figure1: all16 interventions, mean over paired organism differences, signs separate.
    facets=(('A',1),('A',-1),('S',1),('S',-1));families=('P','O2','O3','OR')
    maps={};vmax=max(abs(float(v['delta_first_on_mean'])) for v in act if v['delta_first_on_mean'])
    fig,axes=plt.subplots(4,4,figsize=(12,10),constrained_layout=True)
    for row,(site,sign) in enumerate(facets):
        for col,family in enumerate(families):
            name=f'{site}_{family}_{"plus" if sign>0 else "minus"}';data=np.full((8,8),np.nan)
            for v in act:
                if v['condition']==name:data[4-int(v['v']),int(v['u'])+4]=float(v['delta_first_on_mean']) if v['delta_first_on_mean'] else np.nan
            maps[name]=data;ax=axes[row,col];im=ax.imshow(np.ma.masked_invalid(data),cmap='coolwarm',vmin=-vmax,vmax=vmax)
            for rr,cc in zip(*np.isfinite(data).nonzero()):
                value=data[rr,cc]
                if abs(value)>=.5:ax.text(cc,rr,f'{value:+.2f}',ha='center',va='center',fontsize=7,color='white' if abs(value)>.65*vmax else 'black')
            n=counts[name]['changed_first_organisms'];ax.set_title(f'{site} {family}{"+" if sign>0 else "−"} · {n}/24 geändert',fontsize=9)
            ax.set_xticks((0,4,7));ax.set_xticklabels((-4,0,3));ax.set_yticks((0,3,7));ax.set_yticklabels((4,1,-3));ax.tick_params(labelsize=7)
            if col==0:ax.set_ylabel('v')
            if row==3:ax.set_xlabel('u')
    fig.colorbar(im,ax=axes,shrink=.65,label='Mittleres gepaartes Δfirst_on [Schritte]; + später, − früher')
    fig.suptitle('Einmaliger Impuls nach t=1 · 24 gepaarte Starts pro Bedingung\nA=(0,+1), S=Seed · Beschriftung ab |Mittelwert|≥0,5; alle Werte in TSV',fontsize=12)
    fig.savefig(ROOT/'activation_shift_maps.png',dpi=160,facecolor='white');plt.close(fig)
    # Figure2: same paired differences, observed cell A and its neighbor S.
    fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    colors={'P':'#111111','O2':'#0072b2','O3':'#d55e00','OR':'#009e73'}
    maxy=0
    for row,site in enumerate(('A','S')):
        for col,observed in enumerate(('A','S')):
            ax=axes[row,col]
            for family in families:
                for sign in (1,-1):
                    name=f'{site}_{family}_{"plus" if sign>0 else "minus"}'
                    values=sorted([v for v in logits if v['condition']==name and v['observed_cell']==observed and int(v['time'])<=8],key=lambda v:int(v['time']))
                    yy=np.array([float(v['delta_logit_mean']) for v in values]);maxy=max(maxy,float(abs(yy).max()))
                    ax.plot([int(v['time']) for v in values],yy,'-' if sign>0 else '--',color=colors[family],label=f'{family}{"+" if sign>0 else "−"}')
            ax.axhline(0,color='gray',lw=.5);ax.axvline(1,color='#999999',lw=.7,ls=':');ax.set(title=f'Impulsort {site} · beobachtet {observed}',xlabel='t (bei1: nach Impuls)',ylabel='ΔLogit zur gepaarten Kontrolle',xticks=range(9));ax.grid(alpha=.15)
    for ax in axes.flat:ax.set_ylim(-maxy*1.1,maxy*1.1)
    axes[0,0].legend(fontsize=8,ncol=4,loc='lower left')
    fig.suptitle('Frühe Logitantwort · Mittel über alle24 Organismen · volle Linien +, gestrichelt −\nA ist erste F-Zelle; S ist ihr direkter Nachbar darunter. Originalwerte/SD stehen in TSV.',fontsize=12)
    fig.savefig(ROOT/'early_logit_responses.png',dpi=160,facecolor='white');plt.close(fig)
    # Figure3: exact initial locality vs later hidden spread, all conditions.
    fig,axes=plt.subplots(4,4,figsize=(13,10),constrained_layout=True)
    times=plan['hidden_times'];shells=('0','1','2','3','4+')
    max_rms=max(float(v['rms_delta_h_mean']) for v in hidden if int(v['branch'])>=2)
    upper=float(np.ceil(np.log10(max_rms)));lower=-8.
    for row,(site,sign) in enumerate(facets):
        for col,family in enumerate(families):
            name=f'{site}_{family}_{"plus" if sign>0 else "minus"}'
            values=np.array([[float(hiddenlookup[(name,t,s)]['rms_delta_h_mean']) for t in times] for s in shells])
            logs=np.ma.array(np.log10(np.maximum(values,1e-8)),mask=values==0)
            ax=axes[row,col];im=ax.imshow(logs,cmap='viridis',vmin=lower,vmax=upper,aspect='auto')
            ax.set_xticks(range(7));ax.set_xticklabels(times,fontsize=7);ax.set_yticks(range(5));ax.set_yticklabels(shells,fontsize=8);ax.set_title(name,fontsize=9)
            if row==3:ax.set_xlabel('t')
            if col==0:ax.set_ylabel('Torus-L1-Schale')
    fig.colorbar(im,ax=axes,shrink=.65,label='log10 des mittleren RMS(||Δh||₂); exakt0 weiß, Werte<1e−8 gesättigt')
    fig.suptitle('Verdeckte h-Antwort · 24 gepaarte Organismen pro Bedingung\nGleiche Skala für beide Orte/Vorzeichen/Richtungen; kein neuer PCA-Fit',fontsize=12)
    fig.savefig(ROOT/'hidden_shell_responses.png',dpi=160,facecolor='white');plt.close(fig)
    write('figure_metadata.json',dict(activation_mean_symmetric_limit=vmax,hidden_log10_limits=[lower,upper],logit_symmetric_limit=maxy*1.1,
        all_24_organisms=True,signs_separate=True,missing_not_imputed=True))
    def stats_text(name,key):
        v=summary[name];return f"{v[key+'_mean']:.3f} ± {v[key+'_sd']:.3f}"
    c0=[v for v in effects if v['condition']=='control']
    allmissing=sum(int(v['missing_branch']) for v in effects)
    max_hidden48=max(float(v['rms_delta_h_max']) for v in hidden if v['time']=='48')
    # Deliberately report ordinary paired changes, not pooled independent pseudo-n.
    lines=['# Task26: Kausale Sensitivität gegenüber readoutneutralen h-Impulsen','',
        '**Ja: Readoutneutrale Eingriffe verändern spätere Schwärzungszeiten.** Bei O2 an A=(0,+1) verändert sowohl + als auch − in24/24 Organismen mindestens eine F-Zelle ihre first_on-Zeit, obwohl die vollständige Binärmaske bei t=1 unverändert bleibt. O3 und die zufällige Orthogonalkontrolle wirken schwächer bzw. anders, sind aber ebenfalls nicht wirkungslos. **Alle 432 Zweige bilden bei t=48 weiterhin exakt das F.** Verändertes Timing ist hier kein zerstörter Endzustand. Verdeckte h-Unterschiede bleiben zum Teil bestehen, selbst wenn das Binärbild identisch ist.','',
        '## 1. Vorab definierte Dosis, Basis und Kontrollen','',
        f"ε={plan['epsilon']:.9f}, ein Viertel des Medians1,498616501 der48 normalen Task25-Zustandsänderungen an A/S. Derselbe Betrag für alle Richtungen/Orte/Vorzeichen, keine Dosiswahl anhand der neuen Daten. O2/O3 sind **projizierte und renormierte** PC2/PC3, nicht originale PCA-Achsen. OR: einmalige unspezifische Orthogonalkontrolle aus festem Seed260026. Checkpoint und Task25-Basis unverändert und perSHA/w/b/Orthonormalität/Rekonstruktion geprüft.",'',
        table(['Kontrolle','Befund'],[
            ['SHAM gegen Kontrolle','vollständige h-/Logittrajektorie bei allen24 Starts bitgleich'],
            ['O2/O3/OR sofort bei1',f"max |ΔLogit|={sim['max_orthogonal_immediate_logit_abs']:.3g}<1e−5; gesamte Binärmaske unverändert"],
            ['P sofort bei1',f"erwartet ±ε||w||; maximale absolute Abweichung {sim['max_P_immediate_error_abs']:.3g}"],
            ['Gleiche Impulsnorm',f"maximale Abweichung von ε: {sim['max_impulse_norm_error']:.3g}"],
            ['h-Werte nach Impuls',f"Min {sim['post_pulse_site_min']:.3f}, Max {sim['post_pulse_site_max']:.3f}; kein Clipping"],
            ['Theta und NCA-Gewichte','alle Schritte bitgleich eingefroren; Gewichte vor/nachher unverändert']]),'',
        'Die Impulsnorm liegt im Verhältnis zu beobachteten normalen Änderungen, garantiert aber weder kleine lineare Effekte noch typische Zellzustände. h liegt nach dem Impuls zwar innerhalb des Updatebereichs(−4,4), das belegt keine Zugehörigkeit zur natürlichen Zustandsverteilung. P und O sind trotz gleicher Norm nicht hinsichtlich des sofortigen Readouts äquivalent.','',
        '## 2. Sofortwirkung und erster Folgeschritt','',
        table(['Bedingung','ΔLogit bei1 Mittel ± SD','sofortiger Schwellenflip /24','ΔLogit am Ort bei2 Mittel ± SD','A allein erste Zelle /24'],
            [[name,stats_text(name,'immediate_logit_delta'),counts[name]['immediate_flip_organisms'],stats_text(name,'t2_site_logit_delta'),counts[name]['above_unique_first_organisms']] for name in condition_names]),'',
        'A_P+ schaltet A bei t=1 in allen24 Starts direkt schwarz; die frühe first_on-Verschiebung dieser Zelle ist daher ein **Direkt-Readout-Effekt**, keine erst im Folgeschritt erzeugte Dynamik. Alle O-Bedingungen erhalten die t=1-Maske und haben erst danach sichtbare Folgen. A bleibt unter allen Bedingungen in allen24 Starts die einzige erste schwarze Zelle des ganzen Grids. Originale first_on und Kontrollwerte stehen pro Organismus in organism_effects.tsv.','',
        't2_neighbors.tsv enthält den Eingriffsort sowie seine vier tatsächlich direkten Nachbarn mit Original-Logit, gepaartem ΔLogit und16D-||Δh||. Diese Daten sind getrennt von späteren binären Zeitverschiebungen.','',
        '## 3. Spätere Aktivierungszeiten: Ort, Richtung und Vorzeichen','',
        table(['Bedingung','Organismen mit geändertem first_on /24','veränderte Pixel-Organismus-Paare /480','größtes |Δfirst|','mittlere Δfirst über20 Pixel ± SD','geänderte Gesamtbildungszeit /24'],
            [[name,counts[name]['changed_first_organisms'],counts[name]['changed_first_pixel_organism_pairs'],int(summary[name]['max_abs_first_shift_max']),stats_text(name,'mean_first_shift'),counts[name]['first_exact_changed_organisms']] for name in condition_names]),'',
        f"Fehlende Pixelaktivierungen: {allmissing}; es wurde kein fehlender Zeitpunkt auf48 gesetzt. Mittel/SD beziehen sich jeweils auf24 gepaarte Organismuswerte; die480 Zellpaare sind eine explizite Anzahl, keine480 unabhängigen Replikate. + und − bleiben getrennt. Das Mitteln signed Δfirst über20 Pixel kann gegenläufige lokale Verschiebungen verdecken; die Karten und activation_shifts.tsv lösen dies räumlich auf.",'',
        'O2 an A wirkt am stärksten auf das Timing. O2+ verändert97/480 Pixel-Organismus-Paare; O2−70/480. Am Seed verändern O2+ bzw.−31/480 bzw.29/480 Paare in19/24 bzw.20/24 Organismen. O3 und OR zeigen kleinere, richtungs-/vorzeichenabhängige Effekte. Weil auch OR wirkt, ist Sensitivität nicht exklusiv auf die gewählten PCA-basierten Richtungen beschränkt. Eine einzelne zufällige OR liefert aber keine Verteilung beliebiger Orthogonalrichtungen.','',
        '### Große einzelne Zellverzögerungen sind nicht gleich große Verzögerungen des ganzen F','',
        'Die einzigen |Δfirst|>1 liegen bei A_O2+ an der oberen Balkenzelle(u=−1,v=+4). Alle tatsächlichen Zeiten sind hier aufgeführt; stable ist nur eine ergänzende Kontextprüfung bis48:','',
        table(['Organismus','first Kontrolle→Eingriff','Δfirst','stable bis48 Kontrolle→Eingriff'],[[v['organism'],f"{v['first_control']}→{v['first_intervention']}",v['delta_first'],f"{v['stable_control_to48']}→{v['stable_intervention_to48']}"] for v in context]),'',
        'In sieben Starts beträgt die Verzögerung10–11 Schritte, in zwei weiteren2 Schritte. Diese Zelle kann auch nach ihrer ersten Aktivierung nochmals weiß werden; Kontextwerte verhindern die Gleichsetzung erster und dauerhaft positiver Schwärzung. Die vollständige F-Bildung ändert sich insgesamt nur um höchstens einen Schritt. Andere Zielpixel und die Beseitigung falscher Hintergrundpixel bestimmen den Gesamtzeitpunkt mit.','',
        '## 4. Sichtbare Zwischenänderungen und endgültiges F','',
        table(['Bedingung','späterer Pixelunterschied /24','Max. gleichzeitig andere Pixel','integrierte Pixelabweichung Mittel ± SD','exakt bei48 /24','transiente Hintergrundzellen Mittel ± SD'],
            [[name,counts[name]['later_pixel_difference_organisms'],int(summary[name]['max_pixel_difference_max']),stats_text(name,'integrated_pixel_difference'),counts[name]['exact48_organisms'],stats_text(name,'transient_background_count')] for name in condition_names]),'',
        'Die integrierte Zahl ist die Summe von Pixelabweichungen über49 diskrete Samples0…48; sie enthält bei P gegebenenfalls den sofortigen Unterschied bei1. Separate Werte nur für2…48 stehen in organism_effects.tsv. Es gibt bei48 in keinem der18 Zweige einen binären Unterschied zur Kontrolle. Dies zeigt Robustheit des beobachteten Endreadouts gegen diese Dosis, keine langfristige Stabilität nach48. Unverändert exaktes F bedeutet weder gleiche Bildungszeiten noch gleiche versteckte Zustände.','',
        f"Die unbeeinflussten24 Kontrollen bilden ihr erstes exaktes F zwischen {min(int(v['first_exact']) for v in c0)} und {max(int(v['first_exact']) for v in c0)} (Median {np.median([int(v['first_exact']) for v in c0]):g}). Direkte Änderungen der Gesamtbildungszeit sind pro Organismus und als Mittel/Median/SD in den Tabellen gespeichert. Hintergrundereignisse beziehen sich ausschließlich auf556 Nichtzielzellen, nicht auf gewünschte Zielaktivierung.",'',
        '## 5. Verdeckte Dynamik und räumliche Ausbreitung','',
        'Die frühesten Δh-Antworten respektieren den lokalen Vier-Nachbar-Kegel: nach1→2 keine Abweichung außerhalb Torus-L1-Distanz1, bei3 außerhalb2 und bei5 außerhalb4. Später verteilen sich Unterschiede weit über die erste Nachbarschaft. Bei48 sind im Mittel pro Bedingung etwa550 von551 Zellen der äußeren Sammelschale4+ numerisch verschieden; Nichtnull allein ist wegen Gleitkommarundung jedoch keine funktionelle oder große Wirkung. Die RMS-Amplituden quantifizieren die Größe separat.','',
        table(['Bedingung','vollständig gleiche Binärtrajektorie, aber Δh≠0 /24','RMS Schale0 bei48 Mittel ± SD','RMS Schale4+ bei48 Mittel ± SD'],
            [[name,counts[name]['hidden_only_organisms'],f"{float(hiddenlookup[(name,48,'0')]['rms_delta_h_mean']):.5f} ± {float(hiddenlookup[(name,48,'0')]['rms_delta_h_sd']):.5f}",f"{float(hiddenlookup[(name,48,'4+')]['rms_delta_h_mean']):.5f} ± {float(hiddenlookup[(name,48,'4+')]['rms_delta_h_sd']):.5f}"] for name in condition_names]),'',
        f"Die größte einzelne Organismus-Schalen-RMS bei48 beträgt {max_hidden48:.3f}; die größte mittlere Schalenantwort bei48 liegt für A_O2+ in Schale2 bei etwa0,404. Das sind verbleibende versteckte Zustandsunterschiede am Beobachtungsende, trotz exaktem identischem Binär-F. Beispielhaft haben11/24 A_O3+-Paare über die gesamten49 Readout-Masken keinen einzigen Pixelunterschied, aber nichtidentische h-Zustände. Es werden keine Aussagen über asymptotische Konvergenz, Erholung nach48 oder ein Positionsfeld abgeleitet.",'',
        'hidden_response.tsv enthält für jede Bedingung/Organismus/Zeit/Schale RMS(||Δh||₂), maximale Norm und Nichtnull-Zellzahl; Zellnenner1/4/8/12/551. Die Heatmaps zeigen den Mittelwert der24 organismenweisen RMS-Werte, dann log10 zur Darstellung, keine als unabhängig gepoolten Zellen. Exakte Null ist weiß; Werte unter1e−8 sind nur farblich gesättigt, keine Effektschwelle in den Zählungen.','',
        '## Kausale Aussage und Grenzen','',
        'Die gepaarten Klone unterscheiden sich nur durch einen einmaligen lokalen h-Impuls; SHAM bleibt bitgleich. Damit zeigt ein späterer Effekt einer sofort readoutneutralen O-Richtung **kausale Sensitivität der weiteren NCA-Dynamik gegenüber genau diesem Impuls**. Die momentane lineare Readout-Projektion ist keine vollständige Beschreibung des dynamischen Zustands. O2/O3 sind projizierte Richtungen, keine unveränderten natürlichen PCs. Ihre Wirkung beweist weder eine natürliche kausale Eigenmode, noch Notwendigkeit dieser Richtung, noch eine interne Positionskarte.','',
        'P ist eine direkte Readoutkontrolle und deshalb bei gleicher h-Norm asymmetrisch zu O. Größere/kleinere Wirkung verschiedener Familien lässt sich nicht als isolierte Bedeutung eines ursprünglichen PCs deuten. Nur ein Zeitpunkt, zwei Orte, eine Dosis, eine zufällige OR, eine Pose und ein Checkpoint; keine Signifikanztests, Dosis-/Richtungsoptimierung, σ10-/J-Kontrolle, Probes oder zusätzlichen PCA-Fits. Alle24 Starts gehen in die Grafiken ein, kein Best-Case-Fall ausgewählt.','',
        f"Budget: genau24 neue gemeinsame Präfixe bis1, daraus24×18=432 kurze Zweige bis48, physische GPU1, {sim['elapsed_seconds']:.3f}s einschließlich Rohdatensicherung. Vorab festgelegte Seeds261000…261023, ε und Bedingungen unverändert. Alle ursprünglichen Checkpoint-/Basisdateien bleiben unverändert. Rohdaten enthalten sämtliche49 Readouts, Kontroll-h, tatsächliche Pulse und sieben vollständige Δh-Snapshots, sodass alle berichteten Endpunkte ohne erneuten NCA-Rollout geprüft werden können.",'',
        '![Gepaarte Aktivierungsverschiebungen](activation_shift_maps.png)','',
        '![Frühe Logitantworten](early_logit_responses.png)','',
        '![Verdeckte räumliche Antworten](hidden_shell_responses.png)','',
        '**Task26 vollständig abgeschlossen. Keine adaptive Erweiterung oder automatische Folgeaufgabe.**','']
    import re
    text=re.sub(r'\b(alle|aller|allen|über|von|bei|bis|auf|aus|mit|nach|vor|den|die|der|des|dem|etwa|rund|nur|zwischen|Genau|genau|je|und|keine|Keine|im|zum|unter|um|in)(?=\d)',r'\1 ','\n'.join(lines))
    (ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
    print('Three descriptive figures and paired German report written, no simulation.')

if __name__=='__main__':main()
