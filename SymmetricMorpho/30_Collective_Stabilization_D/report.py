# -*- coding: utf-8 -*-
"""German report generated only from the completed stored-data analysis."""
import csv
import json
import numpy as np
from prepare import ROOT,CHECKPOINT,RAW

def read_json(name):
  return json.loads((ROOT/name).read_text(encoding='utf-8'))

def main():
  p=read_json('plan.json');s=read_json('summary.json');a=read_json('audit.json');v=read_json('verification.json');run=read_json('run.json')
  m=np.load(ROOT/'metrics.npz');R=m['R'];success=m['strong_sync'];ratios=m['paired_log_ratios'];conds=p['conditions'][1:]
  geometric=10**ratios.mean(1)
  text=f'''# Task30 — Kollektive Stabilisierung der Kreuzungszelle D

**Die Reaktion des umgebenden Gewebes reduziert die verbliebenen 16D-Unterschiede an D deutlich, führt im festgelegten Fenster aber nicht zur starken Synchronisation.** Bei τ=64 ist FULL in allen **96/96 gepaarten Pulstests kleiner als REPLAY**, und in **95/96 kleiner als FROZEN**. Über die zwölf Bedingungen pro Organismus liegt das geometrische Endwertverhältnis FULL/REPLAY bei {geometric[:,1].min():.3f}…{geometric[:,1].max():.3f}, FULL/FROZEN bei {geometric[:,0].min():.3f}…{geometric[:,0].max():.3f}. Die verbleibenden Abstände betragen somit bei diesem organismusweisen Maß etwa 43–45 % des Replay-Werts und 39–51 % des Frozen-Werts.

**Keiner der drei Modi erfüllt bei irgendeinem Puls das strenge Task29-Kriterium** R(τ)<0,01 für jeden Zeitpunkt τ=49…64. Jede einzelne der 36 Modus×Bedingung-Gruppen hat **0/8 Erfolge**. Die Aussage betrifft acht unabhängige Ausgangsorganismen mit zwölf gepaarten Bedingungen; 96 Pulstests sind keine unabhängige Stichprobe von 96 Organismen.

Das sichtbare vollständige F bleibt im FULL-Modus in allen acht Kontrollen und allen 96 Pulsläufen **an allen 65 Zeitpunkten exakt richtig: kein einziger fehlerhafter Pixel**. Gleichzeitig verbleiben verborgene 16D-Unterschiede. Alle schwarzen und weißen Zielpixel gehören zu diesem vollständigen F-Muster.

## Design und Quellen

Nur originales Task20-F-R1, `SteerableNCA('B')`, Update 2500; keine Änderung an Gewichten, Architektur, Update-Regel oder Orientierungen. Acht Task25-Organismen IDs 24…31, Start jeweils beim fertigen globalen t=48-Gitter, danach lokale Zeit τ=0…64, also global t=48…112. Die vollen 576-Pixel-Masken aller acht Starts sind exakt die Originalzielmaske. Die Gitter sind bereits seedrelativ; keine erneute Verschiebung/Rotation. Untersucht wird ausschließlich D=(-4,+1), row=23, col=20. Die optionale A-Kontrolle wurde vorab ausgelassen.

| Quelle | SHA-256 |
|---|---|
| Task20 `runs/R1/best.pt` | `{CHECKPOINT}` |
| Task25 `raw_full.npz` | `{RAW}` |
| Task29 `local_trajectories.npz` | `{p['task29_hashes']['local_trajectories.npz']}` |
| Task29 `metrics.npz` | `{p['task29_hashes']['metrics.npz']}` |
| Task29 `directions.npz` | `{p['task29_hashes']['directions.npz']}` |

Die drei Störrichtungen P, O2 und OR wurden direkt aus Task29 übernommen; es gibt keine Neugenerierung oder Neunormierung. Dosen 0,10 und 0,40, jeweils ±, alle zwölf Bedingungen unverändert. Die tatsächlichen initialen Zustände und Pulsdifferenzen sind **byteidentisch** zu Task29. Die maximale Abweichung der tatsächlichen Pulsnorm von der nominalen Dosis beträgt {np.max(abs(m['d0']-np.array([.1]*6+[.4]*6))):.3g}. Größtes sofortiges |ΔLogit| für O2/OR: {a['immediate_O_abs_max']:.3g}; größter Fehler gegenüber ±ε||w|| bei P: {a['immediate_P_expected_error_max']:.3g}. Vorab bestimmte Toleranz jeweils 10⁻⁵. Es gibt genau einen Puls bei τ=0, danach keinen Reset, Clamp oder erneuten Eingriff in D.

### Drei unterschiedliche Randbedingungen

- **FROZEN:** Die bereits berechneten Task29-D-Zeitreihen und R-Werte werden unverändert übernommen; keine neue Frozen-Simulation. Die acht ursprünglichen Nachbarzustände bleiben statisch.
- **REPLAY:** Nur D entwickelt sich frei. Seine vier kardinalen Nachbarn werden bei jedem Eingangsschritt τ→τ+1 aus der ungestörten Full-Kontrolle zur Zeit τ vorgegeben. Sie reagieren nicht auf den Puls. Die primäre Kontrolle ist Full-Kontroll-D. Zusätzlich wurden acht redundante lokale Kontrollen frei fortgeschrieben, um die Gleichheit unabhängig über alle Zeitpunkte zu prüfen.
- **FULL:** Acht vollständige ungestörte Kontrollen und 96 vollständige Pulsläufe. Nur D unterscheidet sich beim Start; danach aktualisiert das unveränderte deterministische `model.step` alle 576 Zellen. Keine stochastischen Masken. Winkel bleiben in Variante B bitweise Null.

![Drei Kopplungsmodi](01_coupling_modes.png)

Alle Vergleiche verwenden **die zeitgleiche Kontrolle desselben Modus**. FROZEN-Kontrolle und FULL-Puls werden niemals als Erholungsmaß gegeneinander gesetzt. d_M(τ)=||h_M,pulse,D(τ)−h_M,control,D(τ)||₂, R_M=d_M/||actual_impulse||₂. Für FROZEN ist der gespeicherte Task29-R-Wert die verbindliche Referenz. Normen werden in float64 ausgewertet; die Dynamik selbst läuft wie im Original in float32.

Vor Ergebnissichtung festgelegt: mittleres R im Fenster 49…64 als sekundäres Flächenmaß; gepaarte log₁₀-Quotienten mit δ=10⁻⁸; Mittel dieser Logquotienten über zwölf Bedingungen je Organismus. Rohendwerte und untransformierte Differenzen bleiben in `paired_results.tsv` erhalten. Keine p-Werte, keine Signifikanztests, keine nachträgliche Auswahl von Bedingungen oder Zeitfenstern.

## Endwerte und vollständiges Zeitfenster

Jede Tabellenzelle zeigt **Mittel R(64) [Minimum…Maximum] über acht Organismen**. Für jede Zelle gilt separat 0/8 starke Synchronisation. Mediane, Stichproben-SD und das späte Flächenmaß stehen zusätzlich vollständig in `aggregate_results.tsv`; sämtliche 288 Einzelwerte in `individual_results.tsv`.

| Bedingung | FROZEN | REPLAY | FULL |
|---|---:|---:|---:|
'''
  for k,c in enumerate(conds):
    text+='| '+c['name'].replace('_',' ')+' | '+' | '.join(f'{R[j,:,k,-1].mean():.4f} [{R[j,:,k,-1].min():.4f}…{R[j,:,k,-1].max():.4f}]' for j in range(3))+' |\n'
  text+='''
![Verläufe für festgelegte Bedingungen](02_D_curves.png)

Die Kurvenauswahl stand vor dem Versuch fest: alle sechs vorzeichengetrennten Bedingungen mit ε=0,40 und P+ mit ε=0,10. Dünne Linien zeigen die acht Organismen, dicke Linien den Mittelwert. Die logarithmische Darstellung hat einen expliziten grafischen Boden von 10⁻⁸; keine Rohwerte werden abgeschnitten. Alle zwölf Bedingungen sind in den Tabellen und der folgenden Vergleichsabbildung enthalten.

![Gepaarter Vergleich aller Bedingungen](03_condition_comparison.png)

Die einzige Ausnahme von einem kleineren FULL-Endwert gegenüber FROZEN ist Organismus **29**, O2+ bei ε=0,40: R_FROZEN=0,091879, R_REPLAY=0,331821, R_FULL=0,097306, untransformierte Differenz FULL−FROZEN=+0,005428. Der Fall wird vollständig mitberichtet; auch hier ist FULL deutlich kleiner als REPLAY. Alle zwölf Mittelwerte über acht Organismen sind für FULL kleiner als für FROZEN und REPLAY. Das erlaubt keine Aussage, FULL sei für jede Bedingung zu jedem Zeitpunkt strikt besser.

### Acht gepaarte Organismuszusammenfassungen

Vorab festgelegtes Maß: erst je Organismus Mittel über zwölf log₁₀((R_Zähler(64)+δ)/(R_Nenner(64)+δ)), anschließend hier als 10 hoch diesem Mittel dargestellt. Werte <1 bedeuten kleineren Zähler-Endabstand. Das ist ein deskriptives geometrisches Verhältnis über Bedingungen, kein Anteil erfolgreicher Zellen.

| Organismus | FULL/FROZEN | FULL/REPLAY | REPLAY/FROZEN |
|---|---:|---:|---:|
'''
  for i in range(8):
    text+=f'| {24+i} | '+' | '.join(f'{x:.4f}' for x in geometric[i])+' |\n'
  text+=f'''
**Zeitabhängige Nachbarn allein haben keine einheitliche Wirkung.** REPLAY ist bei τ=64 in 64/96 Paaren kleiner als FROZEN: P und OR werden begünstigt, O2 wird bei allen 32 O2-Paaren verschlechtert. Die organismusweise Aggregation REPLAY/FROZEN liegt entsprechend beidseits von 1 ({geometric[:,2].min():.3f}…{geometric[:,2].max():.3f}). Die zusätzliche Gewebereaktion im FULL-Modus verringert dagegen in allen 96 Paaren den Replay-Endabstand. Sie ist somit nicht durch die bloße Verwendung einer zeitabhängigen ungestörten Nachbarzeitreihe ersetzbar.

Das über alle festgelegten Bedingungen beschreibend gemittelte späte R(49…64) beträgt FROZEN={m['late_mean_R'][0].mean():.6f}, REPLAY={m['late_mean_R'][1].mean():.6f}, FULL={m['late_mean_R'][2].mean():.6f}. Dies ist eine Protokollzusammenfassung, keine zusätzliche unabhängige Stichprobe. Nichtmonotone Verläufe (mindestens ein R-Anstieg >10⁻⁵) treten in FROZEN/REPLAY/FULL bei {int(m['nonmonotone'][0].sum())}/{int(m['nonmonotone'][1].sum())}/{int(m['nonmonotone'][2].sum())} von jeweils 96 Pulstests auf; schwächere Endabstände implizieren keine monotone Erholung.

## Kontrolldrift und sichtbare Robustheit

| Kontrolle | mittlerer Abstand zu ursprünglichem h*(48)_D bei τ=64 | mittlere Schrittnorm τ=48…63 |
|---|---:|---:|
'''
  for j,name in enumerate(p['modes']):
    text+=f"| {name} | {s['control_drift64_mean'][j]:.6f} | {s['control_late_step_mean'][j]:.6f} |\n"
  text+=f'''
REPLAY- und FULL-Kontrolle stimmen bei D an **allen 65 Zeitpunkten bitgenau überein** (maximale Abweichung {a['replay_control_all65_max_abs']}). Auch die ersten Updates aller 13 Zweige je Organismus stimmen für REPLAY, FULL und Task29-FROZEN exakt überein. Erst danach ändern zeitabhängige Randbedingungen und störungsabhängige Rückkopplung die Verläufe. Die Kontrolle läuft im Full-Modus intern weiter: die späte Schrittnorm pro Organismus liegt bei {m['control_step'][2,:,48:].mean(-1).min():.6f}…{m['control_step'][2,:,48:].mean(-1).max():.6f}. Der ursprüngliche h*(48)-Zustand ist damit kein bereits erreichter stationärer Zustand der vollständigen Dynamik. R<0,01 wäre außerdem selbst im Erfolgsfall nur eine Annäherung an die zeitgleiche bewegte Kontrolle, kein Fixpunktbeweis.

Bei D bleiben sämtliche Kontroll- und Pulsreadouts aller drei Modi an allen Zeitpunkten schwarz. Bei τ=64 haben **96/96 Paare pro Modus** denselben binären Readout, obwohl jedes Paar noch R(64)≥0,01 aufweist. Im Full-Modus liegen die individuellen R(64)-Werte bei {R[2,...,-1].min():.6f}…{R[2,...,-1].max():.6f}. Das ist phänotypische Robustheit bei weiterhin verschiedenen internen Trajektorien.

Die Prüfung des vollständigen 24×24-Gitters ergibt mehr als nur „D bleibt schwarz“: **sämtliche 104 Full-Läufe haben bei allen 65 gespeicherten Zeiten exakt die Originalzielmaske** und damit auch genau die Maske ihrer ungestörten Kontrolle. Maximale Fehlerpixelzahl=0, Fehlerdauer=0 gespeicherte Zeitpunkte, erster/letzter Fehlerzeitpunkt in der TSV mit −1 kodiert. Fehlerdauer bezeichnet eine diskrete Anzahl gespeicherter Zeiten, keine interpolierte kontinuierliche Dauer. Es werden keine sichtbaren Schäden ausgeblendet.

## Ausbreitung der verborgenen Störung

Das Full-Gewebe reagiert intern auf den einmaligen zentralen Puls, obwohl die Maske unverändert bleibt. Die vier direkten Nachbarn starten byteidentisch zur Kontrolle und entwickeln danach Unterschiede; der größte einzelne Nachbarabstand beträgt {s['direct_neighbor_L2_max']:.6f}. Die Abbildung zeigt für alle zwölf Bedingungen D und N/S/E/W gegen ihre jeweils ungestörte Full-Kontrolle. Die gemessene Kausalwirkung der Kopplung folgt aus dem experimentellen FULL/REPLAY-Vergleich; aus der Ähnlichkeit einzelner Kurven wird keine zusätzliche unbekannte Kausalrichtung abgeleitet.

![Nachbarreaktion und sichtbare Fehler](04_neighbors_and_visible_errors.png)

Ganzgitter-L2 ist die euklidische Norm über alle 576×16 Komponenten und ergänzt die reine D-Distanz, weil eine kleinere D-Differenz auch mit Ausbreitung ins Gewebe einhergehen kann. RMS pro Komponente = L2/√(576×16)=L2/96 macht unterschiedlich große Regionen vergleichbar. Der Ganzgitterabstand bei τ=64 beträgt {s['whole_L2_64_range'][0]:.6g}…{s['whole_L2_64_range'][1]:.6g}; RMS={m['whole_grid_RMS'][...,-1].min():.6g}…{m['whole_grid_RMS'][...,-1].max():.6g}. Relativ zur ursprünglichen tatsächlichen Pulsnorm liegt der Ganzgitter-L2-Endwert bei {m['whole_grid_normalized_L2'][...,-1].min():.6f}…{m['whole_grid_normalized_L2'][...,-1].max():.6f}; das ist ein anderes Maß als der zentrale R-Wert.

Distanzschalen verwenden den kürzesten **toroidalen Chebyshev-Abstand** zu D; die Ring-1-Schale enthält alle acht Nachbarn ohne D. Die Schalen partitionieren das gesamte Gitter. Folgende deskriptive Übersicht mittelt den RMS-Endwert über alle festgelegten Organismen und Bedingungen; alle individuellen Zeitreihen sind in `full_spatial_time.tsv` gespeichert.

| Schale | Zellen | mittleres Komponenten-RMS bei 64 | größtes Komponenten-RMS über alle Fälle und Zeiten |
|---|---:|---:|---:|
'''
  for j,label in enumerate(['D (Radius 0)','3×3-Ring (Radius 1)','Radius 2…3','Radius 4…6','Radius 7…12']):
    text+=f"| {label} | {s['shell_cell_counts'][j]} | {m['shell_RMS'][:,:,-1,j].mean():.6g} | {m['shell_RMS'][...,j].max():.6g} |\n"
  text+=f'''
Die Unterschiede sind im Mittel räumlich konzentriert, reichen aber auch über den unmittelbaren Ring hinaus. Sehr kleine ferne Unterschiede im Bereich der float32-Auflösung werden nicht als eigenständiger biologischer Effekt interpretiert. Die erhaltene sichtbare Maske beweist weder identische verborgene Zustände noch eine vollständige interne Regeneration.

## Einordnung der geforderten Möglichkeiten A–E

**A — Stabilisierender Rückkopplungsbeitrag:** Für den endlichen Endpunktvergleich gestützt: FULL ist in allen 96 Paaren kleiner als REPLAY und bis auf eine offengelegte Ausnahme kleiner als FROZEN; alle acht organismusweisen Mittel der Logverhältnisse sind für beide Vergleiche negativ. Das ist Evidenz für einen operational definierten stabilisierenden Beitrag der störungsabhängigen Gewebereaktion. Es ist kein Nachweis eines asymptotischen kollektiven Attraktors und keine vollständige Rückkehr nach dem primären Kriterium.

**B — Bewegte Nachbarn genügen ohne deutlichen zusätzlichen Feedbackeffekt:** Die bloße zeitabhängige Umgebung reicht hier als Erklärung nicht. Der zusätzliche Unterschied FULL/REPLAY ist konsistent und richtungsübergreifend; REPLAY selbst begünstigt P/OR, verschlechtert aber O2 gegenüber FROZEN.

**C — Feedback hemmt gegenüber Replay:** Für R(64) in diesem Design nicht beobachtet: kein Paar hat einen kleineren Replay- als Full-Endabstand. Daraus folgt keine universelle Ordnung aller Zwischenzeitpunkte oder anderer Interventionen.

**D — Keine Unterstützung / stärkere Frozen-Erholung:** Als allgemeines Ergebnis nicht zutreffend, als individueller Gegenfall bei Organismus29/O2+/0,40 vorhanden. Ebenso wichtig: Das primäre strenge Erfolgskriterium unterscheidet die Modi überhaupt nicht, weil alle bei 0/8 pro Bedingung bleiben. Die Unterstützung für H1 betrifft deshalb die Stärke verbleibender Unterschiede und das vorab festgelegte späte Flächenmaß, nicht eine neu erreichte starke Synchronisation.

**E — Gleiche Ausgabe bei unterschiedlichem Innenzustand:** Durchgehend beobachtet. Das gesamte Full-F bleibt sichtbar exakt, D und Gewebe unterscheiden sich intern weiter von ihrer ungestörten Trajektorie. Weiße und schwarze Zielzellen werden bei der Maskenprüfung gleichermaßen als Bestandteil der vollständigen Figur behandelt.

**Antwort auf die Kernfrage:** Das Einfrieren überschätzt die verbleibende D-Differenz überwiegend, erklärt aber nicht allein das Ausbleiben starker Synchronisation: Auch bei voller Kopplung erreicht kein Test das 1%-Kriterium. Zeitabhängigkeit der ungestörten Nachbarn hat richtungsabhängige Effekte. Die darüber hinausgehende Reaktion des gestörten Gewebes verringert den Endabstand konsistent. Behauptungen über vollständige 16D-Regeneration, Fixpunkte, „Reparaturabsicht“ oder beliebig lange Stabilität werden dadurch nicht begründet.

## Audit, Abbruch und ausdrücklich freigegebener Neustart

`plan.json` wurde vor dem ersten Versuch geschrieben und blieb unverändert. Der erste Versuch berechnete die 8 Full-Kontrollen und 96 Full-Pulse bis64, brach anschließend jedoch vor dem ersten Replay-Update ab: Im lokalen `torch.cat` hatten die Nachbargradienten eine Bedingungsachse der Länge1 statt13. Die Full-Arrays waren zu diesem Zeitpunkt noch nicht gespeichert und gingen beim Prozessende verloren. Es lagen keine wissenschaftlichen Ergebniszusammenfassungen vor. Dieser vermeidbare Implementierungsfehler und der ursprüngliche Code, Plan, Startmarker und Traceback sind vollständig unter `attempt1/` erhalten.

Gemäß Wiederholungsverbot wurde zunächst gestoppt. Claus gab im Chat explizit **„Einmaligen Neustart freigeben“** frei; `restart_authorization.json` dokumentiert diese Ausnahme. Die Korrektur erweitert ausschließlich die konstanten Gradienten auf die zentrale Batchform; Regel, Dosen, Richtungen, Kohorte und Zeitfenster bleiben unverändert. Ein synthetischer Tensorformcheck ohne trainierte Zustände wurde vor dem Neustart durchgeführt. Full-Arrays werden nun vor Beginn von Replay gesichert.

Der genau einmal freigegebene Neustart ist der hier analysierte abgeschlossene Versuch. Rechenaufwand transparent: insgesamt wurden wegen des verworfenen ersten Laufs zweimal je8 Full-Kontrollen und96 Full-Pulse berechnet; nur der zweite Satz wurde gespeichert und ausgewertet. Hinzu kommen im abgeschlossenen Lauf96 Replay-Pulse und8 redundante Replay-Kontrollvalidierungen. **Keine neuen Frozen-Rollouts**, keine neuen Orte, kein Training, kein PCA-Fit, keine weitere Wiederholung.

Die vollständigen Zeitreihen wurden auf dem Research-PC mit CPU und zwei PyTorch-Threads berechnet; GPU wurde nicht benutzt. Abgeschlossener Versuch einschließlich Quellenprüfung und Speicherung: {run['elapsed_seconds']:.3f} s. Gewichte und Winkel blieben bitweise unverändert, alle Parametergradienten leer. Originaldateien wurden ausschließlich gelesen; die SHA-Manifeste von Task20,25 und29 sind vollständig geprüft.

Die unabhängige NumPy-Verifikation wertete jeden gespeicherten Eingang separat aus, ohne neue verkettete Rollouts: {v['independently_evaluated_full_cell_transitions']} Full-Zellübergänge, maximaler Fehler {v['full_numpy_transition_max_abs']:.4g}; Replay-Übergänge maximal {v['replay_numpy_transition_max_abs']:.4g}. Readout-Fehler maximal {v['readout_max_abs']:.4g}. Task29-Pulse und Frozen-R-Metriken sind byteidentisch übernommen. Initial nur D verändert, korrekte zeitgleiche Replay-Nachbarn, Vollmasken an jedem Zeitpunkt, Schalenmetriken und Tabellen wurden geprüft. Vier Abbildungen wurden visuell kontrolliert.

Bereitstellung lokal/Dropbox und unter `/home/claus/projects/SymmetricMorpho/30_Collective_Stabilization_D`. Vollständige Paketintegrität über `manifest.sha256`; Quellenprüfung über `source_manifest_audit.json`. Anschließend Stopp ohne automatische Folgeaufgabe.
'''
  (ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
  readme='''# Task30 — Dateien und Reproduktion

Abgeschlossener Drei-Modi-Vergleich ausschließlich an D=(-4,+1), row23,col20. Bericht: [ERGEBNISSE.md](ERGEBNISSE.md). Originalmodell Task20-F-R1, Task25-IDs24…31 bei t48, Beobachtung τ0…64. Vier Figuren, alle zwölf vorzeichengetrennten Bedingungen; keine optionale A-Kontrolle.

## Ablauf und Herkunft

`Task30.txt` ist die unveränderte Aufgabe. `plan.json` wurde vor dem ersten Versuch festgelegt und nicht überschrieben. `attempt1/` bewahrt den ersten fehlerhaften Replay-Code samt Traceback, Startmarker und identischem Plan. Nach dem ausdrücklich vom Nutzer freigegebenen einmaligen Neustart (`restart_authorization.json`) sind die Dateien im Hauptordner die abgeschlossenen Ergebnisse. Nicht erneut simulieren: `experiment.py` besitzt einen Startmarker-Schutz. Die zusätzliche Rechenarbeit des verworfenen ersten Full-Laufs ist im Bericht offengelegt; Frozen wurde nie neu berechnet.

`model.py` ist byteidentisch zum Task20-Original; `directions.npz` und `conditions.tsv` sind direkte Task29-Kopien. Alle Quellhashes stehen im Plan. Task25-Daten sind bereits seedrelativ und enthalten kein eigenes θ-Array: θ=0 folgt aus dem ursprünglichen Variant-B-Audit und dem Nachweis eingefrorener Winkel. Im vorliegenden Full-Lauf wird θ in jedem Schritt bitweise kontrolliert.

## Vollständige Arrays

- `full_trajectories.npz/h`: (8,13,65,24,24,16), Achsen Organismus24…31, Bedingung0…12, τ0…64, Zeile, Spalte, Kanal. Bedingung0 ist jeweils die eine ungestörte Kontrolle; danach P+,P−,O2+,O2−,OR+,OR− bei0,10 und dieselbe Reihenfolge bei0,40. `logits`: (8,13,65,24,24). Zusätzlich Zielmaske, initiale Vollgitter, IDs/Zeiten, tatsächliche initiale Pulse und statisches θ-Endarray (8,13,24,24), dessen Unverändertheit während des Laufs geprüft wurde.
- `replay_trajectories.npz/h`: (8,13,65,16). Die gespeicherte Bedingung0 ist die redundant frei entwickelte Replay-Kontrolle; die primäre Kontrollreferenz steht explizit in `primary_control_h` und `primary_control_logits` und entspricht Full-D. Beide sind an allen Zeiten bitgleich. `control_neighbors`: (8,65,4,16), Reihenfolge N,S,E,W. Eingangsnachbarn beiτ erzeugen den Schritt τ→τ+1. Die Nachbarn werden ausschließlich aus Full-Bedingung0 gelesen, niemals aus einem Pulszweig.
- `frozen_reference.npz`: direkt extrahierte Task29-D-Zustände `h` (8,13,65,16), `logits`, tatsächliche Pulse, bereits berechnetes `R`, `d_pair`, `strong_sync`, Kontrolldrift und Kontrollschritte; keine neue Simulation. Bytegleichheit mit Task29 wird verifiziert.
- `metrics.npz`: Modusachse immer FROZEN,REPLAY,FULL. `central_h`: (3,8,13,65,16); `central_logits`/`binary`: (3,8,13,65). `R`, `d_pair`, `delta_logit`: (3,8,12,65), nur echte Pulse. `d0`: (8,12), tatsächliche Pulsnorm in float64. `drift`: (3,8,13,65), Abstand zum ursprünglichen zentralen h*(48); `control_step`: (3,8,64), Indexτ bezeichnet τ→τ+1. Keine Normierung durch null für die Kontrollen.
- Ebenfalls in `metrics.npz`: `paired_log_ratios` (8,12,3), Reihenfolge FULL/FROZEN, FULL/REPLAY, REPLAY/FROZEN; δ=10⁻⁸. `target_error`: (8,13,65), `pair_error`: (8,12,65), Pixelanzahlen im vollständigen Full-Gitter. `whole_grid_L2`, `whole_grid_RMS`, `whole_grid_normalized_L2`: (8,12,65). `shell_L2`/`shell_RMS`: (8,12,65,5), toroidale Chebyshev-Schalen0,1,2…3,4…6,7…12 mit Zellzahlen1,8,40,120,407. `direct_neighbor_L2`: (8,12,65,4), Reihenfolge N,S,E,W. RMS pro Komponente = L2/√(16×Zellzahl).

## Tabellen und Figuren

- `individual_results.tsv`: alle288 Modus×Organismus×Puls-Zeilen, R64/Min/Max, spätes Mittel, Synchronisation, Nichtmonotonie, Drift, ΔLogits und binärer D-Readout.
- `aggregate_results.tsv`:36 Gruppen mit je n=8, Mittel/Median/SD/Spannweite, späte Fläche, Erfolg und verbliebener 16D-Differenz trotz identischem Readout.
- `time_summary.tsv`:36×65 Zeitpunkte mit Organismusstreuung. Alle individuellen Verläufe bleiben vollständig in NPZ.
- `paired_results.tsv`:96 gepaarte Rohendwerte, untransformierte Differenzen und Logquotienten; `organism_summary.tsv`:8 unabhängige Ausgangsorganismen mit vorab festgelegter Mittelung über zwölf Bedingungen.
- `control_results.tsv`:24 Kontrollen; `full_control_results.tsv`:acht Vollmaskenkontrollen; `full_grid_results.tsv`:96 komplette Fehler-/Distanzzusammenfassungen. Dauer = Anzahl gespeicherter Zeiten mit wenigstens einem Fehler; −1 kennzeichnet fehlenden ersten/letzten Fehlerzeitpunkt.
- `full_spatial_time.tsv`:96×65 individuelle Zeitpunkte mit Ganzgitter-, Schalen-, Nachbar- und Maskenmetriken.
- `summary.json` und `analysis.log`: numerische Kurzfassung. Vier PNG-Hauptabbildungen; loggrafische Böden werden stets ausgewiesen, Rohdaten bleiben unverändert.

## Prüf- und Analyseprogramme

Alle Python-Dateien mit zwei Leerzeichen pro Einrückungsstufe. Originalversuch: Research-PC CPU-only, zwei PyTorch-Threads. Vollständige Simulation wird nicht wiederholt.

1. `prepare.py`: einmalige Planerstellung nach vollständiger Quellenmanifestprüfung, Schutz gegen Überschreiben.
2. `experiment.py`: exakt die geplante Simulation; Schutz durch `RUN_STARTED.json`, bei Fehler `failure.json`, keine automatische Wiederholung. Initialpuls durch byteidentische Übernahme der Task29-Startzustände. Keine stochastischen Masken, kein Clamp.
3. `analysis.py`: nur gespeicherte Daten → TSV/JSON/NPZ und vier Figuren. `report.py`: nur gespeicherte Ergebnisse → dieser Text und ERGEBNISSE.md.
4. `verify.py --read-only`: Quellen-, Impuls-, Metrik- und Vollmaskenprüfungen; unabhängig in NumPy ausgewertete gespeicherte Übergänge statt neuer verketteter Rollouts. Dafür NumPy und PyTorch (Gewichte lesen). Float64-Vergleiche von Metriken plattformübergreifend mit engen atol/rtol von10⁻¹²; gespeicherte Quellen und Pulse per SHA bzw. Bytegleichheit. Übergangsfehlergrenze5×10⁻⁶, Logitfehlergrenze10⁻⁵.
5. `source_audit.py --read-only`: alle ursprünglichen SHA-Manifeste von Task20/25/29 prüfen. Ohne Flag schreiben die beiden Prüfprogramme ihre JSON-Ergebnisse.
6. `python manifest.py --check`: vollständiges Paket prüfen; `manifest.py` ohne Flag schreibt ein neues Manifest und ist nur bei absichtlicher Neupaketierung nötig.

Für Analyse/Verifikation `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2` setzen; für Grafiken außerdem Matplotlib. Ausgelieferte Grafiken wurden auf dem Research-PC erstellt und visuell geprüft. Analyse benötigt keine GPU. CPU-Torch und Matplotlib-Versionen können bei Reproduktion geringfügig andere numerische Rundungen bzw. Grafikdetails erzeugen; maßgeblich sind Originalarrays und SHA-Manifest.

`audit.json` dokumentiert exakte Anfangs-/Replay-Kontrollgleichheit und unveränderte Gewichte/Winkel; `verification.json`/`.log` unabhängige Prüfungen, `source_manifest_audit.json`/`source_audit.log` unveränderte Quellen. `run.json` nennt Laufzeit, Rohdaten- und Programmhashes sowie die Freigabe des zweiten Versuchs. `manifest.sha256` umfasst alle Dateien einschließlich des ersten Abbruchs, außer sich selbst und Python-Caches.

Serverkopie: `/home/claus/projects/SymmetricMorpho/30_Collective_Stabilization_D`. Persistenter Neustart in tmux `collective30_retry`; abgeschlossen, keine laufenden Rechnungen. Keine Änderung an alten Aufgaben. Nach Task30 Stopp.
'''
  (ROOT/'README.md').write_text(readme,encoding='utf-8')

if __name__=='__main__':
  main()
