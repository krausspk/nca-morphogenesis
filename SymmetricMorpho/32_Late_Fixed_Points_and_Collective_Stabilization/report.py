# -*- coding: utf-8 -*-
"""Render final scientific interpretation with explicit epistemic labels."""
import csv
import json
import numpy as np
from prepare import ROOT,EXPECTED

def load(name):
  return json.loads((ROOT/name).read_text(encoding='utf-8'))

def read_table(name):
  with (ROOT/name).open(encoding='utf-8') as f:
    return list(csv.DictReader(f,delimiter='\t'))

def main():
  s=load('summary.json');run=load('run.json');plan=load('plan.json');v=load('verification.json');fixed=read_table('fixed_point_results.tsv')
  aggregates=read_table('aggregate_results.tsv');individual=read_table('individual_results.tsv');reference=read_table('reference_precision.tsv')
  base=np.load(ROOT/'primary_256_metrics.npz');double=np.load(ROOT/'precision64_256_metrics.npz')
  ext=np.load(ROOT/'primary_1024_metrics.npz');de=np.load(ROOT/'precision64_1024_metrics.npz')
  source=load('source_manifest_audit.json');source_count=sum(r['entries'] for r in source['tasks20_through31'])
  def subset(dtype,horizon,mode):
    return [r for r in individual if r['precision']==dtype and int(r['horizon'])==horizon and r['mode']==mode]
  text=f'''# Task32 — Späte lokale Fixpunkte und Gewebekopplung

**epistemic_status: observation**

Im späten F-Zustand bei global **t=10.000** liegen bei der Kreuzungszelle **D in allen acht untersuchten Organismen sämtliche lokalen Jacobian-Eigenwerte innerhalb des Einheitskreises, auch bei eingefrorenen Nachbarn**: maximaler Eigenwertbetrag in float64 **{s['initial_local_rho64_range'][0]:.9f}…{s['initial_local_rho64_range'][1]:.9f}**. Acht nahe lokale Fixpunktnäherungen wurden numerisch gefunden und unabhängig geprüft. Für die sechs vorab ausgewählten Bedingungen mit ε=0,40 kehren bei τ=1.024 **alle48 Pulstests pro Modus** in die festgelegte numerische Nähe der zugehörigen Kontrolle zurück, auch im FROZEN-Modus. Die zusätzliche float64-Auswertung bestätigt die Rückkehr mit deutlich kleineren Restabständen.

**epistemic_status: inference**

Die Ergebnisse stützen **InterpretationA: lokale Stabilität von D ohne erforderliche dynamische Nachbarantwort**. FULL beschleunigt die Erholung deutlich. Eine im späten Zustand ausschließlich kollektiv erzeugte Stabilität einer lokal instabilen Zelle wird dagegen nicht gefunden. Dies ist keine allgemeine Aussage über alle Zellen, andere Zustände oder eine mathematisch bewiesene asymptotische Stabilität des gesamten F-Gewebes.

Die acht unabhängig initialisierten Organismen sind im späten Zustand numerisch bereits sehr ähnlich. Ihre unabhängige Herkunft bedeutet deshalb keine breite Abdeckung verschiedener später Einzugsbereiche oder beliebiger Nachbarumgebungen.

## 1. Unveränderte Referenz und vorab festgelegte Kohorte

**epistemic_status: observation**

Task20-F-R1, `SteerableNCA('B')`, ausgewähltes Update2500, SHA-256:

`{EXPECTED}`

Originalarchitektur, Gewichte und Updategleichungen bleiben unverändert. Gitter24×24 periodisch,16 Kanäle, homogene0°-Orientierung zeitlich konstant, deterministisches `model.step` ohne Update-Masken. D=(-4,+1) entspricht row23,col20. Die acht Organismen wurden **vor Ergebnissichtung als erste acht Task31-IDs0…7** bestimmt, Datenseeds310000…310007. Ihre ursprünglichen Seedpositionen und Anfangshashes sind in `organisms.json` archiviert.

Die vollständigen Zustände wurden ohne Neusimulation aus Task31 `checkpoints/state_0010000.npz` übernommen. Alle576 Zielpixel, einschließlich556 korrekt weißer Zellen, sind an allen acht Starts exakt richtig. Die kleinste korrekte vorzeichenbezogene Logit-Marge beträgt **{s['initial_min_signed_margin']:.8f}**. Keine erneute Verschiebung oder Rotation der bereits kanonischen Daten; keine veränderten Anfangszustände für die Hauptversuche.

P, O2 und OR sowie Dosen0,10/0,40 und beide Vorzeichen sind bytegleich aus den Task30-Definitionsdateien übernommen. P=w/||w||; O2 ist der orthogonalisierte damalige PC2-Anteil; OR ist die damals einmalig erzeugte orthogonale Zufallsrichtung. Es wird keine Richtung neu gezogen, angepasst oder neu normiert. Der einmalige float32-Puls wird aus diesen Definitionen auf den neuen späten Zustand angewandt und seine **tatsächliche Differenz** archiviert. Wegen des anderen Grundzustands kann die float32-Subtraktionsrundung gegenüber den alten Task30-Pulsen minimal abweichen; innerhalb aller drei aktuellen Modi ist jeder angewandte Puls exakt identisch. Die float64-Validierung startet von denselben float32-Zuständen einschließlich Puls, lediglich exakt in64Bit dargestellt.

## 2. Drei passende Kontrollen und prospektive Zeitfenster

**epistemic_status: observation**

- **FROZEN:** Nur D entwickelt sich frei; die ursprünglichen Nachbarwerte bleiben fest. Die unveränderte Regel verwendet N/S/E/W, nicht die Diagonalen. Der übrige sichtbare Zustand bleibt die ursprüngliche späte Referenz.
- **REPLAY:** D läuft frei mit den vier Nachbarwerten der **ungestörten FULL-Kontrolle zur Eingangszeitτ**, ohne Rückwirkung des Pulses. Der übrige sichtbare Zustand folgt der FULL-Kontrolle.
- **FULL:** Alle576 Zellen reagieren auf den einmaligen Puls an D. Die ungestörte Kontrolle läuft separat als einmal berechneter Zweig pro Organismus und wird für die zwölf Vergleiche wiederverwendet.

Kontrollen und Pulse werden nie auf den Startwert zurückgesetzt. Jeder Puls wird nur mit seiner eigenen zeitgleichen Moduskontrolle verglichen. Die REPLAY-Kontrolle stimmt über die gesamten gespeicherten Zeitreihen mit FULL-D überein; auch der erste Schritt stimmt zwischen allen Modi überein. Prüfwerte: `audit.json`.

Alle zwölf Bedingungen liefen zunächst bis **τ=256**. Vorab wurden ausschließlich die sechs ε=0,40-Bedingungen als Kandidaten für eine Verlängerung festgelegt. Auslöser: irgendein Organismus oder Modus überschreitet in den letzten32 Schritten die zentrale Schrittnorm10⁻⁶; FULL zusätzlich Ganzgitter-Schritt-RMS10⁻⁷. Alle sechs Kandidaten lösten aus und wurden zusammen mit ihren Kontrollen und allen acht Organismen **aus dem gespeicherten Zustand bei256 bis1.024 fortgesetzt**. Dieselbe Auswahl gilt für float64. Die sechs ε=0,10-Bedingungen wurden nicht verlängert; auch sie waren bei256 nach dem strengen Ruhe-Kriterium nicht in allen Modi fertig. Ihr späteres Verhalten wird nicht als beobachtet ausgegeben.

R_D(τ)=||h_pulse,D(τ)−h_control,D(τ)||₂ / ||actual_impulse||₂. Absolute Abstände werden gleichberechtigt berichtet. „Starke Synchronisation“ ist ein zusätzlicher prospektiver Deskriptor: R<0,01 an **jedem** der letzten64 Schritte des jeweils berichteten Horizonts. Er ist keine Gleichheit der Zustände.

Numerische Rückkehrnähe: D-Abstand≤10⁻⁵ in sämtlichen letzten32 Schritten. Für das vollständige mikroskopische FULL-Gitter wird zusätzlich gepaartes Komponenten-RMS≤10⁻⁶ verlangt. Diese praktischen Toleranzen sind keine mathematische Fixpunktdefinition. Ganzgitter-L2 umfasst9216 Komponenten, Komponenten-RMS=L2/96.

## 3. Ein-Schritt-Residuen und Präzisionsabhängigkeit

**epistemic_status: observation**

Der unveränderte späte Zustand wirkt in der ursprünglichen GPU-float32-Arithmetik fast stationär. An D ist der erste Kontrollschritt bei allen acht Organismen **bitgleich zum Startzustand**. Eine unabhängige CPU-Auswertung und die float64-Auswertung ergeben jedoch kleine, nicht verschwindende Residuen. Dies ist ein unmittelbares Beispiel dafür, dass float32-Stagnation kein mathematischer Fixpunktbeweis ist.

| ID | D-Residuum GPU32 | D-Residuum CPU32 | D-Residuum CPU64 | maximaler Zell-L2 CPU64 | RMS der Zell-L2 CPU64 |
|---|---:|---:|---:|---:|---:|
'''
  for row in reference:
    text+='| '+row['organism']+' | '+' | '.join(f'{float(row[k]):.5g}' for k in ['GPU32_D_residual','CPU32_D_residual','CPU64_D_residual','CPU64_max_cell_L2','CPU64_RMS_cell_L2'])+' |\n'
  text+=f'''
Das RMS der16D-Zellnormen ist hier ausdrücklich √(Mittel über576 Zell-L2²), also viermal das Komponenten-RMS über9216 Werte. `reference_precision.tsv` enthält beide Normierungen und zusätzlich Maximalnormen für GPU32/CPU32/CPU64. CPU und GPU können sich durch Reihenfolge von Matrixmultiplikationen und Summen im Rundungsbereich unterscheiden; keine Regel wurde geändert. Die Referenzresiduen der entsprechenden Grafik sind klar als **CPU**-Auswertungen markiert.

Die GPU32-FULL-Kontrolle driftet bis256 über das ganze Gitter nur um höchstens **{base['whole_to_original'][:,0,-1].max():.4g}** Komponenten-RMS vom ursprünglichen Zustand. In GPU64 beträgt diese kleine Kontrollverschiebung **{double['whole_to_original'][:,0,-1].min():.4g}…{double['whole_to_original'][:,0,-1].max():.4g}**. Deshalb bleibt der gepaarte Kontrollbezug auch im späten Zustand wichtig.

## 4. Lokaler16×16-Jacobian und numerische Fixpunktnäherungen

**epistemic_status: observation**

Die Ableitung ist der vollständige diskrete lokale Update-Jacobian ∂f_D/∂h_D bei festen ursprünglichen Nachbarwerten, einschließlich Identitätsanteil und Tanh. Er wurde mit Autograd sowohl in float32 als auch float64 berechnet und unabhängig analytisch aus den Originalgewichten geprüft. Alle16 komplexen Eigenwerte je Organismus und Analysepunkt stehen in `local_eigenvalues.tsv`.

Eine ausschließlich lokale float64-Newton-Verfeinerung löst f_D(x)−x=0 mit denselben eingefrorenen Nachbarn. Keine dieser Näherungen ersetzt den ursprünglichen D-Zustand in einem Pulsversuch; es wird auch kein vollständiger9216D-Gewebefixpunkt gelöst.

| ID | ρ(J64) am ursprünglichen D | ρ(J64) an lokaler Näherung | σmax am ursprünglichen D | Entfernung Näherung zum Original | Residuum der Näherung |
|---|---:|---:|---:|---:|---:|
'''
  for row in fixed:
    text+='| '+row['organism']+' | '+' | '.join(f'{float(row[k]):.9g}' for k in ['initial_rho64','root_rho','initial_sigma64','root_distance','root_residual'])+' |\n'
  text+=f'''
Alle8 Näherungen erfüllen das vorab festgelegte Kriterium Residuum<10⁻¹⁰ und Abstand<10⁻³ zum Original. Tatsächlich liegen die Abstände bei {s['root_distance_range'][0]:.4g}…{s['root_distance_range'][1]:.4g}, die Residuen bei {s['root_residual_range'][0]:.4g}…{s['root_residual_range'][1]:.4g}. Die größten Eigenwertbeträge liegen auch an den verfeinerten Punkten strikt unter1. Nach dem vorab gewählten Nah-an-eins-Kriterium |ρ−1|<10⁻⁴ ist keiner der acht Punkte grenzwertig. Es gibt auch keine ReLU-Knicknähe: das kleinste absolute erste MLP-Preaktivierungselement am Referenzpunkt ist mindestens {min(float(r['reference_minabs_preactivation64']) for r in fixed):.6f}, weit oberhalb10⁻⁸.

**epistemic_status: inference**

Für einen tatsächlichen differenzierbaren lokalen Fixpunkt würde ρ<1 lokale lineare asymptotische Stabilität implizieren. Hier sind sehr nahe numerische lokale Lösungen mit klar innerhalb des Einheitskreises liegenden Eigenwerten nachgewiesen, aber keine exakte Existenz durch Intervallarithmetik oder symbolische Rechnung. Die Kombination aus kleinem unabhängig verifiziertem Residuum, spektralem Abstand zur1 und nichtlinearer Rückkehr der getesteten Pulse stützt lokale Stabilität stark. Diese Evidenz ist präziser als „GPU32 bewegt sich nicht mehr“.

σmax liegt bei etwa1,04462>1, obwohl ρ≈0,98067<1. Nichtnormale transiente Verstärkung bleibt damit für passende Richtungen möglich. Die drei vorgegebenen Pulsrichtungen sind keine vollständige Suche über alle Richtungen; aus ihrer Rückkehr folgt weder globale Kontraktion in jedem Schritt noch ein beliebig großer stabiler Einzugsbereich.

![Lokale Spektren, Residuen und Präzisionsvergleich](03_spectra_roots_and_precision.png)

## 5. Erholung nach256 Updates

**epistemic_status: observation**

Jede Zelle zeigt das **mittlere R_D(256) über acht Organismen**; in Klammern die Anzahl mit starker Synchronisation über193…256, Nenner8. Mediane, SD, Spannweiten und absolute Abstände sind vollständig in den Einzel- und Aggregat-TSVs enthalten.

| Bedingung | FROZEN | REPLAY | FULL |
|---|---:|---:|---:|
'''
  for c in plan['conditions'][1:]:
    values=[]
    for mode in plan['modes']:
      row=next(r for r in aggregates if r['precision']=='float32' and r['horizon']=='256' and r['mode']==mode and r['condition_id']==str(c['condition']))
      values.append(f"{float(row['R_end_mean']):.6g} ({row['strong_sync_count']}/8)")
    text+='| '+c['name'].replace('_',' ')+' | '+' | '.join(values)+' |\n'
  text+=f'''
Bei256 synchronisieren nach diesem Fensterkriterium FROZEN64/96, REPLAY64/96, FULL96/96 Pulstests. **Alle96 Endwerte** jedes Modus liegen zwar bereits unter0,01; bei O2-FROZEN/REPLAY lagen jedoch frühere Werte des vorgeschriebenen Endfensters noch darüber. Keines dieser Verhältnisse darf als96 unabhängige Organismen interpretiert werden: Die Stichprobe umfasst acht Ausgangsorganismen, Bedingungen sind innerhalb jedes Organismus gepaart.

Der Anfangsabfall wurde vorab als g=−ln(R16)/16 definiert; er ist positiv bei anfänglicher Abnahme. In GPU32 reichen die individuellen Werte über alle Modi und Bedingungen von {min(float(r['initial_log_decay_rate']) for r in subset('float32',256,'FROZEN')+subset('float32',256,'REPLAY')+subset('float32',256,'FULL')):.6f} bis {max(float(r['initial_log_decay_rate']) for r in subset('float32',256,'FROZEN')+subset('float32',256,'REPLAY')+subset('float32',256,'FULL')):.6f} pro Update. Das ist ein deskriptives Intervall, keine allgemeine Lyapunov-Exponentenschätzung. R1,R16 und g sind für jeden Einzelfall archiviert.

FROZEN und REPLAY sind in der gesamten GPU32-Basismessung und Verlängerung **bitgleich**. Die vier Kontrollnachbarn liefern dort numerisch dieselben Werte. In float64 muss das nicht exakt gelten: der größte absolute Unterschied der beiden zentralen Zeitreihen bis256 ist {s['base_FROZEN_REPLAY_central_max_abs64']:.4g}, weil die ungestörte mathematische Referenz geringfügig nachrelaxiert. Die gepaarten Antwortkurven und die Schlussfolgerung bleiben praktisch gleich; Gleichheit wurde gemessen, nicht vorausgesetzt.

![Alle zwölf Erholungsverläufe](01_recovery_curves.png)

![256-Schritt-Endwerte und vollständige Geweberückkehr](02_residuals_and_whole_tissue.png)

Bei256 ist die starke relative Synchronisation noch nicht dasselbe wie absolute mikroskopische Rückkehr. Nur21/96 FULL-Paare in float32 erfüllen bereits **gleichzeitig** den D-Abstand≤10⁻⁵ und das Ganzgitter-RMS≤10⁻⁶ im gesamten letzten32er-Fenster; in float64 sind es16/96. Diese Differenz liegt nahe einer festgelegten numerischen Grenze und wird nicht als mechanistischer Präzisionseffekt interpretiert. FROZEN/REPLAY erfüllen die strengere zentrale Nähe bei256 noch in keinem Fall.

## 6. Vorab ausgewählte Verlängerungen und absolute Residuen

**epistemic_status: observation**

Für jede der sechs ε=0,40-Bedingungen erfüllt bei1.024 jeder Modus bei **8/8 Organismen** das Synchronisations-, zentrale Nähe- und Ruhe-Kriterium. FULL erfüllt zusätzlich die vollständige Gewebenähe in sämtlichen48 Fällen. Die folgende Tabelle zeigt die Endwertspannweiten über die48 verlängerten Fälle, nicht über nachträglich ausgewählte Bestfälle.

| Präzision | Modus | absolute D-Distanz min…max | normiertes R_D min…max | größtes Ganzgitter-RMS am Ende |
|---|---|---:|---:|---:|
'''
  for dtype in ['float32','float64']:
    for mode in plan['modes']:
      rows=subset(dtype,1024,mode)
      text+=f"| {dtype} | {mode} | {min(float(r['d_end']) for r in rows):.5g}…{max(float(r['d_end']) for r in rows):.5g} | {min(float(r['R_end']) for r in rows):.5g}…{max(float(r['R_end']) for r in rows):.5g} | {max(float(r['whole_RMS_end']) for r in rows):.5g} |\n"
  text+='''
Bei FROZEN und REPLAY ist die außerhalb von D vorgeschriebene Umgebung innerhalb eines Puls-Kontroll-Paares identisch; die gesamte Paardifferenz liegt definitionsgemäß in D. Bei FULL können auch andere Zellen Unterschiede tragen, weshalb dessen vollständiges Gitter separat geprüft wird. Eine kleine D-Distanz alleine hätte dafür nicht genügt.

Die float32-Endwerte zeigen kleine Plateaus und Fluktuationen, die in float64 weitgehend verschwinden. Bei den vorab definierten Abstandsdeskriptoren wird in der Basismessung kein R-Anstieg>10⁻⁵ registriert; kleine sichtbare Rundungsfluktuationen am Ende sind davon ausdrücklich zu unterscheiden. Lokale Maxima/Minima des Abstands mit festgelegter Prominenz werden in der TSV dokumentiert, nicht als Nachweis eines periodischen16D-Orbits ausgegeben. Ein monoton kleinerer Abstand würde umgekehrt Oszillation einzelner Komponenten nicht logisch ausschließen.

Die48 Low-Dose-Fälle enden weiterhin bei256; zu ihrer späteren absoluten Rückkehr wird keine zusätzliche Behauptung gemacht. Die lineare Stabilitätsevidenz und die beobachtete Rückkehr der höher dosierten, verlängerten Pulse werden davon getrennt berichtet.

## 7. Sichtbare Figur und gleiches mikroskopisches Ziel

**epistemic_status: observation**

In allen gespeicherten Zeiten, Modi, Präzisionen und Pulsbedingungen bleibt das **vollständige576-Pixel-F exakt korrekt**, ebenso seine Kontrollen. Kein falsch schwarzer oder falsch weißer Pixel wurde beobachtet. Für FROZEN ist das Außengewebe statisch, für REPLAY folgt es der vorgegebenen Kontrolle, für FULL wurde die echte vollständige dynamische Figur geprüft. Die Masken sind für jeden Zeitpunkt verlustfrei als Bits archiviert.

Bei256 ist die sichtbare Robustheit daher wesentlich weiter als die absolute16D-Rückkehr. In den verlängerten Fällen kehren D und bei FULL das gesamte Gewebe anschließend in enge numerische Nähe ihrer eigenen ungestörten Trajektorie zurück. Es wird weder Rückkehr zu **exakt denselben float32-Bytes** noch zu exakt dem ursprünglichen, in float64 leicht nachrelaxierenden t=10.000-Zustand behauptet.

![Räumliche Restunterschiede und sichtbare Maskenprüfung](04_spatial_and_phenotypic_recovery.png)

**epistemic_status: inference**

- **A — Lokale stabile Fixpunktstruktur:** klar numerisch gestützt. Feste Nachbarn reichen für die Rückkehr der getesteten endlichen Pulse; FULL beschleunigt sie.
- **B — Stabilität ausschließlich durch dynamisches Feedback:** hier nicht gestützt. D ist im späten festen Umfeld gerade nicht lokal instabil; die größten Eigenwertbeträge bleiben unter1.
- **C — Verschiedene mikroskopische stationäre Endpunkte:** keine belastbare Evidenz aus diesen Versuchen. Kleine float32-Restunterschiede sind stark präzisionsabhängig; in float64 liegen die verlängerten Pulse sehr nahe ihrer Kontrolle. Unterschiedliche letzte Bits werden nicht als unterschiedliche biologische Attraktoren interpretiert.
- **D — Sichtbare, aber zunächst unvollständige mikroskopische Erholung:** bei256 zutreffend und für nicht verlängerte Bedingungen nur bis dahin beobachtet. Für die sechs verlängerten Bedingungen ist die Rückkehr bei1.024 deutlich weiter fortgeschritten; daraus folgt keine universelle Behauptung für beliebige Pulse oder Zeiten.

Ein mathematisch exakter globaler Gewebefixpunkt und dessen vollständiges9216×9216-Spektrum wurden nicht bestimmt. Die lokalen16×16-Befunde und die finite vollständige Geweberückkehr beantworten unterschiedliche Teile der Frage.

## 8. Vergleich mit Tasks29,30 und31

**epistemic_status: observation**

Task29 fand bei globalt=48 an D0/96 starke lokale Synchronisation bisτ64 bei festen Nachbarn und erhebliche Kontrollbewegung. Task30 fand bei gleichem frühen Ausgangszeitpunkt kleinere Full-Endabstände als Replay in96/96 Paaren, ohne starken Erfolg bis64. Task31 zeigte späteren Stillstand im float32-Rundungsbereich und keinen sichtbaren Ausfall bis100.000. Task32 ergänzt nun lokale Spektren und Rückkehr im späten Zustand.

**epistemic_status: inference**

Die Unterschiede sind vereinbar mit einer frühen internen Relaxationsphase und späterer lokaler Stabilisierung. Es ist aber **kein gepaarter kausaler Alterseffekt**: Tasks29/30 verwenden Task25-Initialisierungen, Task32 verwendet andere Task31-Seeds; zudem unterscheiden sich die Erholungshorizonte. Auch im aktuellen späten Versuch ergeben die ersten64 Schritte nach dem strengen49…64-Kriterium nur0/96 FROZEN-,0/96 REPLAY- und32/96 FULL-Erfolge. Ein kurzes Fenster allein hätte die lokale späte Stabilität somit weiterhin unvollständig beschrieben.

**epistemic_status: speculation**

Eine Zustandsabhängigkeit des lokalen Stabilitätsspektrums könnte die frühe und späte Dynamik verbinden. Eine allgemeine Entwicklung eines globalen Attraktors, ein Potential oder ein universeller Mechanismus kollektiver Morphogenese werden daraus nicht rekonstruiert. Dafür fehlen hier passende globale Spektren und ein streng kohortengepaarter Altersvergleich.

## 9. Audit und Abschluss

**epistemic_status: observation**

`plan.json` wurde vor allen neuen Erholungsverläufen geschrieben. Die einzige Erweiterung folgte exakt der vorab archivierten Regel; keine neuen Richtungen, Dosen, Organismen oder weiteren Horizonte nach Resultatsicht. Primäre Ausgangszustände unverändert, nur der vorgesehene einmalige Puls. Keine neue PCA, kein Training, keine Winkeländerung, keine Parametergradienten.

Ausführung: physischeGPU1, `CUDA_VISIBLE_DEVICES=1`, deterministische PyTorch-Algorithmen, TF32aus, `CUBLAS_WORKSPACE_CONFIG=:4096:8`; CPU für lokale Ableitung und Newton-Diagnostik. Basiskohorte pro Präzision: acht Organismen×drei Modi×(eine Kontrolle+zwölf Pulse); verlängert wurden sechs Pulse plus die Kontrollen je Modus. Präzisionsvalidierung ist ausdrücklich eine zweite, identisch initialisierte Rechnung und keine unabhängige Kohorte. Laufzeit einschließlich Speicherung und lokaler Diagnostik: **{run['elapsed_seconds']:.3f}s**. Keine fehlgeschlagenen oder unvollständigen wissenschaftlichen Läufe.

Unabhängige Verifikation prüft alle gespeicherten lokalen Frozen-/Replay-Übergänge algebraisch in NumPy, alle vorhandenen benachbarten Vollgitter-Snapshots und Endpunkt-Updates, die analytischen Jacobians, Rootresiduen, Pulsidentität, Regel der Verlängerung, Maskenbits und Normierung. Sie erzeugt keine weiteren verketteten Rollouts. Größter analytischer Jacobianfehler32/64: {v['analytic_Jacobian_max_error32']:.4g}/{v['analytic_Jacobian_max_error64']:.4g}; größtes unabhängig berechnetes Rootresiduum: {v['root_residual_numpy_max']:.4g}. `verification.json` enthält die Fehler je Stufe. Die Originalmanifeste von Tasks20…31 wurden mit insgesamt **{source_count} Einträgen** geprüft; sämtliche Originaldateien sind unverändert.

Vollständige zentrale16D-Zeitreihen, alle sichtbaren Masken, Ganzgitter- und räumliche Abstände, Kontrollnachbarn, ausgewählte Vollzustände, Eigenwerte, Seedprovenienz und vier Abbildungen sind archiviert. Lokaler Ordner und Serverkopie `/home/claus/projects/SymmetricMorpho/32_Late_Fixed_Points_and_Collective_Stabilization` stimmen per SHA-Manifest überein. Task32 endet hier ohne automatische Folgeaufgabe.
'''
  (ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
  readme='''# Task32 — Lokale späte Stabilität und Kopplung

Wissenschaftlicher Bericht: [ERGEBNISSE.md](ERGEBNISSE.md), mit explizitem `epistemic_status`. Originales Task20-F-R1, acht vorab festgelegte Task31-IDs0…7, unveränderte Vollzustände bei globalt=10.000. Keine Neuberechnung der Task31-Lebensdauerverläufe. Task30-Pulsdefinitionen bytegleich übernommen, einmaliger Puls, kein Reset. Alle neuen Python-Dateien mit zwei Leerzeichen je Einrückungsstufe.

## Quellen und Prospektivität

`Task32.md`, `plan.json`, `organisms.json`, `RUN_STARTED.json`, `initial_states.npz` sichern Aufgabe, vorab festgelegte Bedingungen, Seeds und tatsächliche Startzustände. `model.py` ist eine bytegleiche Originalkopie. `directions.npz` und `conditions.tsv` entsprechen Task30. Gegenüber den früheren Task25-Pulsversuchen ist dies eine andere unabhängige Kohorte: kein gepaarter Altersvergleich.

`initial_states.npz/h`: (8,24,24,16), `initial_D`: (8,13,16), `actual_impulses`: (8,13,16), Kontrolle0 hat Puls0. Zielmaske, ursprüngliche Logits und IDs/Datenseeds sind enthalten. D=row23,col20, u=−4,v=+1. Nachbarreihenfolge N,S,E,W entspricht row22,col20 / row0,col20 / row23,col21 / row23,col19.

## Dynamikarchive

`primary_256.npz` ist die unveränderte GPU-float32-Basisrechnung, `primary_1024.npz` ihre prospektive Fortsetzung für die sechs Dosis0,40-Bedingungen. `precision64_256.npz`/`precision64_1024.npz` sind dieselben Startzustände und tatsächlichen Pulse, exakt nach float64 übernommen, mit unveränderter Regel und lediglich höherer Rechenpräzision. Keine neuen unabhängigen Organismen.

In jedem Archiv:

- `h`: (3,8,K,T,16), Modus FROZEN/REPLAY/FULL, Organismus, Bedingung, gespeicherte Zeit, Kanal. `logits`: (3,8,K,T). Die Kontrolle ist Bedingung0. `condition_ids` benennt globale Task30-Bedingungsnummern; Basis K=13,T=257, Fortsetzung K=7,T=769 mit τ=256…1024. Der Anfang256 der Fortsetzung wiederholt den Endpunkt der Basis; bei Zusammenführung nur einmal verwenden.
- `central_step`: (3,8,K,T), 16D-L2-Schrittnorm. Der erste Eintrag eines Archivs ist nur Platzhalter0; bei Fortsetzung liefert die Basis den echten Schritt nach256. `whole_grid_step_RMS`: (8,K,T), nur FULL, pro9216 Komponenten.
- `central_to_original`: (3,8,K,T), absoluter Abstand zum ursprünglichen späten D. `whole_grid_to_original_RMS`: (8,K,T), FULL gegenüber ursprünglichem Gewebe, getrennt vom gepaarten Puls-Kontroll-Abstand.
- `whole_grid_pair_L2`: (3,8,K−1,T). Für FROZEN/REPLAY trägt definitionsgemäß nur D zur Paardifferenz bei. FULL wird über sämtliche576×16 Komponenten berechnet. RMS = L2/96.
- `packed_masks`: (3,8,K,T,72) uint8, `np.unpackbits(...,axis=-1)` ergibt alle576 binären Pixel row-major. Im Frozen-Modus bleibt die Außenmaske statisch, im Replay folgt sie der ungestörten Full-Kontrolle. Die tatsächliche Full-Dynamik wird gesondert geprüft; keine bloße Prüfung von D.
- `full_pair_L2_maps`: primär (8,K−1,T,24,24), float32-kompakt gespeicherte per-Zell16D-L2-Differenzen. In Präzisionsarchiven leer; dort bleiben zentrale und Ganzgitter-Normen sowie Snapshots in voller float64-Präzision erhalten. Ganzgitternormen selbst werden in beiden Präzisionen aus float64-Differenzen berechnet.
- `full_snapshot_h` und `full_snapshot_times`: Vollzustände bei0,1,16,64,255,256; Fortsetzung256,512,1023,1024. Achsen Zeit,8,K,24,24,16. Keine dichte Vollgitter-Zeitreihe erforderlich.
- `control_neighbors`: (8,T,4,16) ungestörte FULL-Werte, Eingang beiτ treibt Replay-Schrittτ→τ+1. `endpoint_full_h`, `endpoint_full_next`, `endpoint_next` dienen der Ein-Schritt-Punktdiagnostik am Ende; die zusätzliche Funktionsauswertung ist kein weiterer gespeicherter Trajektorienzeitpunkt.

Die `*_metrics.npz`-Dateien enthalten dazu vollständiges R und d mit Form(3,8,K−1,T), zentrale/Ganzgitter-Abstände, Zeit- und Bedingungsachsen, Fehlerzählungen und ΔLogits. R benutzt die tatsächliche initiale Pulsnorm, auch in der Fortsetzung; dort wird nicht neu durch den Abstand bei256 dividiert. Kontrollen erhalten keinen undefinierten R-Wert.

## Fixpunkt- und Präzisionsdateien

`fixed_analysis.npz`: unveränderte Referenzvollgitter, CPU-Ein-Schritt-Werte in32/64Bit, feste Nachbarwerte, lokale16×16-Jacobians32/64 und acht lokale numerische Rootnäherungen mit deren float64-Jacobians. Diese lokalen Punkte wurden nie in Pulsversuche eingesetzt. Sie sind keine globalen Gewebefixpunkte.

`fixed_analysis.json` ist die ursprüngliche CPU-Diagnostik. `fixed_point_results.tsv` ergänzt größte Singularzahlen, Nah-an-eins- und ReLU-Knickflags. `reference_precision.tsv` trennt ausdrücklich GPU32-, CPU32- und CPU64-Residuen. Maximalnorm und RMS der16D-Zellnormen unterscheiden sich vom Komponenten-RMS; Zellnorm-RMS ist viermal Komponenten-RMS. `local_eigenvalues.tsv` enthält alle komplexen Eigenwerte je Organismus, Punkt und Präzision. Nichtnormale Verstärkung ist trotz ρ<1 möglich.

## Tabellen, Kriterien und Abbildungen

`individual_results.tsv` enthält alle Modus×Organismus×Puls-Fälle je Präzision und berichtetem Horizont; `aggregate_results.tsv` je Gruppe n=8 mit Mittel/Median/SD/Spannweite und Erfolgszahlen. 96 Bedingungen sind keine96 unabhängigen Organismen. `time_summary.tsv` enthält vollständig abgetastete Gruppenmittel und Streuungen, individuelle Verläufe bleiben im h-Archiv. `paired_results.tsv`, `precision_comparison.tsv` und `control_results.tsv` behalten Rohwerte und Unterschiede.

Initialrate g=−ln(R16)/16, R1/R16 ebenfalls archiviert. Synchronisation: alle letzten64 R<0,01. Numerische D-Nähe: alle letzten32 absoluten Abstände≤10⁻⁵. Gekoppelte mikroskopische Nähe verlangt zusätzlich alle letzten32 Ganzgitter-RMS≤10⁻⁶. Diese Toleranzen sind keine Gleichheit letzter Bits und kein asymptotischer Stabilitätsbeweis. Einzelfall-Ruhe: letzte32 zentrale Schritte≤10⁻⁶; bei FULL zusätzlich alle Ganzgitter-Schritte pro Komponente≤10⁻⁷.

`extension_decision.json` dokumentiert die Regel und alle Auslöser. Nur die vorab benannten Bedingungen7…12 durften verlängert werden; alle lösten aus. Bedingungen1…6 enden bei256, ohne spätere absolute Rückkehrbehauptung. Endfenster in Fortsetzungsmetriken bezeichnen das entsprechende1024-Ende; Minima/Maxima/Nichtmonotonie dort beziehen sich auf den gespeicherten Abschnitt256…1024. Die Kurvenabbildung setzt die beiden Abschnitte korrekt zusammen. R-Anstieg>10⁻⁵ ist nur ein numerischer Nichtmonotonie-Deskriptor; Normextrema sind kein vollständiger16D-Oszillationstest.

Vier PNG-Figuren: alle zwölf Erholungskurven, Endabstände/Ganzgitterrückkehr, lokale Spektren/Residuen/Präzision, räumliche Restunterschiede/Vollmaskenprüfung. Die Skalierung nennt grafische Böden, Rohwerte werden nicht gekappt. FROZEN und REPLAY überlagern sich in der primären float32-Rechnung exakt; Orange ist zur Erkennbarkeit gestrichelt.

## Reproduzierbare Programme

`prepare.py` erzeugt den prospektiven Plan und prüft Quellen; `dynamics.py` enthält die genaue lokale Originalregel mit explizitem Broadcasting. `experiment.py` berechnet nur die geplanten Basen und ausgelösten Fortsetzungen, mit Startmarker gegen stilles Überschreiben und `failure.json` im Fehlerfall. Keine wissenschaftlichen Läufe fehlgeschlagen. `analysis.py` erzeugt ausschließlich aus gespeicherten Daten Metriken, Tabellen und Figuren; `report.py` erzeugt README und Ergebnisbericht.

`verify.py --read-only` prüft Quellen, Pulsidentität, Startzustände, Verlängerungsregel, alle lokalen gespeicherten Übergänge unabhängig in NumPy, Vollgitter-Snapshot-Nachbarzeiten und Endpunkt-Funktionswerte, analytische Jacobians, Rootresiduen, gepackte Masken und Ganzgitternormen. Keine neuen verketteten Rollouts. Übergangstoleranzen5×10⁻⁶ in32Bit und10⁻¹¹ in64Bit; die tatsächlichen Fehler stehen in `verification.json`. `source_audit.py --read-only` verifiziert alle unveränderten Originalmanifeste20…31. Ohne Flag werden Prüf-JSONs geschrieben. `python manifest.py --check` prüft das fertige Paket; ohne Flag nur bei bewusster Neupaketierung verwenden.

Originalrechnung auf physischer GPU1, `CUDA_VISIBLE_DEVICES=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, deterministische PyTorch-Algorithmen, TF32aus. Originalumgebung PyTorch2.5.1+cu118 auf GTX TITAN X. Keine SciPy-Abhängigkeit: lokale Verfeinerung über eigene gedämpfte Newton-Schritte mit NumPy16×16-Lösung und exaktem Autograd-Jacobian. Analyse benötigt NumPy/Matplotlib und CPU-PyTorch zum Gewichte-Lesen. `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2` genügen. Alle Quellen und ursprünglichen Experimente bleiben unverändert.

Audit und Laufmetadaten: `audit.json`, `run.json`, `experiment.log`, `verification.json`/`.log`, `source_manifest_audit.json`/`source_audit.log`. `manifest.sha256` schützt alle Dateien außer Caches und sich selbst. Serverkopie `/home/claus/projects/SymmetricMorpho/32_Late_Fixed_Points_and_Collective_Stabilization`, persistenter Start tmux `late32`, vollständig abgeschlossen. Keine automatische Folgeaufgabe.
'''
  (ROOT/'README.md').write_text(readme,encoding='utf-8')

if __name__=='__main__':
  main()
