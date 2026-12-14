# -*- coding: utf-8 -*-
"""German interpretation and data dictionary, generated from actual results."""
import csv
import json
import numpy as np
from common import ROOT,EXPECTED,AGES


def rows(name):
  with (ROOT/name).open(encoding='utf-8') as f:
    return list(csv.DictReader(f,delimiter='\t'))


def fmt(value):
  return f'{float(value):.6g}'


def main():
  s=json.loads((ROOT/'summary.json').read_text());v=json.loads((ROOT/'verification.json').read_text())
  a=s['reference'];cohorts={r['name']:r for r in s['cohorts']};records=json.loads((ROOT/'cohort_records.json').read_text())
  tables=[]
  for row in s['cohorts']:
    interval='— (deterministische Kontrolle)' if row['Wilson95'] is None else '…'.join(f'{100*x:.1f}%' for x in row['Wilson95'])
    first='zensiert' if row['first_correct_observed_range'] is None else '…'.join(map(str,row['first_correct_observed_range']))
    tables.append(f"| {row['name']} | {row['successes_by1024']}/{row['n']} | {interval} | {first} | {row['confirmation_count']} | {row['final_correct']}/{row['n']} | {','.join(map(str,row['horizons']))} |")
  hstar='\n'.join(f'| {i} | {x:.12g} | {a["root"]["components"][i]:.12g} |' for i,x in enumerate(a['hstar_components']))
  fits=[]
  for row in s['primary_decay']:
    if row['reference'] not in ['paired_f32','paired_f64']:
      continue
    f=row['fit']
    fits.append(f"| {row['reference']} | {row['metric']} | {row['model']} | {row['usable_shells']} | {row['fit_min']}…{row['fit_max']} | {fmt(f['xi']) if f and 'xi' in f else '—'} | {fmt(f['p']) if f and 'p' in f else '—'} | {fmt(f['offset']) if f and 'offset' in f else '—'} | {fmt(f['log_RMSE']) if f else 'kein Fit'} | {fmt(f['log_R2']) if f else '—'} |")
  remote=rows('remote_distances.tsv');energy=rows('energy_localization.tsv');white=rows('white_thresholds.tsv')
  rem=[]
  for precision in ['float32','float64']:
    for reference in ['paired','hstar','root']:
      for region in ['remote_dge4','remote_dge8']:
        sel=[r for r in remote if r['precision']==precision and r['reference']==reference and r['region']==region]
        rem.append(f"| {precision} | {reference} | {region} ({sel[0]['cells']} Zellen) | {fmt(np.mean([float(r['median_L2']) for r in sel]))} | {fmt(min(float(r['min_L2']) for r in sel))}…{fmt(max(float(r['max_L2']) for r in sel))} |")
  white_lines=[]
  for r in white:
    if r['reference']=='paired_f32':
      white_lines.append(f"| {r['region']} | {r['cells']} | {r['threshold_L2']} | {100*float(r['mean_fraction']):.4g}% |")
  e_lines=[]
  for r in energy:
    if r['reference']=='paired_f32' and int(r['distance']) in [0,1,2,3,4,6,8,10,12]:
      e_lines.append(f"| {r['distance']} | {r['cells_within']} | {100*float(r['mean_fraction']):.9g}% |")
  uncertainty='\n'.join(f"- {r['reference']}, {r['metric']}: ξ-Laufmittel {fmt(r['xi_run_mean'])}, SD {fmt(r['xi_run_SD'])}, Bereich {fmt(r['xi_run_min'])}…{fmt(r['xi_run_max'])}; Bootstrap-95% {fmt(r['xi_bootstrap95'][0])}…{fmt(r['xi_bootstrap95'][1])}." for r in s['decay_uncertainty'])
  sensitivity=rows('decay_fits.tsv')
  primary32={r['model']:r['fit'] for r in s['primary_decay'] if r['reference']=='paired_f32' and r['metric']=='F_manhattan'}
  primary_statement=(f"Der einfache Exponentialfit ergibt deskriptiv ξ={fmt(primary32['exponential']['xi'])} Gitterabstände, "
    f"aber RMSE(ln D)={fmt(primary32['exponential']['log_RMSE'])} mit strukturierten Residuen. "
    f"Potenzgesetz und Exponentialfunktion mit Offset erreichen {fmt(primary32['power']['log_RMSE'])} bzw. "
    f"{fmt(primary32['exponential_offset']['log_RMSE'])}. Damit ist der reine Exponentialabfall nicht eindeutig bevorzugt; "
    "eine einzige belastbare asymptotische Abklinglänge lässt sich hier nicht festlegen.") if all(primary32.values()) else 'Die ausreichenden gültigen Fitfenster und Modellgrenzen sind in der Tabelle ausgewiesen.'
  sensitive=[]
  for label in ['paired_f32','paired_f64']:
    values=[float(r['xi']) for r in sensitivity if r['reference']==label and r['metric']=='F_manhattan' and r['model']=='exponential' and r['xi']]
    sensitive.append(f"{label}: ξ={fmt(min(values))}…{fmt(max(values))}" if values else f'{label}: keine gültigen Fits')
  fields=rows('mature_field_comparisons.tsv');good_fields=[r for r in fields if r['exact_F']=='True']
  compare='Für erfolgreiche verzögerte Zweige ergeben sich bei zeitgleichem τ folgende Komponenten-RMS-Distanzen zum gewöhnlichen F: '+('; '.join(f"{name}: {fmt(min(float(r['component_RMS']) for r in good_fields if r['cohort']==name))}…{fmt(max(float(r['component_RMS']) for r in good_fields if r['cohort']==name))}" for name in sorted({r['cohort'] for r in good_fields if r['cohort']!='age0_add_f32'})) or 'keine verzögerten Erfolge')+'.'
  t1=np.array([float(r['component_RMS']) for r in fields if r['cohort']=='age1_add_f32'])
  t1data=np.load(ROOT/'cohorts/age1_add_f32.npz');late_data=np.load(ROOT/'cohorts/age10000_add_f32.npz');late64=np.load(ROOT/'cohorts/age10000_add_f64.npz')
  late_success=sum(cohorts[f'age{age}_{protocol}_f32']['successes_by1024'] for age in [512,10000] for protocol in ['add','replace'])
  range_rows='\n'.join(f"| {r['name']} | {fmt(r['post_pulse_range'][0])}…{fmt(r['post_pulse_range'][1])} | {r['post_pulse_abs_gt4']} |" for r in records if r['age'] in [512,10000])
  text=f'''# Task34 — Lokalisierte morphogenetische Anregung und Kompetenz des Hintergrunds

## Kernergebnis

**epistemic_status: observation**

Der homogene weiße Task33-Hintergrund besitzt in der uniformen 16D-Abbildung eine erfolgreich verfeinerte float64-Nullstelle: Restnorm **{fmt(a['root']['residual_L2'])}**, Abstand vom empirischen h* **{fmt(a['root']['displacement_L2'])}**. Das reife F wird als endliche räumliche Differenz gegenüber demselben ungesäten Gewebe beschrieben, einschließlich weiß bleibender Zellen. Karten, geometrische Schalen und Präzisionskontrollen bestimmen, wie stark diese Differenz mit dem Abstand vom F abnimmt.

Der Standardmarker erzeugt bei T=0 **{cohorts['age0_add_f32']['successes_by1024']}/64**, bei T=1 **{cohorts['age1_add_f32']['successes_by1024']}/64** vollständige F-Masken. Bei T=10.000 sind es **{cohorts['age10000_add_f32']['successes_by1024']}/64**; der Ersatz aller 16 Seedkomponenten erreicht dort **{cohorts['age10000_replace_f32']['successes_by1024']}/64**. Alle tatsächlichen Horizonte und die bedingt ausgelösten Kontrollen stehen unten. Nichtbildner haben keinen künstlichen Bildungszeitpunkt.

**epistemic_status: inference**

Eine räumlich konzentrierte, spät praktisch stationäre Zustandsdifferenz ist eine sinnvolle numerische Beschreibung. Ein mathematisch lokalisierter Attraktor, globale Eindeutigkeit, ein Alterungsmechanismus oder eine Phasen-/kritische Transition folgen daraus nicht. Auch ein Protokollversagen beweist keine absolute Inkompetenz des Gewebes.

## 1. Originalmodell, Paarung und vorab festgelegter Ablauf

**epistemic_status: observation**

Unverändertes Task20-F-R1, Update 2500, `SteerableNCA('B')`; SHA-256 `{EXPECTED}`. 24×24 periodisch, 16 Zustandskomponenten, vier kardinale Nachbarn, θ=0°, ursprüngliches `model.step`, Readout Logit>0, kein Training und keine Gewichts-/Regeländerung. `model.py`, `protocol.py` und `targets.py` sind bytegleich zu Task20/33. Alle 20 schwarzen und 556 weißen Zielpixel werden geprüft; die Seedzelle ist weiß.

Verwendet werden sämtliche 64 archivierten Task33-Anfangspaare (Datenseeds 330000…330063), ohne neue Ziehung und ohne Auswahl nach Erfolg. Seedkoordinaten: row=−v mod24, col=u mod24, Seed bei (0,0). Die Folgerechnungen laufen in derselben Serverumgebung wie Task33: CPU, zwei Threads, deterministische Algorithmen, float32; der erste acht IDs umfassende Präzisionsarm beginnt bei denselben gespeicherten float32-Arrays, die **vor dem ersten Update** nach float64 konvertiert werden. Keine spät neu gestartete float64-Relaxation wird als vollständige Rekonstruktion bezeichnet. GPU-Belegung wurde geprüft; GPU1 war frei, die CPU wurde zur direkten Task33-Reproduktion gewählt. Die bestehende Serverumgebung enthält kein SciPy; Root und Simulation benötigen es nicht. Die lokale Fit-/Grafikauswertung nutzt die separat protokollierte SciPy-Umgebung.

`plan.json` wurde vor Interventionen eingefroren. Zehn Alterswerte: {AGES}. Standard = einmalig +2 auf Kanäle 0…3, τ=0 unmittelbar danach. Ersatz = ausschließlich die Seedzelle mit ihrem originalen gesäten t=0-Vektor überschreiben. Keine Begrenzung/Clipping des Pulses. Bei T=512 und 10.000 werden alle bis τ=1024 erfolgreichen Zweige bis 10.000 fortgesetzt; falls kein Erfolg vorliegt, die vorab bestimmten IDs 0…7. Genau homogene additive Kontrollen haben n=1: Wiederholungen wären deterministische Duplikate. Ersatzkontrollen verwenden acht unterschiedliche Originalvektoren, keine acht unabhängigen Gewebehintergründe.

## 2. Experiment A: homogener Referenzzustand

**epistemic_status: observation**

h* ist das gemeinsame Raum-/Ensemblemittel der 64 ungesäten float32-Felder bei t=10.000. Norm **{fmt(a['hstar_L2'])}**, Logit **{fmt(a['hstar_logit'])}**. Räumliche Komponentenvarianz pro Lauf: **{fmt(a['spatial_component_variance_range'][0])}…{fmt(a['spatial_component_variance_range'][1])}**. RMS-Streuung der Laufmittel um h*: **{fmt(a['between_run_mean_component_RMS'])}**.

| Komponente | empirisches h* | verfeinerte float64-Nullstelle |
|---|---|---|
{hstar}

Der float32-Ein-Schritt-Komponenten-RMS der ungesäten Endzustände liegt bei {fmt(min(a['float32_seedless_step_RMS_range']))}…{fmt(max(a['float32_seedless_step_RMS_range']))}; nach Promotion derselben Felder und einem float64-Schritt bei **{fmt(min(a['float64_one_step_RMS_range']))}…{fmt(max(a['float64_one_step_RMS_range']))}**. Der uniforme float64-Rest an h* ist {fmt(a['hstar_uniform_float64_residual_L2'])} (16D-L2, kein Komponenten-RMS). Gedämpftes Newtonverfahren, maximal 50 Schritte, L2-Ziel <10⁻¹²; erreicht nach {a['root']['iterations']} Schritten. Unabhängige NumPy-Restnorm an der Nullstelle: {fmt(v['NumPy_uniform_root_residual_L2'])}.

Die Kontrolle belegt eine nahe uniforme Nullstelle. Sie testet keine globale Stabilität, keine Einzigartigkeit und nicht das Spektrum aller räumlichen Moden.

![Referenz und Restfehler](01_homogeneous_reference.png)

## 3. Experiment B: räumliche Lokalisierung des reifen F

**epistemic_status: observation**

Primär Δh=hᶠ−hⁿ desselben Paars bei t=10.000, D=||Δh||₂ je Zelle. Sekundär hᶠ−h*; zum Beantworten der Fixpunktnähe zusätzlich Abstand zur verfeinerten Nullstelle. Die normalisierte Readout-Richtung ist û=w/||w||₂, die orthogonale Norm ||Δh−(Δh·û)û||₂. Die signierte Logitänderung ist w·Δh. Die Quadratsummenzerlegung ist unabhängig geprüft.

Primärer Abstand: minimale **toroidale Manhattan-Distanz zu irgendeiner der 20 festen schwarzen Zielzellen**. d=0 umfasst die F-Zellen. Sekundär: minimale periodische euklidische Distanz zum F; Manhattan-Distanz zum ursprünglichen Seed ist eine andere Größe. Alle Karten zeigen einen seedzentrierten Torus, rote F-Kontur und grünen Seed. Bei (u,v)=±12 treffen periodische Richtungen; Profile über alle Schalen sind keine unendliche Ebene und implizieren keine Radialsymmetrie. Kardinale Richtungsprofile verwenden den Seed und 0…11 Gitterabstände; die F-Geometrie ist ausdrücklich asymmetrisch.

![Reife Karten, Streuung und Präzision](02_mature_localization_maps.png)

**Frage 1: Wie nah sind entfernte weiße Zellen am ungesäten Fixpunkt?** „Entfernt“ wird transparent als F-Manhattan-Abstand ≥4 und ≥8 angegeben; benachbart heißt d=1. Die Werte sind Zell-L2-Normen, nicht Komponenten-RMS. min/max umfassen alle entsprechenden Zellen aller Läufe; die Median-Spalte ist das Mittel der Laufmediane.

| Präzision | Referenz | Region | Mittel der Zellmediane [L2] | global min…max [L2] |
|---|---|---|---|---|
{chr(10).join(rem)}

Die vollständigen Paare und die gemeinsame Nullstelle werden getrennt ausgewertet. Auflösungsgrenzen: Basis float32 {fmt(a['floor_basis32_L2'])}, primärer Boden **{fmt(a['primary_floor32_L2'])}**. Basis = Maximum aus Kontroll-Zellabstand der Seedless-Felder von ihrem gemeinsamen Mittel und einem float64-Ein-Schritt-Kontrollrest; primär zehnmal Basis, Sensitivität einmal/hundertmal. Beim vollständig rekonstruierten float64-Hintergrund lautet der eigene primäre Boden **{fmt(a['primary_floor64_L2'])}**. Das ist eine empirische konservative Kontrollschwelle und keine universelle Maschinengenauigkeitsgrenze. Der gemeinsame h*-Vergleich nutzt absichtlich denselben empirischen float32-Referenzvektor.

| Maximaler F-Abstand | enthaltene Zellen | Anteil der gesamten ΣD² |
|---|---|---|
{chr(10).join(e_lines)}

| Weißregion | Zellzahl je Lauf | D-Schwelle [L2] | Anteil darüber, Mittel über Läufe |
|---|---|---|---|
{chr(10).join(white_lines)}

`spatial_profiles.tsv` enthält Zellzahl und Mittel/Median/10–90%-Quantile jeder Schale pro Lauf. 2.000 Lauf-Bootstraps (Seed 340100) liefern 95%-Perzentilintervalle. Alle Zellen eines Laufs werden zusammen resampelt; ihre geringe mikroskopische Variation wird nicht als große physikalische Population ausgegeben. Karten der zwischenläufigen SD und Präzisionsdifferenzen ergänzen die praktisch deckungsgleichen Konfidenzbänder.

![Schalen, Energie und Richtung](03_profiles_energy_and_direction.png)

### Abklingmodelle und Frage 2

**epistemic_status: observation / begrenzte Modellbeschreibung**

Verglichen werden A exp(−d/ξ), A(1+d)⁻ᵖ und A exp(−d/ξ)+c mit c≥0. Alle drei nutzen **dieselben** positiven D-Schalen oberhalb des jeweiligen Kontrollbodens, gleiche Schalenwichte und kleinste Quadrate in ln D; d=0 ist ausgeschlossen. Mindestens fünf verschiedene Abstände sind erforderlich. y ist primär das Ensemblemittel der **je Lauf gebildeten Zellmediane**, keine Mischung unabhängiger Zellen. ξ wird in Gitterabständen angegeben.

| Referenz | Metrik | Modell | Schalen | Bereich | ξ | p | c | RMSE in ln D | R² in ln D |
|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(fits)}

Laufstreuung und Bootstrap der primären exponentiellen Fits:

{uncertainty}

Sensitivität der einfachen Exponentiallänge bei Manhattan-Distanz zum F gegenüber d≥1/2/3, Median/Mittel und Bodenfaktoren 1/10/100: **{'; '.join(sensitive)}**. Alle 432 Fits, ausgeschlossenen Schalen und Gründe fehlender Fits stehen in `decay_fits.tsv`; punktweise Residuen und Vorhersagen der primären Vergleiche in `decay_primary.json`. Die Zahl gültiger Fits kann kleiner sein. Kleine Lauf-Bootstrapintervalle beschreiben die fast identischen numerischen Realisierungen; Bereichs-, Modell- und Metriksensitivität bleibt davon unabhängig.

**epistemic_status: inference**

{primary_statement} Die starke räumliche Konzentration und Abnahme ist damit wesentlich besser belegt als eine bestimmte funktionale Fernschwanzform. Ein einzelnes ξ als geometrieunabhängige Materialkonstante wäre nicht gerechtfertigt: wenige korrelierte Schalen, nahe F-Ausläufer, anisotrope Richtungen und überlappende periodische Fernfelder auf 24×24 begrenzen die Interpretation. Die Modellfehler werden direkt verglichen, keine asymptotische Modellselektion und kein erzwungener unendlicher Exponentialschwanz.

![Modelle und Residuen](04_decay_model_comparison.png)

### Präzision und Stationarität

Die ersten acht Paare wurden in float64 von t=0 bis 10.000 vollständig mit der Originalregel rekonstruiert; komplette ausgewählte 16D-Zustände sind gespeichert. Abstand gewöhnlicher reifer F-Felder float32↔float64, Komponenten-RMS je Lauf: {fmt(min(a['seed32_64_component_RMS']))}…{fmt(max(a['seed32_64_component_RMS']))}; maximale Differenz der Zell-D-Normen {fmt(a['paired_maps32_64_max_D_difference'])}.

Später float32-F-Ein-Schritt-RMS in der ursprünglichen Serverumgebung: {fmt(min(a['float32_seeded_step_RMS_range']))}…{fmt(max(a['float32_seeded_step_RMS_range']))}, aus dem vorhandenen Task33-Archiv `late_precision.npz`, dessen Ausgangsfelder bitweise übereinstimmen. Ein zusätzlicher lokaler Portabilitätscheck mit Torch2.8 statt Server-Torch2.5.1 ergibt dagegen {fmt(a['local_torch28_seeded_one_step_RMS_range'][0])}…{fmt(a['local_torch28_seeded_one_step_RMS_range'][1])}. Diese winzige versionsabhängige Differenz wird ausdrücklich nicht mit der ursprünglichen Restaktivität verwechselt. Vollständig rekonstruierter float64-F-Ein-Schritt-RMS: {fmt(a['reconstruction64_seeded_step_RMS'])}; tatsächliche Änderung 9999→10000: {fmt(a['reconstruction64_seeded_change9999_10000_RMS'])}. `late_checkpoint_drift.tsv` vergleicht 512,1024,4096,8192,9999 mit 10.000 für alle 64 beiden Zweige. Diese numerische Stationarität ist kein Attraktorbeweis.

## 4. Experiment C: verzögertes Seeden und Fragen 3–4

**epistemic_status: observation**

Erfolg ist eine exakte vollständige 576-Zell-Maske. „Bestätigung“ bezeichnet den Abschluss von 16 aufeinanderfolgenden korrekten Masken; der erste dieser 16 Schritte liegt 15 Updates davor. Ununterbrochene Persistenz wird ab Bestätigung bis zum individuellen tatsächlichen Horizont geprüft. Keine Bildung = rechtszensiert. Wilson-95%-Intervalle gelten für unabhängige verrauschte Anfangshintergründe; homogene deterministische Kontrollen erhalten kein solches Intervall. Ein Wilson-Intervall ist keine Garantie für beliebige Gewebe-/Markerzustände.

| Kohorte | Erfolg bis 1024 | Wilson 95% | erste richtige Maske (beobachtet) | bestätigt | am eigenen Ende richtig | tatsächliche τ-Horizonte |
|---|---|---|---|---|---|---|
{chr(10).join(tables)}

Die Tabellen mischen lange Erfolge nicht in die Spalte „bis 1024“. Erste spätere Bildungen werden in den tatsächlichen Ergebnissen ausgewiesen. Bei Mischhorizonten sind die n=64 Ergebnisse bis 1024 vollständig; nur der vorab bestimmte Teil hat danach Beobachtungen. Alle späteren Erfolgszähler und IDs stehen in NPZ/JSON/TSV, kein nachträglicher Ersatz von Nichtbildnern.

**Frage 3:** Standardseed im späten Gewebe T=512: {cohorts['age512_add_f32']['successes_by1024']}/64, T=10.000: {cohorts['age10000_add_f32']['successes_by1024']}/64. Genau uniformes empirisches h*, additiv: float32 {cohorts['uniform_empirical_add_f32']['successes_by1024']}/1, float64 {cohorts['uniform_empirical_add_f64']['successes_by1024']}/1; verfeinerte Root-Kontrolle additiv: {cohorts.get('uniform_root_add_f64',{}).get('successes_by1024','nicht vorhanden')}/1.

**Frage 4:** Später Ersatz bei T=512: {cohorts['age512_replace_f32']['successes_by1024']}/64, bei T=10.000: {cohorts['age10000_replace_f32']['successes_by1024']}/64. Dosisarm ausgelöst: {s['conditions']['dose_triggered']}; Rauscharm ausgelöst: {s['conditions']['noise_triggered']}. Alle ausgelösten Ergebnisse stehen in obiger Tabelle. Dosen 0,5/1/2/3/4 pro erstem Viererkanal, Standarddosis 2 aus IDs 0…7 wiederverwendet. Rauschen σ=0,01/0,05 verteilt auf alle 16 Komponenten/Zellen direkt vor dem Standardpuls; gepaarte identische Rauscharrays und ungesäte Rauschkontrollen, feste Seeds 340000/340001. Dies ist eine kleine explorative Kontrolle, kein großer Sweep und kein Nachweis universeller Kompetenz/Inkompetenz.

![Verzögerte Bildung](05_delayed_seeding_competence.png)

Die Ersatzmanipulation ist nicht biologisch gleichbedeutend mit dem additiven Marker. Sie verändert den ganzen Seedvektor statt nur vier Komponenten. Der additive Puls kann vor dem ersten Update aus dem modelltypischen Bereich [−4,4] herausführen; es wurde entsprechend Auftrag **nicht** geclippt. Außerhalb des Intervalls heißt hier außerhalb der durch einen Update-tanh beschränkten Zustandswerte, kein statistischer Beleg über die gesamte unbekannte Trainingsverteilung.

| späte Kohorte | kompletter Wertebereich direkt nach Puls | Anzahl Komponenten mit abs(h)>4 |
|---|---|---|
{range_rows}

![Repräsentative vollständige Masken](06_representative_masks.png)

Die frühen Karten τ=1,2,4,8,16,32,64,128 vergleichen jede Intervention mit ihrem zeitgleich fortgesetzten ungesäten Feld. Nicht sichtbare Ausbreitung wird über D und ΣD² getrennt von der Binärmaske erfasst. Beim vorab bestimmten Beispiel ID0, T=10.000 additiv, sinkt ΣD² von {fmt(late_data['energy'][0,0])} auf {fmt(late_data['energy'][128,0])} und bei1024 auf {fmt(late_data['energy'][1024,0])}; in float64 liegt sie bei1024 nur noch bei {fmt(late64['energy'][1024,0])}. Zellen über D≥10⁻³ reichen zwischenzeitlich bis Seed-Manhattan-Abstand6 (τ=32), ohne ein F zu erzeugen. Es handelt sich um vorübergehende interne Ausbreitung mit anschließendem Abklingen; der kleine float32-Rest ist kein stabiler großer Organisator. `cohorts/*.npz` speichert die komplette Normzeitreihe und repräsentative Zustände. Eine kleine Restenergie ist von einem erfolgreichen F und von exakt verschwindender Antwort zu unterscheiden. Die ungesäten Fortsetzungen werden über jeden vollständigen Binärzustand kontrolliert.

![Frühe Ausbreitung](07_early_intervention_spread.png)

## 5. Mikroskopische Endzustände und Frage 5

**epistemic_status: observation**

{compare}

**Antwort auf Frage 5:** Für das erfolgreiche frühe Verzögern auf T=1 sind die inneren Felder **nicht in allen Fällen innerhalb numerischer Präzision ununterscheidbar**. Bei τ=1024 liegen {int((t1>1e-5).sum())}/64 RMS-Abstände über10⁻⁵; das obere Niveau von etwa0,013 liegt deutlich über dem float32/float64-Vergleich des gewöhnlichen F (~3,2·10⁻⁷). Beide Masken bleiben korrekt. Der ausgehende Ein-Schritt-RMS der T=1-Endfelder beträgt {fmt(t1data['residual_component_RMS'][1].min())}…{fmt(t1data['residual_component_RMS'][1].max())}. Diese endlichen Zustände werden daher nicht vorschnell als verschiedene stationäre Attraktoren klassifiziert; T=1 wurde entsprechend Auftrag nur bis1024 beobachtet.

![Innere Felder bei gleicher F-Maske](09_delayed_F_microscopic_comparison.png)

Für die eigentlichen späten T=512/10.000-Protokolle wurden insgesamt {late_success} Erfolge bis 1024 in vier float32-Kohorten gezählt. Wenn kein verspätetes F vorliegt, ist mikroskopische Gleichheit zweier erfolgreicher F-Zustände dort **nicht prüfbar**, statt als Übereinstimmung oder neuer Attraktor ausgegeben zu werden. `mature_field_comparisons.tsv` enthält auch fehlgeschlagene Zweige, explizit mit `exact_F=False`: deren Abstand zum gewöhnlichen F ist kein Vergleich gleicher Phänotypen.

Alle Vergleiche erfolgen bei gleichem post-seeding τ=1024 oder 10.000 mit dem gewöhnlichen F derselben ID und Präzision. Komponenten-RMS, maximale/ mittlere Zell-L2-Abstände, maximale Logitdifferenz und korrekte Readoutmarge bleiben getrennt. Die ersten acht späten Protokolle werden vollständig mit in float64 gereiftem Hintergrund wiederholt; ihre Beobachtungen stehen als eigene Kohorten da. Endliche mikroskopische Differenzen allein sind kein Nachweis verschiedener Attraktoren.

![Präzision und bedingte Kontrollen](08_precision_and_conditional_controls.png)

## 6. Verifikation, Grenzen und Reproduktion

**epistemic_status: observation**

`verification.json`: bestanden={v['passed']}. T=0 stimmt mit Task33 bitweise überein: alle 64 vollständigen Masken bis 1024, sämtliche Zustände bei 1024 und die ersten acht gespeicherten frühen Felder. Alle Interventionen sind lokal exakt wie spezifiziert. Nullpuls-Kontrollen stimmen mit ungesäter Fortsetzung überein. Periodische Manhattan-Abstände wurden unabhängig per Mehrquellen-Breitensuche und euklidische Abstände über übersetzte Toruskopien geprüft. Readoutprojektion, Originalcheckpoint, Startarrays, Endfelder und alle gespeicherten vollständigen Masken sind geprüft; {v['paired_timepoints_checked']} gepaarte Einzelzeitpunkte = {v['binary_masks_checked']} Binärmasken, {v['raw_files_checked']} SHA-gebundene NPZ-Dateien. Darin enthalten sind die beiden bereits vor Ende des Interventionslaufs ausgewerteten Geometrie-/Lokalisierungsdateien aus den unveränderten Task33-Endpunkten; sie wurden zusammen mit den Primärdateien gehasht. Auch die ursprünglichen späten float32-Einzelschritte und die letzten float64-Schritte sind bitweise kontrolliert. Keine nichtendlichen archivierten Werte oder wissenschaftlichen Ausführungsfehler. Frühere Tasks 20–33: **{v['previous_manifest_entries']} unveränderte Manifest-Einträge**.

Alle 64 vorgesehenen Hintergründe und ersten acht Präzisionsfälle sind vorhanden. Bedingungen und tatsächliche Horizonte werden explizit aufgeführt, einschließlich nicht ausgelöster Zusatzarme. Dichte Langzeitfelder jedes Zweigs wurden vermieden; vollständige Masken/Fehler und Normzeitreihen, alle Starts und Endpunkte sowie die ersten acht repräsentativen 16D-Felder sind gespeichert. Python-Einrückung: zwei Leerzeichen. `environment.json` und `analysis_environment.json` dokumentieren die tatsächlich verwendeten Umgebungen.

Ein anfänglicher reiner Grafikaufruf verwendete eine von der älteren lokalen Matplotlib-Version nicht unterstützte Layout-Option; diese wurde korrigiert. Die getrennte frühe Kartenaufbereitung wurde ergänzt, bevor die abschließende Gesamtgrafik lief. Davon waren keine Simulationen oder Rohdaten betroffen. Eine vorübergehend unterbrochene SSH-Abfrage erforderte keinen Neustart: der persistente tmux-Lauf wurde vollständig abgeschlossen. Neun Abbildungen wurden nach dem Rendern visuell geprüft.

**epistemic_status: inference / uncertainty**

Die ursprüngliche gemeinsame Relaxation und der später beruhigte weiße Hintergrund sind verschiedene Bedingungen für denselben Puls. Ein eventuelles Scheitern im späten Hintergrund ist protokollspezifisch; Ersatz, Dosis und erneuerte Fluktuationen grenzen dies ein. Erfolgreiches T=1-Seeden zeigt allein noch keine Unabhängigkeit vom ursprünglichen Transienten; T=1 ist noch frühes aktives Gewebe. Weder Alterung noch eine Phasengrenze werden aus dem diskreten Altersraster behauptet. Endliche Torusgröße und der Präzisionsboden begrenzen Fernschwanz- und Fixpunktaussagen.

**epistemic_status: speculation**

Ein lokal organisiertes F auf weißem Gewebe kann als endliche stationär wirkende morphogenetische Anregung beschrieben werden. Eine mathematische Lösungsklasse, ein universelles Nukleationsgesetz oder ein absoluter Kompetenzverlust wären weitergehende Hypothesen. Sie wurden hier nicht bewiesen.

Rechen-/Prüfbefehle und Dateiachsen siehe `README.md`. Vollständige lokale Bereitstellung und Serverkopie unter `/home/claus/projects/SymmetricMorpho/34_Localized_Excitations_and_Background_Competence`; beide durch `manifest.sha256` gesichert. Nach Task34 Stopp; keine Seedentfernung und keine automatischen Folgeexperimente.
'''
  (ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
  readme='''# Task34 — Daten und Reproduktion

`Task34.md` ist die unveränderte Aufgabenbeschreibung. Ergebnisinterpretation: `ERGEBNISSE.md`; `summary.json` maschinenlesbar. Kein Training. Unverändertes Task20-F-R1; Originalquellen und Task33 bleiben unangetastet.

## Ablauf und Befehle

`prepare.py` wurde einmal vor neuen Ergebnissen ausgeführt. Der Plan bindet Task33-Hashes, Quellen, erste acht Präzisions-IDs, Schwellen, Fitregeln, zusätzliche Bedingungen und Beobachtungshorizonte. Der wissenschaftliche Lauf ist durch `RUN_STARTED.json` gegen unbeabsichtigten Neustart geschützt.

Server, persistent in tmux `localized34`:

```sh
cd /home/claus/projects/SymmetricMorpho/34_Localized_Excitations_and_Background_Competence
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/claus/projects/Morphogenesis/.venv/bin/python -u experiment.py > experiment.log 2>&1
# Unabhängiger Audit nach Bereitstellung der abgeleiteten Abstandskarten:
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/claus/projects/Morphogenesis/.venv/bin/python verify.py --read-only
```

Nicht im fertigen Archiv erneut ausführen; um eine ausdrücklich gewünschte neue Rekonstruktion durchzuführen, separate neue Ausgabekopie verwenden. Auswertung ohne erneute Simulation, lokal mit NumPy/SciPy/Matplotlib/PyTorch:

```sh
python analysis.py > analysis.log
python figures.py
python report.py
python manifest.py --check
```

Ohne `--read-only` schreibt die Verifikation `verification.json`. `manifest.py` ohne Flag erstellt die Prüfsummen erst nach vollständigem Abschluss. Die Prüfung auf dem Server verwendet dessen dokumentierte Torch-Version für bitweise Vergleiche. Geräte-/Versionswechsel garantieren keine Bitidentität. Die verwendeten Auswertungs-Versionen stehen in `analysis_environment.json`.

## Koordinaten und Einheiten

Arrayachsen row,col,channel; Seed bei row0,col0, u=col mod24, v=−row mod24. Karten werden um zwölf Zeilen/Spalten verschoben, ausschließlich zur Darstellung. Der 24×24-Torus wird nicht geöffnet oder beschnitten. Ziel genau20 schwarze Zellen, Seed weiß. θ überall0°. Primärabstand zum F = Minimum periodischer Manhattan-Distanzen zu den festen20 schwarzen Zielzellen; F-euklidisch und Seed-Manhattan separat. „Remote“ hier dF≥4 oder ≥8, „adjacent“ dF=1.

D = 16D-Zell-L2, Readoutänderung in Logit-Einheiten, ΣD² in Zustand². Komponenten-RMS = Gesamt-L2/96 bei576×16 Komponenten. Projektion auf normiertes w: ||Δh||²=(Δh·û)²+||Δhorth||². τ=0 nach einmaligem Puls, T=Gewebealter vor Puls, t=absolute ursprüngliche Reifezeit. F-Erfolg = gesamte576-Pixel-Maske korrekt. Bestätigungszeit = Abschluss16 korrekter Masken, keine Verschiebung um16 statt15.

## Primäre Arrays

- `reference.npz`: hstar/root `(16,)`, seedless_endpoint/seeded_endpoint/bg_next64 `(64,24,24,16)`, target `(24,24)`, uniformer hstar-Schrittrest. Endpunkte aus Task33 bei10000 unverändert übernommen; bg_next64 ist ein einzelner float64-Schritt ab float32-Endzustand.
- `reconstruction64.npz`: `h_t` `(2,8,24,24,16)` bei0,1,2,4,8,16,32,64,128,256,512,1024,9999,10000; Zweig0=NO_SEED, Zweig1=gewöhnlich SEED. `next10000` gleicher Shape. Vollständige Rekonstruktion von identischen promovierten Task33-Anfangsarrays.
- `cohorts/NAME.npz`: n unabhängig verrauschte Hintergründe oder explizit deterministische homogene Kontrollen; IDs original Task33. `h_start`, `h_1024`, `h_final` `(2,n,24,24,16)`; Zweig0=zeitgleich fortgesetzte ungesäte Kontrolle, Zweig1=Intervention. `h_start` unmittelbar nach Puls. `h_final` bezieht sich auf individuellen `horizon` `(n,)`, nicht immer dasselbe τ.
- `packed_masks` `(M+1,2,n,72)`, `np.unpackbits(...,axis=-1).reshape(M+1,2,n,24,24)`, Standard-Bitorder big; gesamte576-Zellmaske in jedem Update. M=1024 oder10000. **Nur0…horizon[i] gültig**. Danach sind Paddingmasken0 und Fehler/Counts−1, Margen/Energie NaN; niemals als beobachtetes Weiß interpretieren.
- `errors`,`false_positive`,`false_negative`,`control_black`,`min_correct_margin`,`energy` `(M+1,n)`; Fehler beziehen sich nur auf Interventionszweig und das F, Kontrollcount auf schwarzen ungesäten Zustand. `min_correct_margin` Minimum über alle576 Zielzeichen-Logits; energy=ΣD² gegenüber gepaarter Kontrolle.
- `first_correct`,`confirmation`,`first_black` `(n,)`: −1 bedeutet durch eigenen Horizont nicht beobachtet. `first_black_rc` `(n,2)` lexikografisch erste schwarze Zelle zum ersten schwarzen Zeitpunkt, nicht behauptet einzige schwarze Zelle. `uninterrupted` `(n,)` ist die bedingte Aussage „kein Fehler ab Bestätigung“; ohne Bestätigung technisch True, im Ergebnistableau ausdrücklich undefiniert/leer. `residual_component_RMS` `(2,n)` aus ausgehendem Einzelschritt am individuellen Endpunkt.
- `early_h` `(12,2,min(8,n),24,24,16)`, Zeiten `early_times` =0,1,2,4,8,16,32,64,128,256,512,1024. Vollpräzise16D, keine PCA. Zu den ersten acht IDs je Kohorte, keine Auswahl nach Ergebnis.
- `noise_arrays.npz`, wenn ausgelöst: unabhängige zero-mean-distribution Gaussian-Arrays `(8,24,24,16)` fürσ=.01/.05, Seeds340000/340001. Empirische Stichprobenmittel werden nicht künstlich abgezogen. Identische Arrays in gepaarten Seed-/No-Seed-Kontrollen. Dosis2 wird nicht erneut berechnet, sondern aus primärer Kohorte IDs0…7 wiederverwendet.

## Abgeleitete Tabellen

- `geometry.npz`: drei eindeutig benannte periodische Abstandskarten und Zielmaske.
- `localization_maps.npz`: D/dl/orth, jeweils `(64,24,24)` für float32 oder `(8,24,24)` float64, gepaarte bzw. gemeinsame empirische hstar-Referenz. dl=w·Δh, nicht erneut gerundete Differenz zweierfloat32 Logits.
- `per_cell_localization.tsv`: alle Zellen, IDs, Präzision/Referenz, drei Abstände, D, signiertes dl und orthogonale Norm.
- `spatial_profiles.tsv`: pro unabhängiger ID und Schale Anzahl, Mittel, Median, q10/q90 über Zellen. Keine Zellen als unabhängige Stichproben.
- `remote_distances.tsv`: min/Median/Mittel/q90/max der entfernten weißen Zellen pro Lauf, zusätzlich Bezug zur verfeinerten Nullstelle.
- `energy_localization.tsv`, `white_thresholds.tsv`: run-level Mittel/SD und Bootstrap95-Intervalle, Schwellen .1/.01/.001/1e-6, Zählernenner je Region explizit.
- `decay_fits.tsv`: vollständige Sensitivitätsmatrix, mindestens5 nutzbare verschiedene Distanzen, ausgeschlossene Abstände immer benannt. Alle Modelle gleiche Schalen und Log-Fehlerskala. `decay_primary.json` enthält punktweise Residuen/Vorhersagen; `decay_uncertainty.json` run-level Variabilität und Bootstrap. Keine Konfidenzintervalle aus fälschlich unabhängigen Zellen.
- `directional_profiles.tsv`: vier seedbezogene Strahlen, Abstände0…11, Lage zum tatsächlichen F sowie Laufmittel/SD/min/max.
- `early_spread.tsv`: erste acht vorab bestimmte IDs, tatsächliche D-Energie, maximale Zellnorm und Distanz/Anzahl von Zellen über D≥10⁻³ je gespeichertem frühen Zeitpunkt. `cohort_timeseries.tsv`: gemeinsame ausgewählte Zeitpunkte mit tatsächlichem Nenner, Hamming/FP/FN/Marge und Normenergie; vollständige Zeitreihen bleiben in NPZ.
- `per_run_outcomes.tsv`: vollständige Erfolge/Zensierung/Bestätigung/Persistenz/Horizonte/Fehler/FP/FN/Margen/erste schwarze Zelle/Restaktivität.
- `mature_field_comparisons.tsv`: bei gleichem τ und gleicher ID/Präzision Abstand zum gewöhnlichen Task33-F bzw. dessen vollständiger float64-Rekonstruktion. Erfolg separat markiert; fehlgeschlagene Zustände nicht als zweites F interpretieren.
- `late_checkpoint_drift.tsv`: Komponenten-RMS von archivierten Task33-Spätcheckpoints zu 10000, beide Zweige und alle 64 IDs.
- `cohort_records.json`, `conditions.json`, `run.json`, `verification.json`: tatsächliche Arme, Auswahlregeln, Horizonte, Hashbindung und Kontrollen. `plan.json` ist der vorher festgelegte Plan.

## Grenzen

Uniforme additive Kontrollen deterministisch n=1, uniforme Ersatzkontrollen acht Seedvektoren ohne unabhängige Gewebe. Wilsonintervalle nur für die unabhängigen verrauschten Hintergründe. Die acht float64-Fälle sind Präzisionskontrollen derselben IDs, keine zusätzlichen unabhängigen Replikate. Numerische Stagnation ist kein Fixpunktbeweis; uniforme Nullstelle kein Globalstabilitätsbeweis; Exponentialfit kein unendlich lokalisierter Attraktor. Keine Folgeexperimente nach Task34.
'''
  (ROOT/'README.md').write_text(readme,encoding='utf-8')


if __name__=='__main__':
  main()
