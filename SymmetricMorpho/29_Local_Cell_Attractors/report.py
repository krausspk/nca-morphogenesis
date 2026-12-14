"""Render the German report directly from the saved numerical summaries."""
import json
import numpy as np
from prepare import ROOT,CHECKPOINT,BASIS,RAW

def main():
  s=json.loads((ROOT/'summary.json').read_text());run=json.loads((ROOT/'run.json').read_text())
  v=json.loads((ROOT/'verification.json').read_text());plan=json.loads((ROOT/'plan.json').read_text())
  m=np.load(ROOT/'metrics.npz');d=np.load(ROOT/'directions.npz')
  text=f'''# Task29: Lokale 16D-Dynamik bei eingefrorenen Nachbarn

Bei **848 von 1152 Pulstests (73,6 %)** wird der Abstand zur frei weiterlaufenden Kontrolle im gesamten Fenster τ=49…64 auf unter ein Prozent des Anfangsabstands reduziert. Dieser Anteil beschreibt die festgelegten Testfälle, keine 1152 unabhängigen Organismen. Je Ort, Richtung, Dosis und Vorzeichen wurden dieselben acht Organismen untersucht.

Die lokale Rückkehr ist deutlich ortsabhängig. A, C, E, F, G, H und J synchronisieren in jeder der zwölf Pulsbedingungen bei allen acht Organismen. Am schwarzen Stamm-Balken-Schnittpunkt **D synchronisiert kein Test**. Der Zustand der Kontrolle bewegt sich dort ebenfalls deutlich weiter. Ein universeller lokaler 16D-Fixpunktmechanismus an allen zwölf Orten wird damit im untersuchten Fenster nicht gestützt.

Alle **1152 Pulse und alle 96 Kontrollen besitzen bei τ=64 den richtigen binären Zielreadout**. In **257 Pulstests (22,3 %)** stimmt der Readout mit der Kontrolle überein, obwohl R(64) ≥ 0,01 bleibt. Alle weißen Zielzellen gehören ebenso wie die schwarzen zum vollständigen F-Muster.

## Versuchsaufbau und unveränderte Quellen

Originales F-R1 aus Task20, Update 2500, Variante B; keine Änderung an Architektur, Regeln, Gewichten oder Winkeln. Die acht vorab bestimmten Task25-Organismen 24…31 werden bei globalem t=48 entnommen. Alle 32 Task25-Endmasken und speziell alle acht Testmasken sind zu diesem Zeitpunkt exakt das vollständige F. Die gespeicherten Vollgitter sind bereits seedrelativ; es erfolgt keine zusätzliche Verschiebung oder Rotation.

| Quelle | SHA-256 |
|---|---|
| Task20 `runs/R1/best.pt` | `{CHECKPOINT}` |
| Task25 `raw_full.npz` | `{RAW}` |
| Task25 `pca_basis.npz` | `{BASIS}` |

Abweichung der Quelldateibeschreibung in Task29: `raw_full.npz` enthält keine eigene θ-Zeitreihe. θ=0 und eingefrorene Orientierungen werden durch den ursprünglichen Task25-Audit und Simulationsnachweis der Variante B belegt. Der lokale Versuch speichert θ explizit als Null und kontrolliert es bitweise.

Aus jedem ursprünglichen 3×3-Block bleiben alle acht Nachbarn unverändert gespeichert. Nur N/S/E/W gehen in die Originalregel ein, mit Nord = row−1. Die zentrale Zelle und ihre Kontrolle entwickeln sich frei über τ=0…64. Keine erneuten Pulse, kein Zurückkopieren des Anfangszustands. Der Mittelpunktseintrag des gespeicherten Patches wird nie als Eingang anstelle des freien Zentrums verwendet.

Es gibt genau **96 Kontrollen plus 1152 Pulse = 1248 lokale Zeitreihen**. Die Kontrolle wird je Organismus/Ort nur einmal berechnet und für zwölf Paarvergleiche wiederverwendet. Der ausdrücklich geforderte Abgleich verwendet einen einzelnen Original-Vollgitterschritt für die acht vorhandenen t=48-Gitter, keinen vollständigen Morphogenese-Rollout. Die ergänzenden 192 Autograd-Jacobians betreffen ausschließlich die gespeicherten Kontrollzustände bei τ=0 und 64; die Auswertung von F_N(h_control(64)) dient dem Punktresiduum und verlängert keine Zeitreihe.

Die Dosen sind ε=0,10 und 0,40, jeweils ±. P=w/||w||; O2 ist der normierte readout-orthogonale Anteil des unveränderten PC2; OR ist einmalig mit `default_rng(290029)` erzeugt, orthogonal projiziert und normiert. Alle Orte und Organismen erhalten dieselben Richtungen. ||w||={np.linalg.norm(d['w']):.8f}; O2-Projektionsnorm={plan['O2_projection_norm']:.8f}. Die ursprüngliche PC2-Richtung hat den vorzeichenabhängigen Winkel {plan['original_PC2_signed_angle_to_w']:.4f}° zu w. O2 wird hier als Interventionsrichtung verwendet, nicht als nachgewiesener dynamischer Eigenmodus.

![Lokales Schema](01_local_schema.png)

## A — Synchronisation unterschiedlicher 16D-Startzustände

Primär gilt d_pair(τ)=||h_pulse(τ)−h_control(τ)||₂ und R(τ)=d_pair(τ)/d_pair(0), mit der **tatsächlich angewandten float32-Pulsnorm** im Nenner. Starke Synchronisation verlangt strikt R<0,01 an **jedem** Zeitpunkt 49…64. Ein kleiner Endwert allein genügt nicht. Kontrolle und Puls müssen dabei nicht zum ursprünglichen h*(48) zurückkehren.

In den folgenden Tabellen ist jeder Eintrag die Anzahl synchronisierender Organismen **von acht**. Positive und negative Pulse werden einzeln ausgewertet; keine signierte Mittelung. Schwarz/weiß ist der Zielreadout im vollständigen F-Muster. u zeigt nach rechts, v nach oben; (row,col)=(-v,u) mod 24.
'''
  for offset,dose in [(0,'0,10'),(6,'0,40')]:
    text+=f'\n### Dosis ε={dose}\n\n| Ort (u,v), Ziel | P+ | P− | O2+ | O2− | OR+ | OR− |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for p,row in zip(plan['positions'],s['sites']):
      text+=f"| {p['name']} ({p['u']:+d},{p['v']:+d}), "+('schwarz' if p['black_target'] else 'weiß')+' | '+' | '.join(str(x)+'/8' for x in row['sync_counts'][offset:offset+6])+' |\n'
  text+='''
Bei B verfehlt genau ein Organismus im OR+-Test mit ε=0,40 das gesamte Zeitfensterkriterium, obwohl alle B-Endwerte unter 0,01 liegen. Bei I synchronisieren die P-Pulse, die orthogonalen Pulse dagegen nicht im gesamten Fenster. K zeigt nur bei O2− und ε=0,40 fünf synchronisierende Organismen. L reagiert richtungs- und teilweise vorzeichenabhängig. Diese Beschreibungen verwenden alle festgelegten Bedingungen ohne nachträgliche Auswahl.

Die vorab bestimmte Kurvenabbildung zeigt ε=0,40, alle drei Richtungen und beide Vorzeichen, an allen zwölf Orten. Bänder sind Mittel ± Stichproben-SD über acht Organismen, keine Konfidenzintervalle. Für die logarithmische Darstellung werden Linien und Bandgrenzen unter 10⁻⁸ nur grafisch auf 10⁻⁸ gesetzt; die Berechnungen verwenden unveränderte Werte einschließlich Null.

![Paarkurven aller zwölf Orte](02_paired_curves.png)

![Alle Bedingungen: Endabstand und Synchronisation](03_condition_matrix.png)

`organism_results.tsv` berichtet für jeden der 1152 Pulstests R(64), Rmin/Rmax, Zeitpunkt des Maximums, nichtmonotone Verläufe, Drift, ΔLogits und Readouts. `aggregate_results.tsv` enthält alle 144 Ort×Bedingung-Gruppen separat mit n=8, Mittel, SD, Median und Spannweite. `time_summary.tsv` enthält deren vollständige Zeitverläufe mit Organismusstreuung.
'''
  text+=f'''
R(64) reicht über alle Einzeltests von {s['R64_range'][0]:.3g} bis {s['R64_range'][1]:.6f}; der größte Wert über alle Zeitpunkte ist {s['Rmax']:.6f}. **{s['nonmonotone_total']} Tests** zeigen mindestens einen R-Anstieg >10⁻⁵ (96 an D, 43 an F). Das ist ein festgelegter numerischer Deskriptor, kein Test auf Oszillation. Besonders die OR-Pulse an D behalten große Unterschiede; kein D-Endwert liegt unter 0,01. Eine feste, nur langsam abklingende Differenz und ein dauerhafter Attraktionsverlust sind mit dem begrenzten Horizont nicht abschließend unterscheidbar.

## B — Kontrollbewegung, Stationarität und Jacobian

Unter statischen Nachbarn ist h*(48) im Allgemeinen kein Fixpunkt. Folgende Werte beziehen sich auf die **Kontrolle**. Die Schrittnorm ist ||h_control(τ+1)−h_control(τ)||₂, im späten Fenster τ=48…63. „Nahe stationär“ bedeutet vorab festgelegt: maximale Schrittnorm dieses Fensters <10⁻⁵. Das ist eine numerische Beschreibung, kein exakter Fixpunktbeweis.

| Ort | mittlere Drift zu h*(48) bei 64 | mittlere späte Schrittnorm | größte späte Schrittnorm | nahe stationär /8 | mittleres ρ(J64) | mittleres σmax(J64) |
|---|---:|---:|---:|---:|---:|---:|
'''
  for row in s['sites']:
    text+='| '+row['site']+' | '+' | '.join(f"{row[k]:.5g}" for k in ('control_drift64_mean','tail_step_mean','tail_step_max'))+f" | {row['near_stationary_count']}/8 | {row['rho64_mean']:.5f} | {row['sigma64_mean']:.5f} |\n"
  text+=f'''
**32/96 Kontrollen**, sämtliche an C, E, G und J, erfüllen das Kriterium numerischer Näherungsstationarität. Dort sind die Punktresiduen bei 64 höchstens {m['residual'][:,[2,4,6,9],1].max():.3g} und sämtliche ρ(J64)<1. Das ist mit lokaler Attraktion zu einem stationären Zustand vereinbar. Die ursprünglichen h*(48) unterscheiden sich dennoch von den späteren Kontrollzuständen.

An D liegt die mittlere späte Schrittnorm bei 0,0269 und die mittlere Drift bei 3,1803. Dort ist die Dynamik bis 64 klar nicht stationär. F zeigt starke Synchronisation bei gleichzeitig noch erkennbarer Kontrollbewegung: Annäherung zweier Trajektorien ist somit nicht gleich Rückkehr zu einem bereits erreichten Fixpunkt. Auch A, B, H, I, K und L erfüllen das strenge Stationaritätskriterium nicht. Ein periodischer Attraktor wird aus diesen 64 Schritten und den Schrittnormen nicht nachgewiesen; beobachtet sind weiterbewegte bzw. abklingende Trajektorien.

Bei τ=0 liegen die Spektralradien zwischen {m['rho'][:,:,0].min():.6f} und {m['rho'][:,:,0].max():.6f}, bei τ=64 zwischen {s['rho64_range'][0]:.6f} und {s['rho64_range'][1]:.6f}. Die größte Singularzahl bei 64 liegt zwischen {s['sigma64_range'][0]:.6f} und {s['sigma64_range'][1]:.6f}. **89/96** Endzustände haben ρ<1; **17 davon zugleich σmax>1**. Das betrifft F (8), I (8) und einen Organismus an D. Damit ist transiente Verstärkung trotz Eigenwerten innerhalb des Einheitskreises möglich. Die finite Pulsdynamik ist zusätzlich nichtlinear und ihre Tangentenabbildung verändert sich entlang der Trajektorie; einzelne Endpunkt-Jacobians ersetzen kein Produkt der zeitabhängigen Tangentenabbildungen.

Keiner der 192 Jacobian-Punkte liegt nach dem festgelegten Preaktivierungskriterium innerhalb 10⁻⁶ einer ReLU-Knickstelle. Die lokalen Eigenwerte wurden über den exakten Autograd-Input-Jacobian und eine unabhängige analytische Ableitung geprüft. Ein mathematischer Fixpunkt wurde weder gelöst noch dessen exakte Existenz bewiesen. **ρ<1 an einer noch driftenden Kontrolle ist kein asymptotischer Stabilitätsnachweis.** Einzelne float32-Nullschritte und bitgleiche Zustände sind auflösungsabhängig; die separat und mit anderer Batchform berechneten Punktresiduen können im Rundungsbereich von den gespeicherten Schrittnormen abweichen.

## C — Identischer Readout bei verschiedenem verborgenem Zustand

Alle 1152 Pulspaare haben bei 64 denselben binären Readout wie ihre Kontrolle und den richtigen Zielstatus. In **257/1152** Paaren liegt R(64) jedoch noch bei mindestens 0,01: D 96, I 43, K 86, L 32. Selbst wenn bereits jede nicht exakt verschwindende float32-Differenz gezählt wird, sind es {s['same_binary_any_h_difference_total']}/1152; diese zweite Zählung umfasst allerdings auch Rundungsreste. Der Schwellenwert R≥0,01 ist die aussagekräftigere vorab fixierte Beschreibung verbleibender Unterschiede.

Der sofortige Readout-Test passt zur Konstruktion: größtes |ΔLogit(0)| bei O2/OR = {run['max_O_immediate_abs']:.8g}; größter Fehler gegenüber ±ε||w|| bei P = {run['max_P_immediate_error']:.8g}. Beide bleiben unter der vorab bestimmten Toleranz 10⁻⁵. Orthogonalität gilt unmittelbar für den linearen Readout, nicht notwendigerweise nach weiteren nichtlinearen Updates. Alle zeitabhängigen ΔLogits, beide binären Readouts und die Abstände zum ursprünglichen h*(48) bleiben in den vollständigen Daten erhalten.

![Kontrolldrift, Jacobian und verborgene Restunterschiede](04_drift_jacobian_readout.png)

## D — Bedeutung für die Stabilität des vollständigen F

Die Befunde stützen lokale Synchronisation an vielen Orten, aber keinen einheitlichen, innerhalb von 64 Schritten erreichten lokalen 16D-Attraktor an allen Orten. Gerade an D kann der korrekte schwarze Readout erhalten bleiben, während unterschiedliche verborgene Zustände bestehen und die Kontrolle weiterläuft. Auch weiße Zielpositionen I, K und L unterscheiden sich richtungsabhängig von den stark synchronisierenden weißen Positionen G, H und J.

Die aus früheren Aufgaben bekannte Stabilität des vollständigen F bei zugleich fehlender starker lokaler Synchronisation ist **mit einer kollektiven Stabilisierung vereinbar, aber kein Beweis dafür**. Das Einfrieren aller Nachbarn ändert das dynamische System: Im vollständigen NCA können Nachbarn reagieren und Rückkopplung vermitteln. Ebenso möglich ist eine langsamere lokale Konvergenz als das festgelegte Beobachtungsfenster oder eine stabile binäre Ausgabe über mehrere verborgene Zustände. Es wurde kein neuer Vollgitter-Regenerationsversuch durchgeführt.

## Audit und Abschluss

Der Plan wurde vor dem einzigen Versuch gespeichert. Keine adaptive Erweiterung von Orten, Dosen, Horizont oder Kohorte; kein Training, kein PCA-Neufit. Ausführung auf dem Research-PC, CPU mit zwei PyTorch-Threads, {run['elapsed_seconds']:.3f} Sekunden für den eigentlichen Versuch einschließlich Quellenprüfung und Jacobians. Gewichte und Nachbarn wurden bitweise auf Unverändertheit geprüft, Parametergradienten blieben leer, θ blieb Null. Ältere Projektdateien wurden ausschließlich gelesen.

Der erste lokale Schritt stimmt an allen 96 Zentren **exakt (maximaler Fehler 0)** mit dem Original-Vollgitterschritt überein. Die unabhängige NumPy-Prüfung aller **79872 gespeicherten Übergänge** ergibt maximal {v['independent_numpy_transition_max_abs']:.4g} Abweichung; der analytische Jacobian stimmt bis {v['analytic_Jacobian_max_abs']:.4g} mit Autograd überein. Diese Prüfungen werten gespeicherte Eingänge einzeln aus und erzeugen keine weiteren Rollouts. Readouts, Pulse, Quellpatches, Primärmetriken und Tabellen sind verifiziert. Vier Abbildungen wurden visuell geprüft. `manifest.sha256` sichert den abgeschlossenen Lieferumfang; `source_manifest_audit.json` dokumentiert die unveränderten Quellen.

Bei der zusätzlichen Windows/Linux-Prüfung wird die erneute float64-Berechnung der Richtungen mit absoluter Toleranz 2×10⁻¹⁴ und die erneute Berechnung der Distanzmetriken mit atol=10⁻¹³, rtol=10⁻¹² verglichen, weil die Numerikbibliotheken geringfügig unterschiedlich runden. Die gespeicherten Richtungsdateien und Rohdaten bleiben SHA-identisch, ebenso alle binären Synchronisationsentscheidungen. Der erste plattformübergreifende Prüflauf hatte ausschließlich die zu strenge Bitgleichheits-Assertion für erneut berechnete Richtungen beanstandet; kein Versuch wurde wiederholt oder verändert.

Alle Rohdaten, Programme und Prüfdateien befinden sich in diesem Ordner. Task29 endet mit diesem Bericht; keine automatische Folgeaufgabe.
'''
  (ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
  readme=f'''# Task29 — Lieferumfang und Reproduktion

Der abgeschlossene lokale 16D-Test betrifft ausschließlich das originale F-R1 (Task20, Update 2500) und die acht vorab festgelegten Task25-Endzustände. Wissenschaftliche Auswertung: [ERGEBNISSE.md](ERGEBNISSE.md).

## Dateien

- `Task29.txt`: unveränderte Aufgabenbeschreibung; `plan.json`: vor dem Versuch festgelegter Plan; `positions.tsv` und `conditions.tsv`: eindeutige Reihenfolge.
- `directions.npz`: P, O2, OR und unveränderter Readout w/b. Keine neue PCA-Anpassung.
- `local_trajectories.npz`: vollständige lokale 16D-Zustände und Logits; keine Ausdünnung.
- `metrics.npz`: vollständige paarweise Distanzen, R, Drift, Kontrollschritte, ΔLogits, beide binären Readouts und Jacobian-Kennzahlen.
- `organism_results.tsv`: 1152 Einzeltests; `aggregate_results.tsv`: 144 Bedingungen, jeweils n=8; `time_summary.tsv`: 144×65 Zeilen.
- `control_results.tsv`: 96 Kontrollen; `jacobian_results.tsv`: 192 Kontroll-Jacobians; `summary.json`: kompakte Zusammenfassung.
- `01_…png` bis `04_…png`: die vier vorgegebenen Abbildungen.
- `audit.json`, `run.json`, `RUN_STARTED.json`, `experiment.log`: ursprünglicher Serverlauf. `verification.json`: unabhängige Prüfung; `source_manifest_audit.json`: Quellmanifeste; `manifest.sha256`: alle ausgelieferten Dateien außer sich selbst und Python-Caches.

## Array-Konventionen

`h`: (8,12,13,65,16), Achsen Organismus24…31, OrtA…L, Bedingung0…12, τ0…64, Kanal. `logits`: (8,12,13,65). Bedingung0 ist die einmal berechnete Kontrolle. Danach Dosis0,10 und0,40, innerhalb jeder Dosis P+, P−, O2+, O2−, OR+, OR−. `frozen_patches`: (8,12,3,3,16), `initial_centers`: (8,12,16), `actual_impulses`: (8,12,13,16), `theta`: (8,12,13) gleich Null. Die Kontrollpulse sind Null und besitzen keinen definierten R-Wert; `metrics.npz/R` enthält nur die zwölf echten Pulse, Form (8,12,12,65).

`Jacobians`: (8,12,2,16,16), Zeiten0 und64. `Jacobian_fn_values`: (8,12,2,16); bei64 ist dies nur die Punktdiagnostik F_N(h_control64), keine zusätzliche gespeicherte Zeitprobe. `Jacobian_hidden_preactivations`: (8,12,2,64). `control_step`: (8,12,64), Indexτ bezeichnet den Übergang τ→τ+1. `drift`: (8,12,13,65), jeweils Abstand zum ursprünglichen zentralen h*(48). `delta_logit`: (8,12,12,65), immer Puls minus Kontrolle. `binary`: (8,12,13,65), Schwarz genau bei Logit>0. Alle weißen Zielorte sind Teil des vollständigen F-Musters.

Die Originalquelle enthält keine θ-Arraydatei; θ0 wird aus Task25-Variant-B-Audit und dessen Nachweis eingefrorener Winkel übernommen. Die Vollgitter sind bereits seedrelativ. Die Richtungs-, Norm-, Sofortlogit- und lokalen Update-Prüfungen sowie die genauen Toleranzen stehen im Plan und Audit.

## Programme

Alle neuen Python-Dateien verwenden zwei Leerzeichen je Einrückungsstufe. `model.py` ist bytegleich zum Original aus Task20.

1. `prepare.py` erzeugte Plan und Richtungen vor der Ausführung, bricht bei vorhandenem Plan ab.
2. `experiment.py` führte den einzigen Versuch auf CPU mit zwei PyTorch-Threads aus. Es bricht bei vorhandenem `RUN_STARTED.json` ab und darf nicht nochmals gestartet werden. Fehlgeschlagene Assertions schreiben `failure.json` und beenden den Versuch; keine automatische Budgeterweiterung.
3. `analysis.py` berechnet ausschließlich aus gespeicherten Zeitreihen TSV/JSON/NPZ und die vier Figuren; `report.py` erzeugt diesen Text und den Ergebnisbericht aus den gespeicherten Kennzahlen. Keine Simulation.
4. `verify.py --read-only` prüft Quellhashes und alle gespeicherten Übergänge unabhängig in NumPy sowie die Jacobians analytisch. Keine verkettete Ausführung einer neuen Zeitreihe. Ohne Flag wird `verification.json` geschrieben.
5. `source_audit.py --read-only` prüft die vorhandenen SHA-Manifeste von Task20 und25. Ohne Flag schreibt es `source_manifest_audit.json`.
6. `python manifest.py --check` prüft den fertigen Lieferumfang. Nur bei bewusster Neupaketierung `python manifest.py` aufrufen.

Analyse benötigt NumPy und Matplotlib; Verifikation zusätzlich PyTorch zum Lesen der Originalgewichte. Lokal verwendet: Python3.9, NumPy, Matplotlib, PyTorch2.8.0+cpu. Originalversuch: PyTorch{run['torch']} auf dem Research-PC, CPU-only. Grafische Versionsunterschiede betreffen ausschließlich reproduzierte Abbildungen; maßgeblich sind gespeicherte Rohdaten, Tabellen und Manifest. Bei großen BLAS-Threadzahlen kann die NumPy-Verifikation langsam sein; `OPENBLAS_NUM_THREADS=2` und `OMP_NUM_THREADS=2` sind ausreichend.

Serverkopie: `/home/claus/projects/SymmetricMorpho/29_Local_Cell_Attractors`. Persistenter Ausführungsstart erfolgte in tmux-Sitzung `local29`; der Job ist abgeschlossen. Keine GPU benutzt. Quellen aus älteren Aufgaben werden nur gelesen. Nach dem Bericht erfolgt keine Task30.
'''
  (ROOT/'README.md').write_text(readme,encoding='utf-8')

if __name__=='__main__':
  main()
