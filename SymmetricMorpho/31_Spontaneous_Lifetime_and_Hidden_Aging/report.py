# -*- coding: utf-8 -*-
"""Generate German observations, limits and explicit epistemic labels."""
import json
import numpy as np
from prepare import ROOT,EXPECTED

def load(name):
  return json.loads((ROOT/name).read_text(encoding='utf-8'))

def main():
  s=load('summary.json');run=load('run.json');v=load('verification.json');p=load('plan.json');horizons=load('horizons.json')
  h=np.load(ROOT/'hidden_summaries.npz');t=h['t'];activity=h['step_RMS'];drift=h['drift_RMS']
  old=np.load(ROOT/'checkpoints'/'state_0065536.npz')['h'];last=np.load(ROOT/'checkpoints'/'state_0100000.npz')['h']
  source=load('source_manifest_audit.json');entries=sum(item['entries'] for item in source['tasks20_through30'])
  text=f'''# Task31 — Spontane Lebensdauer und verborgene Alterung

**epistemic_status: observation**

Alle **64/64 unabhängigen Initialisierungen** bildeten das vollständige F einschließlich des weißen Hintergrunds und blieben anschließend bis zum globalen Schritt **t=100.000 ohne einen einzigen sichtbaren Fehler**. Es wurden keine Schäden, Pulse oder sonstigen Eingriffe gesetzt.

Die 16D-Zustände verändern sich nach der sichtbaren Formbildung zunächst noch deutlich. Ihre zeitliche Aktivität klingt danach stark ab und liegt spät im Bereich sehr kleiner float32-Änderungen. Ein spontaner phänotypischer Zerfall wurde im beobachteten Fenster nicht gefunden.

**epistemic_status: inference**

Alle 64 Lebenszeiten sind **rechtszensiert**; weder eine unendliche Lebensdauer noch asymptotische Stabilität folgen daraus. Ein medianer Ausfallzeitpunkt ist nicht bestimmbar. Mangels Ausfällen lässt sich auch kein altersabhängiger Anstieg des Ausfallrisikos oder reproduzierbarer Ausfallvorläufer feststellen.

## 1. Originalmodell und exakt reproduzierbare Initialisierung

**epistemic_status: observation**

Verwendet wurde ausschließlich Task20-F-R1, `SteerableNCA('B')`, ausgewähltes Update2500, `runs/R1/best.pt`. SHA-256:

`{EXPECTED}`

Architektur und Gleichungen sind unverändert: 24×24-Torus,16 Kanäle, vier kardinale Nachbarn, MLP64→64→17 mit ReLU, h_next=4·tanh((h+0,2·delta_h)/4), linearer Readout, schwarz genau bei Logit>0. Homogene Orientierung0°; VarianteB gibt θ unverändert zurück. Keine stochastischen Update-Masken, keine Trainingsschritte, keine Gewichtsänderung.

Die originale Funktion `initial(1,'cuda','fixed',rng)` wird je Organismus mit eigenem CUDA-Generator verwendet: Hintergrund 0,05·N(0,1) in allen576×16 Komponenten, zufällige einzelne Seedposition, dort +2 ausschließlich in den ersten vier Kanälen. Die 64 archivierten Datenseeds sind **310000…310063**. `organisms.json` enthält je ID die Datenseed, absolute Seedposition und SHA-256 des absoluten sowie des seedrelativen Anfangsgitters; `seeds.json` archiviert die vollständige Kohorte vor Ausführung.

Das Anfangsgitter wird einmal anhand der ursprünglichen Seedposition in seedrelative Koordinaten gebracht. Zielpose bleibt0°. Ein Original-Vollgitterschritt auf absolutem und auf kanonischem Gitter stimmt nach Rückabbildung **bitgenau** überein. Die Zielmaske enthält20 schwarze und556 weiße Zellen; beide Klassen werden bei jedem Schritt geprüft. Der Seed selbst ist eine weiße Zielzelle. Für die Abbildungen wird der bereits kanonische Torus lediglich zum sichtbaren Zentrum umgebrochen; die numerischen Daten bleiben unverändert.

| Kopierte Originaldatei | SHA-256 |
|---|---|
'''
  for name,digest in p['source_hashes'].items():
    text+=f'| `{name}` | `{digest}` |\n'
  text+='''
## 2. Formationsbedingung, Zeitursprung und Zensierung

**epistemic_status: observation**

Erfolgreiche Formation ist der erste Zeitraum mit **16 aufeinanderfolgenden vollständig korrekten 576-Pixel-Masken**. Anfang und Ende dieses Zeitraums werden getrennt notiert. Der Zeitursprung der Lebensdauer ist das Ende, also der Bestätigungszeitpunkt. Als Ereignis zählt der erste spätere Schritt mit irgendeinem falsch schwarzen **oder** falsch weißen Pixel.

Die Formationszeiträume beginnen bei t=27…29 und enden mit Bestätigung bei t=42…44. Formationsfehlschläge: **0/64**; aus der Lebensdaueranalyse ausgeschlossene ungebildete Organismen: **0**. Jeder einzelne Verlauf, einschließlich Formationszeitraum, Ereignisstatus und Zensierungsalter, steht in `lifetimes.tsv`; es gibt keine Auswahl nach Erfolg und keine unklaren verlorenen Läufe.

| Erreichte globale Grenze | gebildet | spontane Ausfälle seit Bestätigung | intakt / gebildet | ungebildet |
|---:|---:|---:|---:|---:|
'''
  for row in horizons:
    text+=f"| {row['t']} | {row['formed']} | {row['failed']} | {row['intact']}/{row['formed']} | {row['unformed']} |\n"
  text+=f'''
Am Schluss liegen die Zensierungsalter bei **{s['observed_lifetime_range'][0]}…{s['observed_lifetime_range'][1]} Updates nach Bestätigung**, nicht bei exakt100.000 Lebenszeitschritten. Es sind untere beobachtete Lebensdauergrenzen, keine gemessenen Ausfallzeiten. Ein Ausfall nach dem Beobachtungsende bleibt möglich.

![Überleben und Formationszeiten](01_survival_and_formation.png)

## 3. Kaplan–Meier, Heterogenität und Fehlerorte

**epistemic_status: observation**

Die Kaplan–Meier-Schätzung bleibt im gesamten beobachteten Altersbereich bei1, alle64 Organismen werden rechtszensiert. Der Median wird nicht erreicht und als **nicht bestimmbar** (`null`) ausgegeben. Unterschiede zwischen Seeds sind bei Formation und früher versteckter Dynamik messbar; eine Streuung tatsächlicher Lebensdauern kann ohne Ausfälle nicht geschätzt werden. Es wird kein exponentielles oder anderes parametrisches Lebensdauermodell angepasst.

Ohne erste Fehler gibt es keine empirische Verteilung von Fehlerorten oder False-Positive-/False-Negative-Typen. Ebenso sind Persistenz, Reparatur und Ausbreitung nach einem ersten Fehler **nicht anwendbar**, anstatt künstlich als erfolgreiche Reparaturen gezählt zu werden. Der vorbereitete Nachbeobachtungszeitraum wäre64 Schritte lang, an der Endgrenze ausdrücklich verkürzt. Ereignisdateien mussten in diesem Versuch nicht angelegt werden.

![Zielmaske und nicht beobachtete erste Fehler](02_first_error_map.png)

**epistemic_status: inference**

Die bei null Ereignissen formal degenerierten Greenwood-Grenzen von1 dürfen nicht als Sicherheit einer Überlebenswahrscheinlichkeit von100% verstanden werden. Als ergänzende, nachträglich ausgewiesene endliche Stichprobenbeschreibung beträgt die **exakte einseitige95%-Binomial-Untergrenze** für Überleben bis zum gemeinsamen vollständig beobachteten Alter von **{s['common_followup_age']}** Updates:

0,05^(1/64) = **{100*s['zero_event_common_age_one_sided95_lower']:.3f}%**.

Diese Aussage bezieht sich auf die Verteilung der hier verwendeten unabhängigen Initialisierungen mit diesem festen Modell, Gerät und Rechenprotokoll. Sie garantiert weder das Schicksal eines einzelnen Organismus noch Überleben bis zu einer Million Schritte oder für unbegrenzte Zeit. Die unabhängige Stichprobe umfasst64 Organismen, nicht6,4Millionen Organismus-Updates und auch nicht Milliarden Pixelvergleiche.

## 4. Verborgene Dynamik trotz perfekter sichtbarer Form

**epistemic_status: observation**

Die folgenden Auswertungen sind deskriptiv über die gesamte intakte Kohorte. Sie ersetzen keine ausfallbezogene Alterungsanalyse. In den Zeitkurven ist die gemeinsame Achse die Kalenderzeit seit Initialisierung. Der Driftbezug ist je Organismus sein eigener zentral gespeicherter vollständiger Zustand bei Bestätigung. Komponenten-RMS = euklidische Norm / √(16×Zellzahl); Regionen: alle576,20 schwarze und556 weiße Zielzellen.

| Kalenderzeit t | mittleres Komponenten-RMS pro Update, ganzes Gitter | größter individueller Wert | mittlere Drift ab Bestätigung |
|---:|---:|---:|---:|
'''
  for time in [64,256,1000,10000,50000,100000]:
    j=int(np.argmin(abs(t-time)))
    text+=f"| {int(t[j])} | {activity[j,:,0].mean():.6g} | {activity[j,:,0].max():.6g} | {np.nanmean(drift[j,:,0]):.6g} |\n"
  text+=f'''
Bei t=100.000 beträgt die mittlere Drift ab Bestätigung für schwarze Zielzellen **{s['hidden_final_drift_RMS_mean'][1]:.6f}**, für weiße Zielzellen **{s['hidden_final_drift_RMS_mean'][2]:.6f}** Komponenten-RMS. Die frühe innere Umordnung betrifft also auch korrekt weißen Hintergrund. Der Abstand zum frühen gemeinsamen Zeitpunkt t=64 beträgt am Ende über das ganze Gitter je Organismus {s['hidden_from64_final_whole_RMS_range'][0]:.6f}…{s['hidden_from64_final_whole_RMS_range'][1]:.6f} Komponenten-RMS.

Im spät abgetasteten Fenster t≥10.000 ist das größte individuelle Ganzgitter-Schritt-RMS **{activity[t>=10000,:,0].max():.6g}**. Zwischen den gespeicherten Vollzuständen bei65.536 und100.000 ist die größte Änderung einer einzelnen Komponente **{abs(last-old).max():.6g}**; bei {int(np.all(last==old,axis=(1,2,3)).sum())}/64 Organismen sind diese beiden gespeicherten Gitter bitgleich. Solche einzelnen bitgleichen Zeitpunkte beweisen weder Gleichheit aller Zwischenzustände noch einen mathematischen Fixpunkt. Kleine lokale Änderungen um float32-Rundungseinheiten ergeben nach Mittelung über9216 Komponenten RMS-Werte weit unter10⁻⁷; dies bedeutet keine höhere Präzision der Einzelkomponenten.

![Interne Drift, Aktivität und Readout-Margen](03_hidden_dynamics_and_margins.png)

Die korrekte vorzeichenbezogene Logit-Marge ist bei schwarzen Zielpixeln Logit, bei weißen −Logit. Der kleinste Wert über **alle Pixel, alle Organismen und jeden Schritt ab ihrer individuellen Bestätigung** ist **{s['postconfirmation_min_margin']:.6f}**. Am Ende liegen die individuellen Mindestmargen bei {s['final_min_margin_range'][0]:.8f}…{s['final_min_margin_range'][1]:.8f}. Es wird kein allmähliches Erreichen der sichtbaren Fehlerschwelle0 beobachtet. Die Kurve enthält eine frühe Änderung der Margen und ein späteres Plateau; ein Rückgang von einem frühen Maximum ist allein kein Alterungsnachweis. Diese Marge ist in Logit-Einheiten angegeben, kein geometrischer Abstand im16D-Raum.

Die räumliche Übersicht vergleicht t=64 mit dem Ende. Sie umfasst alle korrekt weißen Zellen und zeigt das echte F in seedzentrierter Darstellung; die beiden Margenbilder verwenden dieselbe Farbskala. Da keine zukünftigen Fehlerorte vorhanden sind, wird keine Lokalisation eines vermeintlichen Ausfallvorläufers behauptet.

![Räumliche interne Umlagerung und Margen](04_spatial_hidden_drift.png)

## 5. Bedingte Frühe-/Mittel-/Spätlebensanalyse

**epistemic_status: observation**

Der prospektive Plan verlangt mindestens acht spontane Ausfälle für eine sinnvolle ausfallbezogene Analyse. Beobachtet wurden0. Damit gibt es keine definierbare Mitte oder Spätphase relativ zum ersten Fehler, keine ausfallbezogenen Fall-Kontroll-Paare und keinen Grund, einen gemeinsamen PCA-Vergleich dieser Phasen zu berechnen. **Es wurde keine PCA angepasst.** Die gespeicherten16 frühen postbestätigten Zustände pro Organismus dienen der Nachvollziehbarkeit; die unbenutzten Spätfenster sind ausdrücklich NaN. Es existieren keine ausgeschlossenen „zu kurzlebigen“ Ausfallfälle, sondern gar keine beobachteten Fälle.

**epistemic_status: inference**

Statistisches Altern als altersabhängig steigendes Ausfallrisiko ist mit diesen Daten nicht identifizierbar. Eine fortschreitend schwächere dynamische Stabilität wurde ebenfalls nicht gemessen; es wurden weder Teststörungen noch neue Stabilitätsterme eingeführt. Das deutliche Abklingen interner Aktivität ist mit numerischer Annäherung an einen stationären Bereich vereinbar. Das ist eine begrenzte Interpretation der beobachteten Zustände, kein Nachweis einer asymptotischen Attraktoreigenschaft im kontinuierlichen mathematischen Modell.

**epistemic_status: speculation**

Eine „Flussbett“-Dynamik mit transversaler Anziehung und langsamer Längsbewegung bleibt eine mögliche mechanistische Vorstellung, wird hier aber nicht rekonstruiert oder nachgewiesen. Auch ein sehr später Zerfall jenseits der Beobachtungsgrenze ist nicht ausgeschlossen. Der vorliegende Lauf liefert dafür jedoch keine beobachteten Vorläufer und keinen positiven Altersbefund.

## 6. Rechenaufwand, Stoppentscheidung und Verifikation

**epistemic_status: observation**

Zunächst10.000 Updates, dann aufgrund null Ausfällen wie vorab festgelegt auf100.000 verlängert. Die vorab definierte optionale Millionengrenze setzte eine projizierte Laufzeit von höchstens900Sekunden voraus. Die gemessene Prognose lag bei etwa25Minuten. Claus entschied im Chat ausdrücklich **„Bei100.000Schritten abschließen“** (Originalwortlaut mit Abständen: `Bei 100.000 Schritten abschließen`); `observation_limit.json` archiviert diese Entscheidung. Eine Million Schritte wurde nicht berechnet.

Ausführung auf physischer GPU1 des Research-PCs (`CUDA_VISIBLE_DEVICES=1`, innerhalb des Prozesses cuda:0), NVIDIA GeForce GTX TITAN X. PyTorch{run['torch']}, float32, deterministische Algorithmen aktiviert, TF32 aus, cuDNN-Benchmark aus, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Das autonome Modellupdate hat nach der Initialisierung keine Zufallsaufrufe; Determinismus ist an den dokumentierten Einstellungen und dieser Umgebung gebunden. Identische Anfangszustände liefern im Kontrolltest bitgleiche erste Schritte. Sämtliche64 CUDA-Zufallsinitialisierungen wurden bei der Verifikation erneut bytegenau reproduziert; dies erzeugte keine weiteren NCA-Verläufe.

Laufzeit einschließlich Speicherung: **{run['elapsed_seconds']:.3f}s**,64×100.000 deterministische Organismus-Updates, kein unvollständiger Lauf. Keine Gewichte, Winkel oder Originaldateien verändert. Alle Original-SHA-Manifeste von Tasks20…30 wurden geprüft: **{entries} Dateieinträge**. Modelldateien sind bytegleich zum Original, Parametergradienten blieben leer.

Kompakte Datenhaltung: Fehleranzahl, kleinste Marge und deren Ort für jeden Schritt; verborgene Zusammenfassungen bis256 bei jedem Schritt, danach alle10 bis10.000 und alle100 bis100.000. Vollzustände nur bei0, Zweierpotenzen und erreichten Horizonten sowie in den kurzen Frühfenstern; kein dichtes Vollgitterarchiv für alle Zeiten. Die ursprünglichen Beobachtungen benötigen insgesamt ungefähr74MiB statt etwa236GB für dichte float32-16D-Gitter aller Schritte. Abtastung der versteckten Zusammenfassungen ändert nichts an der **lückenlosen Fehlerkontrolle in jedem Schritt**.

Unabhängige NumPy-Prüfung der ersten beiden gespeicherten Originalupdates: maximaler Fehler **{v['independent_numpy_first2_updates_max_abs']:.4g}**. Unabhängige doppelt genaue Readoutprüfung aller gespeicherten Vollgitter: maximal **{v['all_checkpoint_readouts_max_abs']:.4g}**. Alle Kontrollmasken, Margen und Minimumorte stimmen mit den entsprechenden Traceeinträgen überein; Formations- und Zensierungszeiten wurden aus den lückenlosen Fehlerlogs neu bestimmt. Weil kein unerwarteter Fehler auftrat, war keine ereignisspezifische Geräte-/Präzisionsdiagnostik erforderlich. Der Code enthält diese Kontrollen für den Ereignisfall; daraus wird kein hypothetischer Befund abgeleitet.

Alle64 Einzelwerte, seeds, Originalgewichte-Provenienz, Programme, kompakten Arrays, vier Abbildungen und Prüfungen liegen in diesem Ordner und auf dem Research-PC unter `/home/claus/projects/SymmetricMorpho/31_Spontaneous_Lifetime_and_Hidden_Aging`. `manifest.sha256` schützt den Lieferumfang. Mit der vereinbarten Grenze100.000 ist Task31 abgeschlossen; keine automatische Verlängerung oder Folgeaufgabe.
'''
  (ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
  readme='''# Task31 — Reproduzierbare Lebensdauerbeobachtung

Ergebnis und Interpretation mit `epistemic_status`: [ERGEBNISSE.md](ERGEBNISSE.md).64 neue unabhängige Initialisierungen, originales Task20-F-R1, kein Training und keine Intervention. Der abgeschlossene Lauf endet auf Nutzerwunsch bei100.000; keine Millionenerweiterung.

## Herkunft und Definitionen

`Task31.md` enthält die unveränderte Aufgabe. `plan.json` und `seeds.json` wurden vor dem Versuch archiviert, `RUN_STARTED.json` bindet Plan- und Simulationscodehash. `organisms.json` enthält für jede ID0…63 den CUDA-Datenseed310000…310063, die ursprüngliche absolute Seedposition sowie Anfangszustandshashes. `model.py`, `protocol.py`, `targets.py` sind unveränderte Originalkopien aus Task20. CUDA-Generator und ursprüngliche Initialisierungsfunktion werden verwendet; die kanonische Darstellung ist seedrelativ mit Seed bei row0,col0 und v nach oben. Keine erneute Rotation. Die Orientierung ist homogen0° und bleibt in VarianteB unverändert.

Formation = erste16 aufeinanderfolgende fehlerfreie vollständige576-Pixel-Masken. Formation-start und confirmation sind beide inklusive gespeicherte Zeitpunkte, also Endzeit−Startzeit=15. Lebenszeituhr startet bei confirmation. Fehler vor der bestätigten Formation sind kein Lebensdauerereignis. Event = erster Fehler danach, egal ob falsch schwarzer oder falsch weißer Pixel. Am Beobachtungsende intakte Organismen sind rechtszensiert. Nie gebildete Organismen würden separat aufgeführt und aus der konditionalen Überlebensanalyse ausgeschlossen; hier gibt es keine.

## Daten

- `lifetimes_raw.json`, `lifetimes.tsv`: alle64 Organismen, Formationsstart/-ende, Ereignis-/Zensierungsstatus, Zeitursprung und beobachtete Dauer, Fehlerfelder und ggf.Nachbeobachtung. Kein Event: first_error=−1, event=false; Reparatur-/Persistenz-/Ausbreitungsfelder dann nicht anwendbar und nicht als erfolgreiche Reparatur interpretieren.
- `traces/part_*.npz`: lückenlose globale Zeit t0…100000 in maximal4096er-Blöcken; `t` (Zeit), `errors` (Zeit,64) int16, Anzahl falsch klassifizierter Pixel; `min_margin` (Zeit,64) float32, kleinste korrekte vorzeichenbezogene Logit-Marge; `min_location` (Zeit,64) int16, flacher kanonischer row-major-Index0…575. Binärer Readout: Logit>0. Eine Marge in Logit-Einheiten ist kein normierter16D-Abstand.
- `checkpoints/state_*.npz`: vollständiges `h` (64,24,24,16), `logits` (64,24,24), `target` (24,24) und Zeit `t`. Nur0, Zweierpotenzen und erreichte Horizonte10.000/100.000. Diese sparsamen Zustände sind keine dichte Trajektorie. Seedzentrum ist in Rohdaten an der Toruskante; Bilder werden lediglich für die Darstellung um12 Zeilen/Spalten umgebrochen.
- `hidden_summaries.npz`: `t` mit2132 Abtastzeiten; `step_RMS`, `drift_RMS` je(Zeit,64,3), Regionenreihenfolge alle576/schwarz20/weiß556. Schrittnorm ist RMS(h(t)−h(t−1)) pro Komponente, auch wenn t selbst nur alle10/100 Schritte gespeichert wird; nicht die Differenz zwischen zwei Abtastzeiten. Drift bezieht sich auf den vollständigen individuellen Bestätigungszustand, davor NaN. `region_mean16D` (Zeit,64,2,16), Mittelzustände der schwarzen/weißen Zielregion. Alle Einzelwerte erhalten; `hidden_ensemble.tsv` liefert Mittel und Stichproben-SD, ohne Zeitpunkte oder Zellen als unabhängige Organismen zu behandeln.
- `life_windows.npz`: frühe16 Zustände nach Bestätigung und ggf.letzte16 intakte Zustände vor einem Ereignis, jeweils(64,16,24,24,16). Hier sind alle frühen Fenster vollständig, die späten ausschließlich NaN, weil kein Fehler eintrat. Keine ausfallbezogene Mittel-/Spätanalyse und keine PCA berechnet. Der prospektive Trigger verlangte mindestens8 Ausfälle.
- `events/` bleibt leer: keine ersten Fehler. Bei Ereignissen würde der Code Vorzustand, Ereigniszustand, Logits, FP/FN-Masken und CPUfloat64-Diagnostik speichern. Keine Ereignisdatei ist verloren gegangen.
- `kaplan_meier.tsv`: konditionale Überlebenskurve mit Zensierungen, Risikosätzen und formalem Greenwood-log-log-Intervall. Bei null Ereignissen ist dieses Intervall degeneriert; der Bericht kennzeichnet diese Grenze und gibt ergänzend die exakte einseitige95%-Binomial-Untergrenze am gemeinsamen vollständigen Nachbeobachtungsalter an. Median nicht bestimmbar.
- `horizons.json`, `horizon_summary.tsv`, `stage_decisions.json`: beide erreichten Grenzen und Stoppregeln; `observation_limit.json`: explizite Nutzerentscheidung100.000. `summary.json`: numerische Übersicht, keine Behauptung unendlicher Stabilität.
- `spatial_summary.npz`:64 individuelle räumliche Drift-RMS-Karten ab gemeinsamem t64, Zielmaske, korrekte Margen bei64/Ende und erste Fehlerzählkarten (hier alle null). `sparse_hidden_checks.tsv`: pro Organismus ausgewählte originale Kontrollzustände. Vier Hauptfiguren zeigen Überleben, Formation, leere Fehlerkarte mit Erklärung, interne Aktivität und räumliche Margen.

## Programme und Prüfungen

Alle Python-Dateien verwenden zwei Leerzeichen je Einrückungsstufe; textreiche Programme haben eine explizite UTF-8-Deklaration.

1. `prepare.py`: einmalige Planerstellung und Quellenhash-Prüfung; keine Überschreibung vorhandener Pläne.
2. `experiment.py`: Originalmodell auf physischer GPU1, deterministisch, ohne stochastische Masken. Schutz gegen stillen Neustart durch Startmarker; Fehler würden in `failure.json` dokumentiert. Kein solcher Fehler aufgetreten. Nicht zur bloßen Analyse erneut ausführen.
3. `analysis.py`: nur gespeicherte Daten, Tabellen und vier Figuren. Bei mindestens8 Ereignissen fordert es explizit die bedingte Fenster-/PCA-Analyse vor einem fertigen Bericht. Hier ist dieser Zweig mangels Ereignissen nicht anwendbar. `report.py` erzeugt README/ERGEBNISSE aus gespeicherten Kennzahlen.
4. `verify.py --read-only`: Log-Vollständigkeit, unabhängige Formations-/Zensierungsbestimmung, alle Anfangshashes, Originalquellen, erste2 Schritte unabhängig in NumPy, sämtliche gespeicherten Checkpoint-Readouts und Masken, frühe Fenster und räumliche Drift. `--check-rng` reproduziert zusätzlich die64 CUDA-Initialisierungen bytegenau auf derselben Umgebung, ohne einen weiteren NCA-Rollout. Diese vollständige Prüfung wurde auf dem Server ausgeführt und in `verification.json` dokumentiert.
5. `source_audit.py --read-only`: prüft alle vorhandenen Originalmanifeste von Tasks20…30. Alle früheren Aufgaben blieben unverändert. Ohne Flag schreiben die beiden Prüfprogramme JSON-Prüfergebnisse.
6. `python manifest.py --check`: Integrität des gesamten fertigen Ordners. Nur zur absichtlichen Neupaketierung ohne `--check` aufrufen. Caches und das Manifest selbst sind ausgenommen.

GPU-Umgebung: `CUDA_VISIBLE_DEVICES=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`; PyTorch2.5.1+cu118 auf GTX TITAN X. Analyse/Verifikation mit `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2` und NumPy; Grafiken zusätzlich Matplotlib. RNG-Verifikation benötigt CUDA; die übrigen Prüfungen CPU-PyTorch zum Gewichte-Lesen. Determinismus und Seed-Bytegleichheit sind an dokumentierte PyTorch-/CUDA-Umgebung gebunden; unveränderte gespeicherte h0-Arrays bleiben als unabhängige Reproduktionsgrundlage erhalten.

`audit.json`, `run.json`, `progress.json`, `experiment.log` dokumentieren den einzigen abgeschlossenen Lauf, Gerät, Kosten und unveränderte Parameter/Winkel. `verification.json`/`.log` und `source_manifest_audit.json`/`source_audit.log` dokumentieren die Prüfung. Keine neue PCA, kein Training, keine schädigenden oder alternden Eingriffe.

Bereitstellung im lokalen Dropbox-Projekt und unter `/home/claus/projects/SymmetricMorpho/31_Spontaneous_Lifetime_and_Hidden_Aging`, persistenter Start in tmux `lifetime31`, Job abgeschlossen. Alle64 Verläufe vollständig bis100.000. Anschließend Stopp.
'''
  (ROOT/'README.md').write_text(readme,encoding='utf-8')

if __name__=='__main__':
  main()
