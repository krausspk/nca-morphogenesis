# Task20: zwei Neutrainingsläufe auf statische Winkelunordnung

Zwei unabhängige Trainingsinitialisierungen R1/R2 mit unveränderter Frozen-Polarity-Architektur, langem Supervisionsfenster von Anfang an und festem Rauschen0°/5°/10°. Keine Fine-Tuning-Gewichte als Trainingsstart. Die Task18-Referenz wird ausschließlich im finalen gepaarten Vergleich geladen. Ergebnisse und tatsächliche Laufentscheidungen: `ERGEBNISSE.md`, `stage_decisions.json`, `selection.json`.

Beide Läufe erfüllten das Ressourcen-Gate und wurden bis4000 Updates ausgeführt. Die Auswahl vor dem Test ergab R1-Update2500 und R2-Update3000; bevorzugt nach Validierung ist R1. Im neuen gepaarten256er-Test erreicht die10°-Erhaltung R1:59/64, R2:45/64, Task18:18/64.0° bleibt überall64/64,5° beträgt64/64,58/64 bzw.56/64. R2 verliert nach128 jedoch18 zuvor erhaltene10°-Formen; R1 verliert dort zwei. Keine weitere Simulation wurde gestartet.

## Quellen, echte Initialisierung und statische Winkel

`model.py`, `archived_b.py`, `targets.py`, `protocol.py`, `engine.py` sind byteidentische Kopien der geprüften Task19-Codebasis. Tatsächliche Quellpfade und SHA-256 stehen in `provenance.json`. Alle Dateien der Tasks1–19 bleiben unverändert. `reference_task18.pt` ist nur die Vergleichskopie von Task18 best.pt, SHA-256 `abafe5c199996f5a7d5566732eb3d957cfc3d49827c76a34e13808df8722acb7`. Der Hash wird vor dem Audit und vor dem Test geprüft. Die Referenz wird niemals einem Trainingsoptimizer übergeben.

`fresh(run)` erzeugt nach Setzen des jeweiligen Gewichtsseeds ausschließlich `SteerableNCA('B')` mit der originalen vollständigen Initialisierung aus `model.py`. Kein Laden alter Modellgewichte, kein Beibehalten alter h-Gewichte bei lediglich neuem Readout. Auch R2 wird vollständig neu konstruiert. Beide `init.pt` und ihre numerischen Gewichts-/Dateihashes werden vor Training gespeichert und ihre Ungleichheit auditiert. Trainingskonstruktor und Audit verwenden dieselben beiden vorab festgelegten Initialisierungen; der Dry-Run verwendet eine verworfene R1-Kopie, keine dritte unabhängige Initialisierung.

Architektur:24×24-Torus, vier orthogonale Nachbarn,16D-h,64–64–17-MLP, ursprünglicher begrenzter h-Update und linearer16→1-Readout. B gibt nach jedem Schritt exakt `next_theta = theta` zurück. Der berechnete Winkelausgang bleibt unbenutzt und seine Gradienten exakt null. Keine Winkelkorrektur, Kopplung, Regularisierung, zusätzlichen Eingabekanäle oder h-Losses.

h-Anfangsrauschen SD0,05, zufälliger Seedort,+2 in dessen ersten vier h-Kanälen. Pro8er-Batch exakt2 zufällig permutierte Beispiele jeφ∈{0°,90°,180°,270°}. Einmal je Zelle einschließlich Seed θᵢ=(φ+σzᵢ) mod2π mit zᵢ iid N(0,1), danach bitgenau eingefroren. σ ist eine Standardabweichung, keine Winkelgrenze. Pro Trainingsbeispiel unabhängigσ0°/5°/10° mit25%/50%/25%, über den gesamten Task unverändert.15° ausschließlich Testextrapolation. Das Ziel ist immer die durchφ vorgegebene seed-relative F-Pose, kein Best-of-four; Koordinaten,φ und Zielmaske sind keine zusätzlichen Netzeingaben.

## Loss, Optimizer und getrennte Seeds

Originaler gewichteter BCE/Softplus-Loss mit Vordergrundfaktor4, von Update1 an:

```text
E={32,36,40,44,48}; L={64,80,96,112,128}
Loss=0.5*mean_E(MorphologieLoss)+0.5*mean_L(MorphologieLoss)
```

Beide Gruppen separat mitteln. Volles BPTT durch alle128 Schritte, kein Detach oder No-Grad-Zwischenstück, keine Trunkierung, kein Teacher Forcing und keine zusätzliche Winkelstrafe. Frischer Adam je Lauf, **LR0,001**, Batch8, Clip1. Keine Lernratenanpassung oder Hyperparametersuche.

| Zweck | Gewichte | h/Seedort | Pose | z | Mischung |
|---|---:|---:|---:|---:|---:|
|R1|205700|205720|2205720|205722|205723|
|R2|206700|206720|2206720|206722|206723|
|Audit/Dry (R1-Gewichte)|205700|205710|2205710|205712|205713|
|Gemeinsame Validierung|—|205730|2205730|205732|nicht verwendet|
|Einmaliger Finaltest|—|205740|2205740|205742|nicht verwendet|

Alle verwendeten Streams sind voneinander und von bisherigen Task18/19-Daten getrennt. R2-Trainingsseeds liegen bewusst1000 über R1, damit sich auch h-/z-/Mischungsseeds der Replikate nicht überschneiden. Die gemeinsame Validierung hat32 feste Starts, acht jeφ, fürσ0°,5°,10° und alle Kontrollpunkte beider Replikate. Jeσ werden identische h-,Seed-,φ- und Standardnormalfelder verwendet. SHA-256 dieser Eingaben stehen in den Ergebnissen.

## Ressourcen-Gates und wissenschaftliche Auswahl

`criteria.json` wurde vor dem Training geschrieben. Audit: neue unterschiedliche Gesamtinitialisierungen, keine alten Gewichtsladungen,128er-Frozen-Winkel und Gradientenpfad bis zum initialen h, h-Parametergradienten und unbenutzte Winkelzeile, C4-/Torusmaskenkonventionen sowie numerischer Regelabgleich mit derselben frisch initialisierten Archivimplementierung.

Maximal drei verworfene Dry-Updates; Freigabe nur bei≤0,25s/Update und≤2048MiB CUDA allocated Peak. Graph-Warmup/Capture ist Setup auf Dummy-Puffern und setzt eigene Initialgewichte und Adam-Schritt/Momente vollständig auf0 zurück. Keine Trainingsdaten werden dabei verbraucht; diese Setup-Schritte sind keine regulären Updates. Bei nicht-finiten Losses/Gradienten stoppt der Task mit `failure.json`, ohne Reparatur oder neuen Seed.

R1 und R2 zunächst jeweils2000 reguläre Updates, ausschließlich seriell. Validierung bei0,500,1000,1500,2000. Je Replikat einmalige Fortsetzung bis4000 nur wenn bei **demselben** Checkpoint≤2000 mindestens8/32 bei0° und1/32 bei5° bis48 exakt gebildet sind. Das ist nur ein niedriges Ressourcen-Gate, kein Robustheitserfolg. Fortsetzung aus den jeweiligen2000er-Endgewichten mit vollständigem Adam-/RNG-Zustand, weitere Kontrollen2500,3000,3500,4000. Kein dritter Lauf und nie über4000.

Zieltauglich:0°32/32 durchgehend bis128. Unter zieltauglichen Checkpoints Rangfolge10°-Erhaltung,5°-Erhaltung,10°-Formation≤48,5°-Formation≤48, frühere Updates, R1 vor R2. Wenn keiner zieltauglich ist, Fallback nach0°-Erhaltung,0°-Formation,10°-/5°-Erhaltung und früherem Update; ausdrücklich als nicht zieltauglich markieren. Diese Regel wählt je Lauf `best.pt` und einen bevorzugten Kandidaten aus der Validierung. R1/R2 werden niemals als128 unabhängige Validierungsstarts zusammengerechnet.

## Einmaliger unabhängiger Vergleich und Erfolgsdefinition

`selection.json` fixiert beide Checkpoints, ihre Hashes und Zieltauglichkeit vor dem Test. Danach genau64 neue gepaarte Starts jeσ0°,5°,10°,15° (16 jeφ) für Task18,R1-best,R2-best; maximal256 Schritte. Gleiche h-/Seed-/φ-/z-Werte über Modelle undσ. Die128er-Zahlen sind Präfixe derselben256er-Trajektorien, kein zweiter Test. Alle576 Winkel werden nach jedem Inferenzschritt mit ihrem gestörten Anfangsfeld bitgenau verglichen.

Primärer Erfolg: erste exakte vorgeschriebene F-Pose≤48 und danach in **jedem** Schritt pixelgenaue Erhaltung bis128 bzw.256. Erfolgsquoten über alle64 Starts; bedingte Erhaltung nennt separat die frühe Formationszahl. Erste Verluste, Erholung und Endexaktheit/Fehler/Soft-IoU sind zusätzliche Größen. Spätere Wiederherstellung zählt nicht als durchgehend erhalten. Keine Auswahl oder Checkpointänderung aus Testdaten, keine512er-/4096er-Tests und keine16D-/Spektralanalysen.

## Artefakte, Wiederaufnahme und Ausführung

`runs/R1/`, `runs/R2/`: `init.pt`, `initial.json`, `best.pt`, `best.json`, `state_0.pt` und alle500er-Zustände, `resume.pt`, Historie und Dateihashes. Zustände enthalten Modell, Adam, vier explizite Daten-RNGs sowie CPU-/CUDA-/Python-/portable NumPy-Zustände, Verluste, Pose-/Mischungsanzahlen und Zeit. Wiederaufnahme lädt ausschließlich den eigenen Laufzustand, prüft dessen Hash und die bitgleiche Wiederherstellung von Modell, Adam und Daten-RNGs. Es werden keine vorhandenen Updates wiederholt.

Serverpfad `/home/claus/projects/SymmetricMorpho/20_Frozen_Robustness_From_Scratch`, zugewiesene physische GPU1 UUID `GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4`, GTX TITAN X, PyTorch2.5.1+cu118, NumPy2.5.4. Alles seriell, Training in tmux. In einer separaten leeren Ergebniskopie:

```bash
export CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4
python -Bu experiment.py audit
python -Bu experiment.py stage1
# Beide Piloten und stage_decisions.json sichten.
python -Bu experiment.py stage2
# Auswahl ist nun vorab fixiert; nur ein finaler Test:
python -Bu experiment.py test
python report.py
python manifest.py
python manifest.py --check
```

Audit/Dry- und Trainings-/Finaltestzeiten, tatsächliche Updates und Speicher stehen in `audit.json`, `timing.json` und Laufdateien. Es handelt sich um synchronisierte Walltimes, keine reinen Kernelzeiten. `manifest.sha256` sichert alle Ein-/Ausgaben außer Caches/Manifest; `verification.json` dokumentiert CPU-Konsistenzprüfungen ohne weitere Simulationen. Maximal eine Vergleichsgrafik. Nach beiden Läufen, Entscheidungen, genau einem finalen Vergleich und Bericht gilt vollständiger Stopp, ohne automatisch anschließende Aufgabe.
