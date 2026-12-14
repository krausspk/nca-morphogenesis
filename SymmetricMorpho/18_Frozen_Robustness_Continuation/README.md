# Task18: kontrollierte Fortsetzung des Frozen-Polarity-NCA

Ein Fine-Tuning-Lauf aus **Task17 best.pt**, mit neuem Adam. PhaseI:200 neue Updates, dann dokumentiertes positives Gate. PhaseII: weitere200 Updates mit stärkerer10°-Gewichtung, fortgesetzt aus dem vollständigen200er-Endzustand. Finale Auswahl Update400 ausschließlich anhand Validierung bis128; danach genau ein gepaarter Test bis256. Bei5° hält der Kandidat60/64 Starts durchgehend bis256, die Task17-Quelle50/64; bei0° beide64/64.10° und15° bleiben deutlich begrenzt robust. Details: `ERGEBNISSE.md`.

## Tatsächliche Quellen und Modell

Alle Pfade/APIs wurden vor Anpassung aus Task17 gelesen und geprüft. `source_B.pt` ist eine byteidentische Kopie von `17_Long_Window_Frozen_Robustness/best.pt`, dessen Update100. SHA-256 `40a9062d3285f9185dd3f5dd14fb090dd493eba7a13d90efb67a94ff40564554`. Dieser Checkpoint ist **Update0 von Task18**, nicht das ursprüngliche Task11-B-Modell. Letzteres ist nur als `original_B.pt` archiviert und wurde zur Kostenbegrenzung nicht zusätzlich getestet. Alte Ordner11–17 werden niemals geändert.

`model.py`, `archived_b.py`, `protocol.py`, `targets.py` und `engine.py` sind unveränderte Task17-Kopien. `provenance.json` dokumentiert Quellpfade und SHA-256. Architektur:24×24-Torus, vier Nachbarn,16D-h, MLP64–64–17 und linearer h-Readout. Strikt `SteerableNCA('B')`: `next_theta = theta` bitgenau. Der zuvor im Original berechnete Winkelausgang wird verworfen. Keine zusätzliche Kopplung, Parameter oder Winkel-/h-Losses.

Anfang: h-Rauschen SD0,05, zufälliger Seedort,+2 in seinen ersten vier h-Kanälen. Eine gemeinsame Sollpolaritätφ je Organismus; die acht Trainingsposen sind zufällig permutiert exakt2 je Vierteldrehung. θᵢ=(φ+σzᵢ) mod2π, zᵢ iid N(0,1), auch im Seed. Alle Winkel danach statisch. σ ist eine Standardabweichung in Grad. Ziel-F hängt nur von Seed undφ ab; keine nachträgliche Bestpose und keine zusätzlichen Koordinaten-/φ-Kanäle.

## Loss, Curriculum und Zustände

Unveränderter Task17-Loss: Vordergrundgewicht4,0,5×Mittel bei32,36,40,44,48 plus0,5×Mittel bei64,80,96,112,128. Beide Gruppen separat mitteln, volles BPTT durch alle128 Schritte. Kein Detach, kein No-Grad-Zwischenabschnitt und keine Beaufsichtigung bei256.

Frischer Adam zu Beginn von Task18, LR10⁻⁴ konstant, Batch8, Clip1. Task17-Momente werden **nicht** geladen. `initial.json` bestätigt Schritt0 und Nullmomente. Graph-Warmup/Capture setzt Gewichte und Optimizer vollständig auf den Quellzustand zurück. Drei Dry-Updates werden verworfen.

| Neue Updates | P(0°) | P(5°) | P(10°) |
|---|---:|---:|---:|
|1–200|0,25|0,50|0,25|
|201–400|0,20|0,40|0,40|

σ wird pro Trajektorie unabhängig gezogen; keine15°-Trainingsbeispiele. PhaseII lädt explizit `state_200.pt`, niemals `best.pt`: Endgewichte, sämtliche Adam-Momente/Zähler und alle vier verwendeten RNG-Streams. `resume_audit.json` dokumentiert bitgleiche Wiederherstellung vor dem ersten PhaseII-Update. Jeder100er-Zwischenstand bleibt als `state_<update>.pt` und `last_<update>.pt` erhalten. `resume.pt` ist der letzte Zustand, `best.pt` die endgültige Auswahl.

## Regeln vor der Rechnung

`criteria.json` wurde vor dem Audit/Training festgeschrieben. Quelle0 bleibt gespeicherter Kandidat. Andere Kandidaten benötigen bei0°32/32 frühe und32/32 durchgehend bis128 exakte Formen. Danach lexikographisch:5° durchgehend,10° durchgehend,5° früh,10° früh, frühere Updates. Soft-IoU ist kein Auswahlkriterium.

PhaseII nur wenn mindestens ein neuer zulässiger Kandidat bei5°≥2/32 gegenüber Quelle gewinnt oder bei5° nicht schlechter und bei10°≥3/32 besser ist. Zusätzlich muss der aktuelle200er-Endzustand bei0° mindestens28/32 erhalten. Tatsächlich: Quelle5°28/32,200er-Kandidat30/32; Endzustand0°32/32. `pilot_decision.json` wurde vor PhaseII geschrieben. PhaseII endet bei400; neue Validierung32/32 bei5° und13/32 bei10° wählt Update400. `selection.json` wurde einschließlich Checkpointhash **vor** dem unabhängigen Test festgeschrieben. Kein256er-Ergebnis kann diese Wahl verändern.

## Getrennte Zufallsstreams und feste Kohorten

| Zweck | h/Seedort | Pose | z | σ-Mischung |
|---|---:|---:|---:|---:|
|Audit/Dry|185710|2185710|185712|185713|
|Training, beide Phasen|185720|2185720|185722|185723|
|Feste Validierung|185730|2185730|185732|nicht verwendet|
|Einmaliger Finaltest|185740|2185740|185742|nicht verwendet|

Alle Streams sind von Task17 getrennt. Die Validierung hat32 feste Starts (acht jeφ) beiσ0°,5°,10° und Updates0,100,200,300,400, nur bis128. Der Finaltest hat64 neue Starts (16 jeφ), für Quelle und gewählten Kandidaten beiσ0°,5°,10°,15°, jeweils einmal bis256. In jeder Kohorte werden h, Seedorte,φ und dieselben standardnormalen z-Felder über Modelle/σ gepaart. Deren SHA-256 stehen in den Ergebnissen. Die128er-Kennzahlen sind Präfixe dieser **gleichen**256er-Trajektorien, keine zweite Simulation.

Primärer Erfolg: erste korrekte vorgeschriebene Pose≤48 und seit dieser allerersten Exaktheit null Fehlerpixel bis128 bzw.256. Die Quoten beziehen sich immer auf alle64 Starts. Bedingte Erhaltung verwendet separat den Nenner früh gebildeter Formen. Endexaktheit, erste Abweichung und Erholung sind zusätzliche Größen; Erholung löscht keinen früheren Verlust. Alle576 Winkel werden in jedem Inferenzschritt bitgenau mit dem gestörten Startfeld verglichen; auch der Audit und Trainings-Endpuffer prüfen die eingefrorene Regel.

## Audit, Reproduktion und Artefakte

Audit: Quell-/Dateihashes, striktes B-Laden, Frozen-Winkel über128 Schritte, h-Gradient vom Loss bei128 bis zum anfänglichen h, keine Gradienten der unbenutzten Winkelausgangszeile, gemeinsamer C4-Schritt und Torusmaskenrotation, bitgleicher Abgleich zur kopierten Archivimplementierung mit den geladenen Quellgewichten. Aktive Freigabegrenzen:0,5s/Update und9GiB. Dry-Run tatsächlich ca.0,077s/Update und397,5MiB; keine Ersatzarchitektur oder Batchänderung nötig.

Research-GPU, ausschließlich physische GPU1 UUID `GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4`, GTX TITAN X, PyTorch2.5.1+cu118, NumPy2.5.4. Serverordner `/home/claus/projects/SymmetricMorpho/18_Frozen_Robustness_Continuation`. Alle GPU-Prozesse seriell, längere Phasen in tmux. In einer separaten leeren Ergebniskopie mit den gelieferten Quellen:

```bash
export CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4
python -Bu experiment.py audit
python -Bu experiment.py train --end 200
python decision.py pilot
# Gate prüfen. Nur falls continue=true:
python -Bu experiment.py train --end 400
python decision.py select
python -Bu experiment.py test
python report.py
python manifest.py
python manifest.py --check
```

Ohne positives Gate verweigert das Programm PhaseII. Abgeschlossene Phasen und ein bereits existierender Finaltest werden nicht automatisch wiederholt. Es gibt keinen zweiten Test oder Nachauswahlmechanismus. Für bitgenaue Float32-Reproduktion ist die ursprüngliche CUDA-/Bibliotheksumgebung erforderlich.

Ausgaben: `Trainingshistorie.tsv`, `Validierung.tsv`, `final_summary.tsv`, `test_organisms.tsv`, `paired_outcomes.tsv`, `late_losses.tsv`, kompakte JSON-Ergebnisse und genau eine Vergleichsgrafik. Keine Vollgitter-/16D-Trajektorien, Spektren oder PCA. `timing.json` enthält Audit, Dry-Run, beide tatsächlichen Trainingsprozesszeiten/Updatezeiten und den finalen Test; dies sind synchronisierte Walltimes, keine reinen Kernelzeiten. `hashes.json` sichert Checkpoints, `manifest.sha256` alle gelieferten Ein-/Ausgabedateien außer Caches/Manifest.

Nach insgesamt400 neuen Updates und genau einem gepaarten Test bis256 ist der Task abgeschlossen. Kein Neutraining, kein zusätzlicher Trainingsarm, keine automatisch folgende Forschungsaufgabe und keine512er-/4096er-Simulation. Die Interpretation bleibt auf dieses eine Netz, die genannten Rauschverteilungen und Horizonte beschränkt.
