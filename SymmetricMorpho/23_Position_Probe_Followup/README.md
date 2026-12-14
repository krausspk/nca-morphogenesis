# Task23: Zeitliche und räumliche Positionsdekodierung

Diagnostische Fortsetzung von Task22, ausschließlich originale F-R1-Gewichte aus Task20. Kein NCA-Training, keine Zustandsintervention. Ergebnis: [ERGEBNISSE.md](ERGEBNISSE.md). Aufgaben 1–22 bleiben unverändert.

## Vorab festgelegtes Protokoll

`plan.json` wurde vor Berechnung geschrieben; sein SHA steht im Audit und Ergebnis. Gleiche kleinen MLPs wie Task22: 16→32→32→2, ReLU, Adam LR 0,001, Batch 512, MSE über beide Koordinaten, höchstens **100 Epochen**, Patience 10, Verbesserung mindestens 1e-6. Bester Validierungszustand wiederhergestellt. Keine Erhöhung auf 150, keine Suche und keine Testwahl. `probe_reference.py` ist eine byteidentische Kopie von Task22/pilot.py und stellt dessen unveränderte Ridge-/MLP-/Metrikfunktionen bereit; sein Main wird nicht aufgerufen.

Ridge: freies/unbestraftes Interzept, SSE+α·||w||², α∈{0,01;1;100} ausschließlich anhand Validierungs-MSE gewählt. Kein Refit auf Validation. Jede Probe standardisiert ihre 16 h-Features ausschließlich anhand ihres eigenen Trainingssplits/Trainingszeitpunkts (Populations-SD, Untergrenze 1e-6). Bei Hintergrundprobes ausschließlich Trainingsh der 149 Hintergrundzellen. Koordinatentargets bleiben unstandardisiert in Zellabständen.

| Probes | σ | Zeiten | Anzahl | feste Seedformel |
|---|---|---|---:|---|
| Zeit-Ridge und Zeit-MLP |0°,10°|8,16,24,32,48,128|je 12|MLP: 231000+100·σ+t|
| Hintergrund-MLP |0°,10°|32,128|4|234000+100·σ+t|

Mini-Batch-Permutationsseed jeweils Probe-Seed+1. Alle MLPs eigenständig initialisiert, keine Probegewichte von Task22 übernommen. Insgesamt 16 MLPs und 12 Ridge-Probes (je drei vorgegebene α-Kandidaten); keine neuen Shuffle-Probes. Cross-Time-Auswertung der zwölf fertigen MLPs ist reine Inferenz ohne neue Fits und ohne Auswahl eines besten Cross-Time-Modells.

## NCA-Quelle und exakt reproduzierte Kohorte

Original `20_Frozen_Robustness_From_Scratch/runs/R1/best.pt`, bei Update 2500 gewählt, SHA-256:

```text
09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc
```

SteerableNCA('B'), 24×24-Torus, 16D-h, eingefrorenes θ. model.py/protocol.py/targets.py sind byteidentisch zu Task20 und Task22. Hash-/Selectionprüfung vor Rollouts, Parametervergleich vor/nachher, requires_grad=False und inference_mode. Geprüft: bitgleiche Winkel in jedem Schritt, alle 576 Seedpositionen × vier Posen mit unveränderter C4-/Torus-Konvention, F-Zielmaske 20 Zellen.

Lokale Koordinaten u rechts, v oben, Seed=(0,0). `(row,col)=(-v,u)`, Vierteldrehung `(row,col)→(-col,row)`, Translation modulo 24. `canonical_indices` unverändert. Minimal-image-Werte [-12,12), Auswertung ausschließlich [-6,6]² mit 169 Zellen. Labels sind geometrisch bestimmt, niemals aus Modellaktivität oder vorhergesagter Form.

Alle sechs historischen NPZ-Dateien aus Task22 werden lesend verwendet, deren SHA in audit.json. Die dortigen h bei t=16,32,48,128 bleiben unverändert. Nur t=8 und24 neu erhoben: **genau 96 kurze Rollouts bis24**, auf der ursprünglichen lokalen CPU-Umgebung PyTorch 2.8.0+cpu mit zwei Threads. Vor Verbindung der Zeitreihe exakte Reproduktion von gespeichertem h16, Seedposition, Pose, Labels und F-Maske für sämtliche Organismen geprüft. Alle Checks bitgleich bestanden; kein Fallback, keine neue Kohorte und kein zusätzlicher 128er-Rollout.

| σ | Split | Organismen | h/Seed-RNG | Pose-RNG | z-RNG |
|---|---|---:|---:|---:|---:|
|0°|Train|24|225000|225001|225002|
|0°|Validation|8|225100|225101|225102|
|0°|Test|16|225200|225201|225202|
|10°|Train|24|235000|235001|235002|
|10°|Validation|8|235100|235101|235102|
|10°|Test|16|235200|235201|235202|

Identisch zu Task22: draw(...,balanced=True), zyklisch 0°,90°,180°,270°; Pose-RNG dabei nicht konsumiert. h-Initialrauschen SD0,05 plus Seedmarker +2 in den ersten vier Kanälen. z iid standardnormal einschließlich Seed, θ=(φ+σz) mod2π, danach konstant. σ ist Standardabweichung. `splits.json` dokumentiert jeden Organismus mit ID, Split, Pose, tatsächlichem Seed und RNG-Seeds. Alle Zellen/Zeiten eines Organismus bleiben in dessen Split; die Varianten der beiden σ-Kohorten sind unabhängige Starts wie in Task22.

Die historischen Testorganismen wurden bereits in Task22 ausgewertet. Sie sind weiterhin von Probe-Train/Validation getrennt, aber keine neue, bislang ungesehene externe Testkohorte. Dieser vorgegebene Follow-up verwendet keine ihrer Messwerte zur Hyperparameter-/Checkpointwahl.

## Analysen und Nenner

Zeitprobes: je Zeitpunkt 24×169=4056 Trainingszellen und 8×169=1352 Validierungszellen. Probeinput ausschließlich die 16 h-Werte **einer** Zelle. Zeit, σ, Pose, θ, Masken, Koordinaten und Nachbarn werden nicht eingespeist. Die Wahl eines zeitpunktspezifischen Decoders ist ein Analyseindex, kein zusätzlicher Inputkanal. Test jeweils 16 Organismen, vier pro Pose.

Hintergrundprobes: 24×149=3576 Trainings- und 8×149=1192 Validierungszellen ausschließlich außerhalb der vorgeschriebenen F-Maske. Primärtest auf denselben 149 Hintergrundzellen pro Testorganismus; Vorhersagen auf 20 F-Zellen sind ausdrücklich Verteilungsverschiebung. Vergleiche mit der Alle-Zellen-Zeitprobe und der konstanten Nullbaseline immer auf identischer Testregion. Nullbaseline (0,0) entspricht dem Trainingskoordinatenmittel aller 169 Zellen und wird auch beim regionalen Vergleich beibehalten; sie wird nicht nach Testregion angepasst. Regionale R² können deshalb für die Nullbaseline negativ sein.

MAE_u/v, mittlere euklidische Distanz, R²_u/v zuerst pro Organismus/Region, danach Mittel und Stichproben-SD über Organismen. Keine Pseudoreplikation. `metrics_time.tsv`, `metrics_background.tsv` enthalten Gesamt- und vier Posegruppen, alle drei Regionen, alle Modelle/Baselines; Zellnenner explizit. Organismuswerte in organism_metrics.tsv. Ringdiagnostik ausschließlich auf vorhandenen Hintergrundzellen nach max(|u|,|v|) in 0–2,3–4,5–6; Nenner je Organismus in radius_organism_metrics.tsv.

F-Korrektheit bei48/128 wird aus den gespeicherten, geprüften Flags berichtet, ohne kontinuierliche Erhaltung zu behaupten. Task22-Shuffle-Kontrolle wird nur als bestehende Kontrolle referenziert. Keine außergewöhnlich präzise Probe wird erwartet oder als Voraussetzung angenommen; nachträglich keine große Kontrollserie.

## Höchstens zwei Figuren

1. Zeitkurven aller sechs Zeitpunkte mit Nullbaseline/Ridge/MLP; Hintergrund-only-Kontrast bei32/128 auf gleicher Region.
2. Testorganismus **ID0, Pose0°**, je σ bei16/32/128: wahre u/v, MLP-vorhergesagte u/v, individueller Distanzfehler, mittlere Fehlerkarte über16 Testorganismen. Gemeinsame Koordinatenfarbskala [-6,6] (Vorhersagen außerhalb werden farblich gesättigt), gemeinsame Fehlerskala; F nur als Kontur. Keine nachträgliche Beispielwahl.

spatial_error_maps.npz enthält gemittelte 13×13-Fehlerkarten samt organismusweiser SD für **alle sechs** Zeiten/σ/Alle-Zellen-Probes und die Hintergrundprobes; repräsentative MLP-u/v und Fehler zusätzlich. `spatial_maps.tsv` enthält die Zellzahlen tabellarisch. Cross-Time-Zahlen separat, nicht als eigentliche zeitliche Entstehung interpretieren.

## Ausführung und Reproduktion

Neue Frühsnapshots lokal für bitgleiche CPU-Reproduktion; sämtliche Fits seriell auf dem Research-PC, CPU PyTorch 2.5.1+cu118, zwei Threads, persistente tmux-Sitzung `position23`, Log probes.log. Keine GPU benötigt, keine bestehenden Jobs verändert. Serverordner `/home/claus/projects/SymmetricMorpho/23_Position_Probe_Followup`.

`collect.py` wird nur in derselben CPU-Umgebung wie Task22 ausgeführt und stoppt bei jeder Reproduktionsabweichung; kein automatischer Fallback und keine erneuten vollständigen Rollouts. `probes.py` führt keine NCA-Schritte aus und verweigert Wiederholung bei vorhandenem results.json. In einer separaten leeren Ergebniskopie mit vorhandenen Originalquellen:

```text
python -u collect.py
# Early-Dateien samt Audit/Splits auf den Research-PC übertragen
python -u probes.py
python report.py
python manifest.py
python manifest.py --check
```

Gespeicherte Probegewichte sind ausschließlich Analysemodelle, keine neuen NCA-Gewichte. Ergebnisse werden ohne neue Fits/Rollouts geprüft. Modelle und Daten allein belegen keine kausal vom NCA verwendete Positionskarte. Nach diesem begrenzten Pilot vollständig STOPP.
