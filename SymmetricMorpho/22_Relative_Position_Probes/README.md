# Task22: Position aus einzelnen 16D-Zellzuständen

Kurzer diagnostischer Pilot, **kein NCA-Training**. Hypothese vor Berechnung: Nichtlineare Probes könnten seedrelative Positionen besser auslesen als lineare; dies ist kein vorausgesetztes Ergebnis. Befund und Grenzen: [ERGEBNISSE.md](ERGEBNISSE.md).

## Quelle und Koordinaten

Ausschließlich `../20_Frozen_Robustness_From_Scratch/runs/R1/best.pt`, dort bei Update 2500 gewählt. SHA-256:

```text
09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc
```

Vor Berechnung gegen Task20/selection.json geprüft; Kopien von model.py, protocol.py und targets.py sind byteidentisch zur Quelle. Einzelhashes in audit.json. SteerableNCA('B'), 24×24-Torus, 16D-h, Original-F mit 20 Zellen. Keine R2-/J-Gewichte und keine Modelländerung. Alle NCA-Parameter `requires_grad=False`, Rollouts in inference_mode, Vergleich sämtlicher Parameter vor/nach der Berechnung. θ nach jedem Schritt bitgenau gegen den Startwert geprüft.

Koordinaten: **u nach rechts, v nach oben** im lokalen Null-Pose-Rahmen, Seed=(0,0). In protocol.py entspricht dies `(row,col)=(-v,u)`; bei Pose k Vierteldrehungen `(row,col)→(-col,row)`, dann Seedtranslation modulo 24. `canonical_indices` wird direkt verwendet. Für alle 576 Seedpositionen × vier Posen wurden die Vorzeichen, minimal-image-Abstände, lokale Maskenausrichtung und gemeinsame Gitterrotation einschließlich `rotate_position` geprüft. Torus-minimal-image-Intervall [-12,12); Hauptfenster ausschließlich [-6,6]², 169 Zellen. Keine Analyse der ganzen Fläche und kein Koordinaten-Wrap im ausgewerteten Fenster.

## Datensatz und feste Seeds

Je σ∈{0°,10°}: 24 Trainings-, 8 Validierungs- und 16 Testorganismen; je Split gleich viele Organismen für φ=0°,90°,180°,270°. Eigene Starts für jedes σ/Split, keinerlei identische Organismusvarianten über Splits. Alle Beobachtungen eines Organismus bleiben in dessen Split, einschließlich aller Zeiten/Zellen. Überschneidungen einzelner zufälliger Seedorte sind erlaubt; sie machen verschiedene unabhängige h-/z-Felder nicht zum gleichen Organismus.

| σ | Split | h/Seedposition | Pose-RNG | z-RNG | Anzahl |
|---|---|---:|---:|---:|---:|
|0°|Training|225000|225001|225002|24|
|0°|Validation|225100|225101|225102|8|
|0°|Test|225200|225201|225202|16|
|10°|Training|235000|235001|235002|24|
|10°|Validation|235100|235101|235102|8|
|10°|Test|235200|235201|235202|16|

`draw(...,balanced=True)` weist die vier Posen zyklisch zu; Pose-RNG wird in diesem Modus nicht konsumiert. Originalinitialisierung: h mit SD 0,05, Marker +2 in den ersten vier Kanälen am zufälligen Seed. Einmalig θ=(φ+σz) mod 2π, unabhängiges Standardnormalfeld einschließlich Seed, danach starr. σ bezeichnet SD, keine maximale Abweichung. Genau 96 unabhängige Organismen, jeweils einmal bis t=128. h nur bei t=16,32,48,128 gespeichert. Keine 256er-/Langzeitläufe. Labels geometrisch aus Seed/Pose, niemals aus Aktivität oder Vorhersage.

## Probes, festes Budget und Testtrennung

Je σ ein Ridge- und ein MLP-Hauptdecoder, gemeinsam trainiert auf t=32,48,128. Pro Training 24×169×3=12168 Beobachtungen, Validation 4056. Inputs ausschließlich 16 h-Kanäle einer einzelnen Zelle. Kein θ, keine Nachbarn, Positionen, Zeiten, Masken, Logits, Seedmarker oder globale Pose als zusätzliche Inputs. Ein im h selbst vorhandenes Seed-Signal wird selbstverständlich nicht entfernt.

Featuremittelwert/Populations-SD nur aus Trainingsbeobachtungen; SD-Untergrenze 1e-6. Targets u/v unstandardisiert in Zellabständen. Alle Probes einer σ-Gruppe nutzen denselben Standardisierer. MSE minimiert über beide Koordinaten.

- Ridge mit unbestraftem Interzept. Minimiert SSE+α·||w||²; α-Liste {0,01;1;100}, Auswahl ausschließlich nach MSE auf zusammengefasster Validation bei t=32,48,128. Keine Testwahl und kein Refit auf Validation.
- MLP 16→32→32→2, ReLU, Adam LR=0,001, Standard-Adam-Parameter, Batch 512 einschließlich letztem Restbatch. 100 Epochen maximal, Early Stopping bei 10 Epochen ohne Verbesserung der Validation-MSE um mindestens 1e-6; bester Validierungszustand wiederhergestellt. Keine LR-/Architektur-Suche, kein Weight Decay oder zusätzliches Tuning. Probe-Seeds 227000 (0°) und 227010 (10°); Mini-Batch-Permutationsseed jeweils +1. Beide Läufe erreichten 100 Epochen, bestes Modell jeweils Epoche 100. Lernkurven in results.json. Keine Verlängerung trotz weiterhin sinkender Validation.
- Eine zusätzliche Shuffle-Ridge-Kontrolle je σ: Permutation sämtlicher gepoolter Trainingslabels über Zell-/Zeit-/Organismusbeobachtungen, Seed 228000 bzw. 228010. Wahrer Validierungs-/Testtarget bleibt unverändert. Gleiches Standardisierungs-/α-Protokoll. Bloßes Tauschen kompletter Organismen bei identischen lokalen Koordinatengittern würde Labels nicht verändern und wäre keine wirksame Kontrolle.
- Konstante Nullbaseline: Mittelwert der echten Trainingslabels, hier exakt (0,0). Keine Anpassung je Testzeit/Region/Pose.

Insgesamt zwei Ridge-Hauptprobes, zwei MLPs, zwei lineare Shuffle-Kontrollen; die drei vorgegebenen α-Kandidaten je Ridge sind die einzige Hyperparameterwahl. Kein t=16-Decoder. t=16 ist ausschließlich zeitliche Rückwärtsgeneralisierung.

## Kennzahlen und Figur

MAE_u, MAE_v, mittlere euklidische Distanz und R²_u/R²_v zuerst pro Organismus, dann Mittelwert und Stichproben-SD über Organismen (16 insgesamt, vier je Pose). R² je ausgewerteter Region mit deren eigener Zielvarianz; die Nullbaseline wird in Teilregionen dadurch nicht zwingend R²=0 erreichen. Keine Pseudoreplikation über Zellen. `metrics.tsv` enthält alle σ/Zeiten/Probes/Regionen/Posen mit organismusweiser Streuung, `organism_metrics.tsv` die zugrunde liegenden Einzelwerte.

Regionen anhand der vorgeschriebenen F-Maske: 20 Zellen innen und 149 außen. Kein Selektieren der Probe-Trainingsdaten nach diesen Regionen. `formation.tsv` prüft pixelgenaues F bei t=48 und128 separat; keine Behauptung kontinuierlicher Formstabilität aus diesen zwei Zeitpunkten.

Einzige Figur `position_probes.png`: vorab Testorganismus **0** je σ, daher φ=0°, bei t=32 und128; wahr/Ridge/MLP, gemeinsame Achsen und Farbskala. Pfeile wahr→vorhergesagt; Farben wahres u. Keine Auswahl besonders guter Fälle. Die übrigen Orientierungen werden quantitativ dokumentiert.

## Ausführung und Dateien

SSH/Tailscale war beim Start nicht verfügbar. Der begrenzte Pilot wurde deshalb lokal unter Windows mit PyTorch 2.8.0+cpu, zwei CPU-Threads, ausgeführt und war nach rund neun Sekunden vollständig beendet, bevor die Bitte eintraf, auf den Research-PC zu warten. Danach wurde bis zur wiederhergestellten SSH-Verbindung gewartet. Ergebnisse wurden ohne Neuberechnung nach `/home/claus/projects/SymmetricMorpho/22_Relative_Position_Probes` kopiert und dort anhand des Originalcheckpoints und der Dateihashes geprüft. Keine GPU-Belegung durch diesen Pilot. CPU-Realisierungen der Zufallsfelder sind reproduzierbar, aber nicht bitidentisch mit GPU-RNG-Feldern zu erwarten.

`pilot.py` schützt abgeschlossene Ergebnisse gegen Wiederholung. In einer separaten leeren Ergebniskopie mit unveränderter Task20-Nachbarschaft:

```text
python -u pilot.py
python report.py
python manifest.py
python manifest.py --check
```

`report.py` benötigt keine neuen NCA-Rollouts und trainiert keine Probes: Es reproduziert gespeicherte Vorhersagen aus Probegewichten und h, prüft Standardisierung/Einzelmetriken/Aggregate und erzeugt Bericht/Figur. `cohort_sigma*_*.npz`: nur lokale h an vier Zeiten, Pose, tatsächlicher Seed, geometrische Labels und Formbildungsflags. `probes_sigma*.pt`: Standardisierung und ausschließlich Probegewichte; kein neuer NCA-Checkpoint. `predictions_sigma*.npz`: gespeicherte Testvorhersagen. `results.json`: sämtliche aggregierten Ergebnisse, Lernkurven, α-Wahl und Laufzeit. `audit.json`, `verification.json`, `manifest.sha256`: Herkunft und Konsistenz.

Quellaufgaben 1–21 unverändert. Statistische Auslesbarkeit beweist keine kausale Verwendung einer internen Karte. Nach Abschluss STOPP, keine automatische Folgeaufgabe.
