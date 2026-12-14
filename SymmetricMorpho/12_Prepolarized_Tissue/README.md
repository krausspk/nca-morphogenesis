# Task 12 · Morphogenese in einem vorpolarisierten Gewebe

Das Experiment verwendet ausschließlich perfekte gemeinsame Anfangspolarität. Alle Zellwinkel einschließlich des Seedwinkels starten mit demselben pro Organismus zufällig gezogenen φ aus {0°,90°,180°,270°}. Die ursprünglichen Winkelupdates bleiben aktiv. Der Readout erhält weiterhin nur h.

Ausgeführt wurden zwei unabhängige Trainings mit jeweils 4000 Updates. Beide lernten die vier vorgegebenen Posen im frühen Fenster. Der erste Lauf verlor danach ein Pixel und erhielt gemäß Kriterium keinen großen Langzeittest. Der zweite Lauf bestand mit 128/128 neuen Starts bis t=4096, davon 32/32 je φ. Sein ausgewählter Checkpoint `runs/F_r2/best.pt` stammt von Update 3600 und hat SHA-256 `ac67e37f662868b4f3e924b3d1d9b5b651b1fbd5896f07a788b6f05f456b6510`. Alle Gewichte wurden im vorliegenden Versuch neu trainiert.

## Modell, Anfangszustand und Ziel

`model.py` und `targets.py` sind bytegleiche Kopien aus `8_F_Test`. Das NCA arbeitet auf einem 24×24-Torus mit vier direkten Nachbarn, 16 h-Komponenten und θ, MLP 64→64→17, begrenztem h-Update und linearem 16→1-Readout. Es besitzt 5282 Parameter. Zusätzliche Winkelkopplung, Winkelmuster, Winkelstrafe und weitere Eingaben wurden nicht ergänzt.

Die Initialisierung in `protocol.draw` ruft die ursprüngliche Funktion `model.initial(...,"fixed")` auf. Sie erzeugt unabhängiges h-Gaußrauschen σ=0,05, einen gleichverteilten Seedort und den ursprünglichen Marker +2 in den ersten vier h-Kanälen der Samenzelle. Ein separater Generator zieht die gemeinsame Anfangspolarität. Dadurch wird der h-/Seed-Zufallsstream durch die Poseziehung nicht verändert.

`protocol.prescribed` wählt vor dem Rollout genau eine der archivierten 20-Pixel-F-Zielmasken anhand von φ aus. Der ausgewählte Index und die Seedposition werden für das Ziel, niemals als Netzeingaben verwendet. Die lokalen Zellzustände h und θ sind die einzigen Eingaben der Updatefunktion.

Positive Vierteldrehungen verwenden die Konvention

```text
relative Offsets       (dr, dc) -> (-dc, dr)
ganzer 24×24-Seedort    (r, c)   -> (23-c, r)
Winkel                 theta    -> (theta + pi/2) mod 2pi
Gitterbild             torch.rot90(k=1, dims=(1,2))
```

Die target-Offsets rotieren um denselben Seedanker, auch wenn die Figur über den Torusrand reicht. `audit.py` prüft alle 576 Seedorte, alle vier Ausgangsposen und alle vier gemeinsamen Vierteldrehungen. `00_target_rotation.png` zeigt die vollständigen Zielmasken mit eingezeichnetem Seedanker.

## Vorgeschriebener Loss und Training

Der Morphologie-Loss ist die ursprüngliche Softplus/BCE-Definition mit Vordergrundgewicht 4. Die explizite Ein-Pose-Implementierung in `protocol.morphology_loss` lautet

```python
base = softplus(logits).mean(dim=1)
foreground = 4 * softplus(-logits).mean(dim=1)
objective = ((1-target) * base + target * foreground).mean((-2,-1)).mean()
```

Die Zeitachse enthält ausschließlich t=32,36,40,44,48. Es wird an keiner Stelle über mehrere Zielposen minimiert. Der Audit vergleicht diesen Loss bitgenau mit dem ursprünglichen Loss für eine einzelne Zielmaske.

Adam verwendet Batch 8, Lernrate 0,001, Gradientennormbegrenzung 1 und die ursprünglichen h-/θ-Gleichungen. Pro Trainingsbatch zieht jeder Organismus seine Pose unabhängig gleichverteilt. Die tatsächlichen kumulierten Anzahlen je Pose werden geloggt.

Trainingsseeds sind 125720 und 125721. Der h-/Seed-Generator verwendet jeweils Trainingsseed+1.000.000, der Posegenerator Trainingsseed+2.000.000. Die frühe Validierung hat Seed 125730 und 64 feste Starts mit 16 Organismen je φ. Sie läuft über alle Phasen auf demselben Datensatz alle 300 Updates sowie am Stufenende. Dadurch bleibt die Checkpoint-Auswahl zwischen Pilot und Fortsetzung unverändert. Vorrang hat die Anzahl durchgehend pixelgenau korrekter vorgeschriebener Posen t=32…48, danach der gleich gewichtete mittlere Soft-IoU.

Der erste Lauf endet zunächst bei 1500 Updates. Nur die geprüfte `continue_r1.json` erlaubt die Fortsetzung bis 4000 aus dem vorhandenen Zustand. `replicate_decision.json` begründet den zweiten unabhängig initialisierten Lauf. Auch er stoppt zuerst bei 1500, bevor `continue_r2.json` die Fortsetzung erlaubt. Es existiert keine automatische 6000er- oder Langzeit-Nachtrainingsstufe.

`resume.pt` und `state_1500.pt` / `state_4000.pt` enthalten Modell, Adam-Momente, Updatezähler, Historie, Poseanzahlen und alle benötigten Generatorzustände. NumPy-Zustände sind als primitive Werte gespeichert, um NumPy-1/2-Pickle-Probleme zu vermeiden. Graph-Warmup und Capture werden vollständig zurückgesetzt und verbrauchen keine Trainingsdaten. Zufällige Anfangszustände werden außerhalb des deterministischen CUDA-Graphs erzeugt. Eager-/Graph-Gleichheit und Wiederaufnahme werden im Audit numerisch geprüft.

## Stufenweise Tests und Erfolgsmaße

Zuerst werden 64 neue Testorganismen (Seed 125740, 16 je φ) bis t=128 geprüft. Alle Posen haben neue h-Rauschfelder und zufällige Seedpositionen. Der 512-Test verwendet gegebenenfalls dieselben Starts, aus den bei 128 gespeicherten h-/θ-Zuständen weitergeführt. Er ist nur zugelassen, wenn mindestens 32/64 bis t=48 korrekt formten und seither bis 128 durchgehend exakt blieben. Erst mindestens 48/64 solche durchgehend exakten Starts bis 512 erlauben den separaten Test bis 4096 mit 128 neuen Starts (Seed 125741, 32 je φ).

Formation bedeutet mindestens eine pixelgenau korrekte Form in der vorgeschriebenen Pose bis t=48. Durchgehende Erhaltung verlangt seit der ersten exakten Formation null Fehlerpixel in jedem Schritt. Spätere erste Formation, erste Abweichung, Erholung, Endexaktheit und Soft-IoU werden zusätzlich aufgezeichnet. Die bedingte Erhaltungskurve verwendet nur bis t=48 korrekt gebildete Starts und nennt ihren Nenner. Die Diagnose der bestpassenden der vier Zielmasken wird getrennt gespeichert und beeinflusst weder Loss, Checkpointwahl noch Erfolgsquoten.

Die vollständige geometrische Äquivarianzprüfung rotiert h-Rauschfeld, Seedposition, θ und Ziel gemeinsam. Ein Wechsel von φ bei unverändertem konkretem h-Rauschen ist für sich allein kein paarweise gedrehter Anfangszustand.

## Kompakte Dynamik

`dynamics.py` beobachtet pro Netzwerk vier zusätzliche Organismen, einen je φ, von t=0…512 und misst das Fenster 256…512. Für bestätigte langfristig stabile Modelle wird zusätzlich 1024…4096 gemessen. Der Diagnostikseed ist 125744. Sämtliche Kennzahlen werden pro unabhängig trainiertem Modell und mit ausgewiesenem Morphologiestatus berichtet.

Regionen sind Figur (20 Zellen), direkter Außenrand (39), Abstand 2–7 (244) und Abstand ≥8 (273), jeweils nach Manhattan-Torusdistanz zur Zielmaske. Zur Statistik und zu den ausdrücklich gekennzeichneten kanonischen Karten wird zuerst der Seed zum Ursprung verschoben, dann die gemeinsame Zielvierteldrehung rückgängig gemacht und φ von θ abgezogen. Die Formationsbilder und die Abbildung der tatsächlichen θ-Snapshots verschieben nur den Seed und behalten die ursprüngliche Pose.

Gemessen werden h-RMS je Kanal und Zelle, h-Schritt-RMS, zentrale Viernachbargradienten, lokale 16D-PCA/Participation Ratio, Logit-Streuung sowie Readout- und h-Sättigung. Ausgewählte Spektren verwenden ein Hann-Fenster nach linearer Detrendierung und die nächste Zweierpotenz der Fensterlänge als FFT-Länge. Autokovarianzen werden bis maximal einem Viertel der Fensterlänge ausgewertet. Nahezu konstante Signale (RMS <10⁻⁵) sind für die Autokorrelation maskiert.

Die Winkelanalyse enthält zirkuläre Schrittänderungen, entfaltete Netto-Umdrehungen, Exkursion, RMS, räumliche Resultanten und zeitliche Bindung an die direkten Nachbarwinkel. Eine θ-Periode wird nur für sin(θ)-Signale mit SD ≥0,01 und mindestens zwei Zyklen im Fenster ausgewiesen. Readout-Sättigung bedeutet p<0,01 oder p>0,99, h-Sättigung |h|>3,8. h-/PC1-Korrelationen mit cos θ, sin θ und Δθ werden für Lags −38,−16,−8,0,8,16,38 gemessen, nahezu konstante Signalpaare maskiert.

Die lokale Nachbarbindung verwendet zwei gerichtete positive Gitterachsen und zählt so jede ungerichtete Nachbarschaft einmal. Der jeweilige Ursprungsort ordnet eine Kante der Region zu. Dadurch sind auch Kanten über eine Regionsgrenze enthalten. Für jede Kante wird der Betrag des zeitlichen Mittels von exp(i(θ_Nachbar−θ_Zelle)) gebildet und anschließend regional gemittelt. Zeitmittlere Winkelrichtungen in den Karten sind bei zirkulärer Konzentration R<0,1 maskiert.

Vollständige 16D-Zellzeitreihen sind für 20 ausgewählte Zellorte und vier Organismen gespeichert. Eine vollständige Gittertrajektorie wird nur für ein Beispiel gespeichert, im langen Fenster mit Zeitstride 16. Es gibt keine vollständige Vollgitter-Zeitspeicherung aller Teststarts.

## Reproduktion

Die Rechnungen liefen mit PyTorch 2.5.1+cu118 auf der für Claus vorgesehenen physischen GPU 1 des Research-GPU-Servers. Die GPU wurde seriell genutzt. Zeit pro Update und belegter CUDA-Peak stehen pro Validierungsereignis in der Historie. SHA-256-Prüfsummen aller gespeicherten Checkpoints liegen im jeweiligen Laufordner. Exakte Float32-Reproduktion setzt dieselbe Bibliotheks- und Geräteumgebung voraus.

```text
python -Bu audit.py
# Audit und Smoke-Daten sichten
python -Bu train.py --replica 0 --end 1500 --stage pilot
# Pilot sichten und continue_r1.json dokumentieren
python -Bu train.py --replica 0 --end 4000 --stage main
python -Bu evaluate.py runs/F_r1 --end 128
# Zweiten Lauf nur nach replicate_decision.json starten
python -Bu train.py --replica 1 --end 1500 --stage pilot
# Pilot sichten und continue_r2.json dokumentieren
python -Bu train.py --replica 1 --end 4000 --stage main
python -Bu evaluate.py runs/F_r2 --end 128
# Nur bei erfülltem Testkriterium
python -Bu evaluate.py runs/F_r2 --end 512 --continue-from 128
python -Bu evaluate.py runs/F_r2 --end 4096 --samples 128 --seed 125741
python -Bu measure_selected.py
python -B report.py
python -B verify_results.py
```

Die vorhandenen Ausgabedateien bleiben beim Auswerten gegen ihren Checkpoint-Hash geprüft. Für vollständige neue Trainingswiederholungen einen leeren Laufordner oder eine separate Kopie dieses Experiments verwenden. Die tatsächlichen Fortsetzungs- und Testentscheidungen stehen in den JSON-Dateien auf Ordnerebene. `completion.json` dokumentiert die ausgeführten Budgets sowie die ausgelassenen optionalen Stufen J, Winkelstrafe und Langzeit-Finetuning.

| Datei | Inhalt |
|---|---|
| `runs/F_r*/config.json`, `history.json`, `best.json` | Konfiguration, alle Trainings-/Validierungsereignisse, ausgewählter früher Checkpoint |
| `runs/F_r*/test_*.npz`, `test_*.json` | Pro-Start-Fehler und Soft-IoU, Posefehler zur Diagnose, Anfangs-/Endzustände, Bildbeispiele, getrennte Vier-Pose-Quoten |
| `runs/F_r*/dynamics_*.npz` | Regionale Karten, alle 16 Kanalmetriken, PCA, Spektren, Winkelperioden und Kopplung |
| `runs/F_r*/traces_*.npz` | h/θ-Zelltrajektorien aller vier Beispielorganismen, kanonisch ausgerichtet |
| `ERGEBNISSE.md`, `test_quoten.tsv`, `dynamik.tsv` | Befunde und numerische Tabellen pro Trainingsreplikat und Orientierung |
