# Task 10 · Winkelregularisierung im Steerable NCA

Das Experiment vergleicht von zufälligen Gewichten aus trainierte F- und J-Modelle. Die Modellgleichungen stammen aus `8_F_Test/model.py`. Die einzige Änderung an `step` ist die optionale Rückgabe des tatsächlich verwendeten Inkrements vor dem Modulo. `reference_train.py`, `evaluate.py`, `targets.py` und `verify.py` übernehmen das Referenzprotokoll, `j_targets.py` die J-Zielmaske aus Experiment 3.

Die Zielpixelzahl in `evaluate.py` wird aus der geladenen Maske bestimmt (F 20, J 21). Beim ersten J-Start wurde eine übernommene feste Zahl 20 erkannt. Dieser Versuch wurde vor Abschluss verworfen und mit demselben RNG-Seed neu gestartet. Die Diagnose und der verworfene Versuch liegen remote in `launch_attempts/J_global_0_r1_validation_ink20`. Ein früher Setupversuch brach vor dem ersten Update wegen eines fehlenden JSON-Imports ab und ist dort ebenfalls separat archiviert.

## Training und Loss

Alle Basistrainings verwenden 6000 Adam-Updates (Lernrate 0,001, Batch 8, Gradientennorm auf 1 begrenzt). Jeder Start hat h-Gaußrauschen σ=0,05, θ=0 und den unveränderten Seedmarker an einem zufälligen Ort. Das Netzwerk erhält ausschließlich seine vorherigen Zustände. Zielmasken werden zur Supervision und gegebenenfalls zur Gewichtung des Strafterms verwendet.

Der Morphologie-Loss wird direkt aus `targets.loss` übernommen. Er nutzt Softplus für Hintergrund- und vierfach gewichtete Vordergrundpixel bei t=32, 36, 40, 44 und 48.

```text
increment = 0.2 * tanh(z_angle)
theta_next = (theta + increment) mod (2π)
penalty = mean((increment / 0.2)^2)    # Batch, Schritte 1–48 und Orte im Strafgebiet
objective = morphology + lambda * penalty
```

Für die lokale Strafe ist das Gebiet die Vierernachbarschaft der Zielmaske einschließlich der Maske selbst, mit Torusrand. Der Nenner zählt die selektierten Zellen über Batch und alle 48 Schritte. Bei positiver Dosis bleibt die gesamte Winkelstrafe im Autograd-Graphen. Bei λ=0 wird die geloggte Winkelstrafe ohne Gradient berechnet und der Optimierer sieht denselben Morphologie-Loss wie in der Referenz. RMS in rad/Schritt ist `0.2 * sqrt(penalty)`. Das Log enthält außerdem den globalen Wert auch bei lokaler Strafe.

Die Validierung verwendet 64 Starts mit Seed 85730 alle 200 Updates, wie im Referenzprotokoll. Die Checkpointwahl maximiert zuerst die Anzahl der Starts mit exakt erhaltener Zielpose t=32…48 und danach den mittleren Soft-IoU in diesem Fenster. Der Langzeittest fließt in diese Wahl nicht ein.

Der F-Pilot verwendet λ ∈ {0, 0,001, 0,01, 0,1, 1} mit Trainingsseeds 105720, 105721 und 105722. J verwendet 105820, 105821 und 105822. Innerhalb einer Figur sind die Initialgewichte und Trainingsstartfolgen je Replikat über Dosen und Strafgebiete gepaart. Die Initialgewichte haben in jedem Run eine separate Prüfsumme. Die lokale λ=0-Kontrolle ist derselbe Lauf wie die globale λ=0-Kontrolle. Das verhindert eine künstliche Verdopplung der Stichprobe.

Erst nach vollständigem F-Pilot werden zwei Dosen für die lokale F-Strafe und die globale und lokale J-Strafe gewählt. Das Entscheidungsskript priorisiert robuste Replikate und geringe reife RMS auf Figur und direktem Rand. Wenn kein anfänglicher Wert bei mindestens einem früh gut formenden Modell die reife RMS einer bewegten Region halbiert, kommen höchstens zwei zusätzliche Pilotdosen hinzu. Die Anpassung verwendet das beobachtete Verhältnis Morphologie-Loss zu Winkel-Loss oder den Übergang zwischen erfolgreichen und erfolglosen frühen Formationen. Die Dosisfindung auf F ist explorativ. J trainiert mit eigenen gepaarten Seeds.

## Langzeittest und Zusatzkontrollen

- 256 separate Teststarts pro Checkpoint, Seed 105740 und gleiche Batchaufteilung für alle Modelle. Morphologie je Schritt t=0…4096 mit Fehlpixeln, Soft-IoU, erster exakter Formation, erster anschließender Abweichung und erster Wiederherstellung. Ein Netzwerk zählt als robust, wenn mindestens 95 % der Starts ihre Form ab erster exakter Formation durchgehend bis t=4096 erhalten.
- Auf 64 zusätzlichen Kalibrierstarts (Seed 105741) wird entschieden, ob alle Läufe einer Figur eine einheitliche Langzeiterweiterung erhalten. Sie wird ausgelöst, wenn keine λ=0-Kontrolle bei mindestens 90 % dieser Starts bis 4096 durchgehend exakt bleibt. Das Erweiterungsprotokoll übernimmt Phase A des Task-3-Stufenplans mit (64, 400, 0,0002), (96, 500, 0,0002), (128, 900, 0,00012) für Horizont, Updates, Lernrate und je Stufe frischem Adam. Die jeweilige Winkelstrafe mittelt über den gesamten Horizont. Basis und Erweiterung werden separat ausgewiesen. Die Auswahl verwendet eigene Validierungsstarts (105743) und priorisiert stabil seit t=32 bis 512, 256, 128 und 96 nach der frühen 90-%-Hürde. Falls kein Kandidat die Hürde nimmt, ist die Auswahl anhand derselben Langzeitordnung als solche am 48er-Wert nachvollziehbar. Die optionale Task-3-Poolphase ist nicht Bestandteil dieser gemeinsamen Erweiterung.
- Für die ersten 16 gepaarten Teststarts eines jeden Checkpoints werden im Fenster t=1024…4096 θ und h auf jedem Update gemessen. Regionen sind Figur, erster Außenrand, Torusabstand 2–7 und ≥8. `dynamics.npz` enthält tatsächliche prämodulare Winkel-RMS, zirkuläre Geschwindigkeit und Exkursion, FFT-Peak und relative Phasoren, Nachbarbindung, 16D-Streuung und Schrittänderungen, PCA, Readout, h-Gradient, Sättigung sowie verzögerte Korrelationen aller h-Kanäle und der ersten drei dynamisch zentrierten h-PCs mit cos(θ), sin(θ) und Δθ. Der h-Gradient verwendet den RMS über beide toroidalen Vorwärtsdifferenzen und 16 Kanäle. Für zwei Starts ist zusätzlich eine 9216D-Zeit-PCA im 16-Schritt-Raster gespeichert. Das gleiche Fenster wird auch bei instabilen Modellen ausgewertet. `test.json` verknüpft jedes Resultat mit dem Checkpoint-Hash und nennt die Zahl durchgehend exakter Dynamikstarts.
- Als strenges operationales Maß der Winkelruhe dienen simultan RMS(Δθ) ≤ 0,001 rad/Schritt und maximal 0,1 rad entfaltete Exkursion jeder beobachteten Zelle im reifen Fenster, einmal für Figur plus Rand und einmal für das gesamte Gitter ausgewiesen. Die Bedingung über Exkursion verhindert, dass eine über das Fenster akkumulierte langsame Rotation als stationär gilt.
- Für jedes Glyph und jede verfügbare Gruppe Kontrolle, globale oder lokale Strafe geht höchstens ein robustes Modell mit möglichst kleiner reifer Figur/Rand-RMS in die Freeze- und Pulsversuche. 32 weitere gepaarte Starts (Seed 105745) werden ab t=512 für 512 Schritte verglichen. +90° und +180° wirken jeweils am Ort mit größtem h-Gradient auf der Figur und am direkten Rand. h und sichtbare Form sind beim Eingriff gleich. Die freeze-Variante lässt h normal weiterlaufen. Analysiert werden Formfehler und gepaarte h-, θ- und Logitantworten je Region.
- Zusätzlich kontrastieren `causal_base.py` und `freeze_long.py` zwei robuste F-Basismodelle mit stark unterschiedlicher Schritt-RMS. Der zweite Test verfolgt dieselben gepaarten Kontroll- und Freeze-Starts bis (t=4096). Diese Auswahl dient der explorativen Charakterisierung individueller Lösungen.

## Ausführung und Dateien

In einer Python-Umgebung mit CUDA-PyTorch 2.5.1, NumPy und Matplotlib aus dem Projektordner ausführen. Der Research-GPU-Lauf verwendet die zugewiesene physische GPU 1 via UUID. Die Trainingsprozesse arbeiten in persistenten tmux-Sitzungen.

```text
python -Bu pilot.py
python -Bu experiment.py
# Zusätzliche F-Basisassays ausführen, sobald deren Testarchive vorliegen:
python -Bu causal_base.py
python -Bu freeze_long.py runs/F_global_0.001_r3 runs/F_local_1_r1
python -B summarize_dynamics.py
python -B report.py
python -B verify_results.py
```

`pilot.py` prüft zuerst bitgenaue Gleichheit der λ=0-Verluste und -Gewichte zum Original auf acht gepaarten CUDA-Graph-Updates und prüft, dass beide Strafvarianten an einem künstlich erzeugten Modulo-Übergang korrekte Inkremente und Gradienten liefern. Das Abschlusskennzeichen des Piloten betrifft nur das Training. `experiment.py` testet zuerst den F-Pilot und führt dann Auswahl, regionale Versuche, J, eventuelle Erweiterungen und gepaarte Eingriffe aus. Erst `runs/experiment_complete` kennzeichnet den Abschluss. `report.py` erzeugt aus vorhandenen Läufen den Ergebnisbericht, die Auswertungstabelle und die Grafiken. Bei einem Zwischenstand kennzeichnet der Bericht fehlende Tests.

| Pfad | Inhalt |
|---|---|
| `runs/<Figur>_<Strafe>_<Dosis>_r<N>/` | Konfiguration, Initialgewichts-Hash, Validierung und geloggte Morphologie-/Winkelverluste, beste und letzte Gewichte und SHA-256, Testdaten und gegebenenfalls kausale Daten |
| `runs/dose_selection.json` | Pilotergebnisse, gegebenenfalls adaptive Dosen und gewählte Gruppen |
| `runs/*_long_protocol.json` | Entscheidung über die optionale gemeinsame Erweiterung |
| `runs/manifest.json` | Vollständige Liste der Basis- und ausgewerteten Checkpoints |
| `ERGEBNISSE.md`, `auswertung.tsv`, PNGs | Replikatbericht, regionale Zahlen, Trainings- und Vergleichsgrafiken |
