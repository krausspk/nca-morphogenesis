# Task 9 · Reverse-Engineering des F-NCA

[ERGEBNISSE.md](ERGEBNISSE.md) enthält die Befunde und den Vergleich mit dem J. Die acht Hauptabbildungen liegen direkt in diesem Ordner. Zusätzliche Kanal-, Autokorrelations- und PCA-Abbildungen liegen in `runs/observation`.

## Modell und Reproduktion

`phase_b.pt` ist eine bytegleiche Kopie des F-Checkpoints aus `8_F_Test/runs/formation_v1/control/best.pt`. SHA-256: `b2cc7d69e91983963ca7c90e44b6cb3b0e2ce3881b82b3c79838d06fb7a68a59`. `model.py` und `targets.py` sind bytegleiche Kopien aus `8_F_Test`. Das deterministische Modell hat vier direkte Nachbarn auf einem 24×24-Torus, 16 h-Kanäle, ein dynamisches θ und einen linearen Readout. Es wurde kein Optimierer aufgerufen.

Die Rechenläufe nutzten PyTorch 2.5.1 mit CUDA 11.8 auf der für Claus vorgesehenen GPU am Research-GPU-Server. `--capture` verwendet CUDA Graphs, `--fused` verlagert dieselbe Wahrnehmungsoperation in einen CUDA-Kernel mit NVRTC. Auf zwei gepulsten F-Ankern stimmten h und θ bei 32 aufeinanderfolgenden Updates bitgenau mit `model.step` überein. Das Protokoll liegt bei den Laufdaten. Die Abbildungen lassen sich mit NumPy, Matplotlib und Pillow lokal neu erzeugen.

Aus diesem Ordner in einer Umgebung mit PyTorch, NumPy und Zugriff auf eine CUDA-GPU ausführen. Für Wiederholungen leere Ausgabepfade verwenden.

```text
python -Bu experiment.py runs/observation --samples 256 --capture
python -Bu sweep.py runs/pilot --capture --fused --samples 8 --follow 1024
python -Bu sweep_analysis.py runs/pilot --pilot
python -Bu pipeline.py
python -B audit.py
python -B example_diagnostics.py
python -B figures.py
```

`pipeline.py` prüft die Pilotentscheidung, führt den 32-Start-Sweep aus und berechnet Winkel-, Patch- und h-Interventionen sowie die aggregierte Beobachtungsanalyse. Für die Vergleichsabbildung liegen die Task-5-, Task-6- und Task-7-Archive im übergeordneten Projekt. `figures.py` arbeitet auf den archivierten Messungen. Alle Verfahren verwenden zufällige Seedpositionen, h-Start-Rauschen σ=0,05 und θ=0. Generator-Seeds sind 95740 (Beobachtung), 95741 (A-Bootstrap), 95742 (Interventionsanker), 95743 (B-Bootstrap), 95744 (h-Zufallsrichtungen). Winkelpilot und Hauptscan verwenden denselben Generator-Seed bei unterschiedlichen Batchgrößen, der Pilot ist keine unabhängig randomisierte Replikation.

## Dateien und Messdefinitionen

| Pfad | Inhalt |
|---|---|
| `runs/observation/stats_*.npz` | Pro Start und Ort Statistik aus jedem Zeitschritt t=1024…4096. Kanalweise Mittel, Varianz, RMS-Schrittänderung, Drift und Spektren, Readout, Winkel-, Lag-, PCA- und Formdaten. `id`, `pos`, `first`, `errors` und `soft_iou` beziehen sich auf die jeweiligen Starts. |
| `runs/observation/example_*.npz` | Zwei vorab ausgewählte vollständige Trajektorien von h und θ, t=256…4096. h hat die Achsen Zeit, seed-relativer Ort, Kanal. |
| `runs/observation/example_diagnostics.json` | Vergleich der 9216D-Zeit-PCA über vier Fenster und Lag-Korrelationen der ersten drei h-PCs mit den drei Winkelsignalen. |
| `runs/observation/summary.json` | Regionsstatistik mit organismusweisen 95-%-Bootstrapintervallen, PCA-Fenster, Rückkehr, Spektren und Kopplung. Das geerbte Feld `task6` bezeichnet die Analyse mit dem F-Winkelscan. Die Felder zum spektralen Referenzband 38,5 Schritte verwenden bewusst die Vergleichsfrequenz des J. |
| `runs/pilot`, `runs/sweep` | Pilot und Vollscan. `anchors.npz` enthält Anker h/θ, Positionen, lokale h-Kovarianzen und Kontrollverläufe. `layout.json` enthält die Reihenfolge. Die Rohblöcke enthalten Morphologie je Ort×Organismus und über Starts summierte, gepaarte Radialantwort je Ort. |
| `runs/interventions` | Repräsentative h-Pulse, 2×2-Patches, h-/θ-/Logit-Antworten je Ort und Start sowie vollständige gepaarte h-/θ-/Logit-Beispiele. In den Beispielverläufen sind die beiden Zweige Kontrolle und Puls in dieser Reihenfolge gespeichert. |

Ortsindex = 24 × Zeile + Spalte in seed-relativen Toruskoordinaten. Die Regionen bestehen aus F (20 Zellen), Rand (39), Abstand 2–7 (244) und Abstand ≥8 (273) nach Manhattan-Distanz auf dem Torus. Die Form ist exakt, wenn alle 576 binären Pixel dem Ziel entsprechen. Soft-IoU verwendet Sigmoid-Wahrscheinlichkeiten.

Winkelschritte sind zirkuläre Differenzen. Positive und negative Rotoren werden ab einer Netto-Umdrehung in der jeweiligen Richtung gezählt, begrenzte Verläufe bei einer entfalteten Spannweite unter (2\pi). Die zirkuläre Varianz ist (1-|\langle e^{i\theta}\rangle|). Phasenkohärenz wird paarweise zwischen Nachbarn und relativ zu einer festen weit entfernten Zelle gemessen. Periodenschätzungen trennen die mittlere Rotationsgeschwindigkeit von FFT-Peaks. Das h-Spektrum entfernt einen linearen Trend, verwendet ein Hann-Fenster und 4096 FFT-Punkte. Die Aktivitätsschwelle für h beträgt (10^{-5}). PCA unterscheidet zellweise Kovarianz, global bzw. zellweise zentrierte Organismenkovarianz und Zeit-PCA vollständiger 9216D-Gitterzustände im 16-Schritt-Raster. Die Participation Ratio ist (1/\sum_i p_i^2) für Varianzanteile (p_i).

Ein Eingriff erfolgt bei t=512. In den Morphologiedaten stehen die sieben Spalten für ersten Fehler, Fehlerzahl am Ende, maximalen Fehler, kumulierten Fehler, erste Wiederherstellung, mittlere Soft-IoU und minimale Soft-IoU. Der Wert −1 bedeutet, dass das Ereignis im Beobachtungsfenster ausblieb. Die Antwortmessung speichert nach 1, 8, 32, 128, 256 und 512 Schritten das RMS der h-Differenz pro Kanal sowie mittlere absolute zirkuläre Winkel- und Logitdifferenzen zur gepaarten Kontrolle. Die Einteilung verwendet die Torusschalen 0–11 und ≥12 um den Ort bzw. den nächsten Patchpunkt. In `response_site` stehen Ort und Startzahl je Block, `response_sum` enthält deren Summen.

Die h-Pulse liegen im Orthogonalraum des normierten Readout-Vektors. Beide Richtungen werden auf Einheitslänge normiert. Die Stärke ist Faktor 1 oder 4 mal das Maximum von 0,1 und der Wurzel aus der Spur der lokalen h-Kovarianz t=256…512. Die PCA-Richtung stammt aus der projizierten Kovarianz. Ihr betragsgrößter Koeffizient hat positives Vorzeichen. Die normalverteilte Zufallsrichtung wird deterministisch durch Generator-Seed, Organismus-ID und Ortsindex festgelegt. Die Ausweitung auf alle restlichen F- und Randorte war an mindestens einen binären Formfehler im Pilot geknüpft.
