# Einzelzell-Sensitivität der Winkel

Verwendet wird ausschließlich der archivierte Phase-B-Checkpoint mit
SHA-256 `9f1a45a1cd764ba993639db087adc08d2e87638f5cc95f50d4dec6bcbeb5844f`.
`model.py`, `targets.py` und der Checkpoint wurden aus Experiment 5
kopiert. Das Modell bleibt ein 24×24-Torus mit 16 skalaren
Zustandskanälen und einem Winkel je Zelle. Die Auswertung läuft ohne
Gradienten und ohne Training.

## Anker und Verzweigungen

Mit PyTorch-Seed 65740, Anfangswinkeln 0, Gaußrauschen σ=0,05
und zufälliger Seedposition werden die Starts bis Schritt 512
entwickelt. Der sichtbare Zielort und die Seedaktivierung
entsprechen Experiment 5. Einschluss verlangt ein exakt
ausgebildetes J bei 512 und durchgehende Exaktheit seit der
ersten exakten Bildung. `anchors.npz` speichert h, θ, Seedposition,
binär sichtbare Form über die gespeicherten Wahrscheinlichkeiten,
Einschlussstatus und Kontrollzeitreihen. Kontrolle und SHAM
werden aus den vollständigen Ankern simuliert. Eine Winkeloperation
um +0 an der fernsten Referenzzelle muss über die gesamte
Fortsetzung bitgleich mit der Kontrolle sein.

Je Impulsgröße (+90°, +180°), seed-relativer Zelle und geeignetem
Start wird aus dem gepaarten Anker ausschließlich der eine Winkel
modulo 2π verändert. Die Belegung aller anderen Winkel und der
16D-Zustand bleiben erhalten. Die Logits werden direkt vor und
nach dem Impuls explizit auf Bitgleichheit geprüft. Der erste
Folgeschritt nimmt mit der unveränderten dynamischen Regel auch
das freie Winkelupdate wieder auf.

Die lineare Zellnummer ist `24*Zeile + Spalte`. `move` übersetzt
seed-relative Zellindizes modulo 24 in absolute Indizes. Die
Darstellung verschiebt den Seed anschließend in die Gittermitte.
Die weiße Kontur markiert das J und die dünne türkisfarbene Kontur
den äußeren Rand der vereinigten J- und Nachbarzellen.

## Horizonte, GPU und Prüfung

Im Pilot wurden acht Starts und alle 576 Zellen mit beiden Pulsen
bis 1.024 Schritte nach dem Eingriff gerechnet. Die Metriken wurden
nach 512 und 1.024 Updates gespeichert. Der Pilot zeigte zwischen
den beiden Endpunkten keine zusätzlichen erstmaligen Formverluste
oder Wiederherstellungen und identische Endexaktheitszahlen. Daher
folgt der Hauptlauf mit 256 Starts, allen 576 Positionen und 512
Updates nach dem Eingriff, insgesamt 294.912 Verzweigungen.
Pilot und Hauptlauf nutzen denselben protokollierten Seed mit
unterschiedlichen Batchformen für die erste Ziehung.

Die Berechnung läuft auf Research-GPU, physischer GPU 1, mit
PyTorch 2.5.1+cu118 aus `~/projects/Morphogenesis/.venv`.
Die Teilverläufe werden als CUDA-Graph wiederholt. Die optionale
GPU-Fassung bündelt den unveränderten Wahrnehmungsstencil in einem
NVRTC-Kernel ohne Fused Multiply-Add. MLP, Readout und Zustandsupdate
verwenden weiterhin die archivierten Operationen. Der Benchmark
prüft beide Implementierungen über 256 Schritte auf bitgleiche
vollständige Zustände und über 128 gepulste Schritte auf
bitgleiche Metriken bei Batches 128, 256, 512 und 1.024.
Der Hauptlauf nutzt 1.024 Verzweigungen pro Batch. Während der
Pulsauswertung werden je Verzweigung nur der aktuelle Zustand und
die laufenden Statistiken gehalten. Abgeschlossene Blöcke werden
atomar gespeichert und können für einen Wiederanlauf genutzt werden.

## Auswertung

Formfehler sind falsche Pixel bei Schwelle 0,5. Zeit 0 bezeichnet
den Moment des Eingriffs. `first_error` und `first_recovery` enthalten
die Zeit seit Impuls oder −1 für ein nicht beobachtetes Ereignis.
`integrated_error` summiert die Pixelfehler über alle Folgeschritte.
Die Heatmap für Erholungswahrscheinlichkeit ist bedingt auf
mindestens einen Fehler. Unbedingte Erholungswahrscheinlichkeit,
Erhalt ohne Zwischenfehler, exakte Endform und mittlere bzw.
minimale Soft-IoU stehen ebenfalls in den Daten. Die Karte der
Latenz verwendet nur betroffene Starts. Vollständig zensierte
Positionen sind grau, teilweise zensierte sind an der zugehörigen
Ausfallrate und in `censored_count` erkennbar.

Die vor dem Eingriff gemessenen Korrelate verwenden t=256–512.
Die kürzesten Differenzen benachbarter Zeitpunkte entfalten θ
eindeutig, da jeder Schritt auf 0,2 rad beschränkt ist. Die
Auswertung benutzt die mittlere signierte und absolute Änderung,
die zirkuläre Winkelstreuung 1−R sowie die Phasenbindung an die
fernste seed-relative Zelle. Für die Orientierungskorrelationen
werden Cosinus und Sinus der zirkulären Mittelwinkel mit der
jeweiligen Resultantenlänge gewichtet. `gx`, `gy`, ihr gemeinsamer
RMS und der Laplace-Term werden gemäß der Wahrnehmungsregel pro
Zeitschritt berechnet und zeitlich gemittelt.

Als ergänzende Diagnose wird der RMS-Unterschied der 16D-Antwort
beim ersten regulären Update nach dem Puls bestimmt. Für diesen
einen Schritt lässt sich jede Zellantwort gleichzeitig berechnen:
Die Regel liest nur das alte h-Feld und den Winkel der jeweiligen
Zelle. Der Code vergleicht diese Auswertung mit einem isolierten
Puls. Alle weiteren Schritte des eigentlichen Sweeps verwenden
ausschließlich einzelne Impulse.

Die Regionen sind J (Torusabstand 0), direkter Rand (1),
weitere Umgebung (2–7) und ferner Hintergrund (≥8). Es werden
deskriptive Spearman-Korrelationen über feste Positionen und
getrennt für Abstand ≤3, J und Rand berichtet. Es gibt keine
Signifikanztests mit Zellen als unabhängigen Replikaten.
Regionale 95-%-Bootstrapintervalle stammen aus 2.000 Ziehungen
ganzer Seed-Organismen (NumPy PCG64, Seed 65741), wobei je
Organismus alle Positionen gemeinsam gezogen werden. Sie beziehen
sich auf die Variation über Starts bei diesen festen Positionen.

## Reproduktion

```sh
python experiment.py runs/pilot_v1 --capture --samples 8 --follow 1024
python analyze.py runs/pilot_v1 --pilot
python benchmark.py
python experiment.py runs/main_v1 --capture --fused --batch 1024
python analyze.py runs/main_v1
python plot_results.py runs/main_v1
python examples.py runs/main_v1
```

`config.json` enthält Parameter und Hash. In den NPZ-Blöcken stehen
die Verzweigungen je Puls zuerst nach seed-relativem Zellindex und
dann nach aufsteigender geeigneter Start-ID. `layout.json` nennt die
Achsen und ausgeschlossene IDs. `summary.json`, `maps.npz` und
die Beispielarchive sind abgeleitete Daten.
