# Task14 · Frozen Polarity

Inferenzexperiment ohne Training. Der erfolgreiche Task11-B-Checkpoint, Update3600, wird unverändert mit `SteerableNCA('B')` geladen. Seine Winkel sind während der gesamten Entwicklung eingefroren, hier jeweils auf einer gemeinsamen Polarität φ∈{0,π/2,π,3π/2}. Ergebnis: **64/64** neue Starts bilden das korrekte F bis48 und erhalten es seit erster Bildung durchgehend bis128, **16/16 je φ**. Damit greift die Stoppregel; alle Trainings- und Langzeitstufen entfallen.

## Herkunft und Gleichungen

`model.py` ist byteidentisch zu `11_Angle_Ablation/model.py`. `archived_b.py` ist eine zweite byteidentische Archivkopie zur numerischen θ=0-Referenzprüfung; keine neue Modellvariante. 24×24-Torus, vier Nachbarn,16D-h, MLP64–64–17 und linearer h-Readout bleiben unverändert. Die B-Rückgaberegel lautet exakt `next_theta = theta`. Der zuvor im Original berechnete Winkelvorschlag wird verworfen; er verändert weder Winkel noch h. Keine Winkelupdates werden auf den Zustand angewendet.

`source_B.pt` ist die kleine byteidentische Kopie des Task11-B-Checkpoints `runs/F_B_r1/best_comparison.pt`, SHA-256 `afa6ca847aa3172accb286702cf064fb65705a44d59ebc550216ce28eea81fcf`. `provenance.json` enthält Quellpfade und SHA-256 sämtlicher übernommenen Dateien. `targets.py` und `protocol.py` stammen unverändert aus Task12; die dortige Best-of-four-Trainingshilfsfunktion wird **nicht** benutzt. In Task14 findet keinerlei Optimierung statt. Alle alten Ordner bleiben unangetastet.

h startet mit unabhängigem Gaußrauschen σ=0,05. Zufälliger Seedort, +2 in den ersten vier h-Kanälen. Alle576 Winkel starten bitgleich mit φ. Nur h und das vorhandene θ-Feld sind NCA-Eingaben; Zielmasken und Seedkoordinaten dienen ausschließlich der Auswertung. Keine zusätzliche Polaritätseingabe, kein Winkelrauschen.

## Audit, Test und Stopp

`experiment.py` führt zunächst Quellhash-/Ladeprüfung, bitgleichen48-Schritt-Vergleich zur archivierten B-Implementierung bei θ=0, exhaustive Zielrotation für alle576 Seedorte und vier Posen einschließlich Torusrand sowie gemeinsame C4-Trajektorienprüfung an vier Anfangszuständen für alle Vierteldrehungen durch. Maximal erlaubter h-/Logit-Absolutfehler0,002; tatsächlich höchstens etwa1,3×10⁻⁵. Auditfehler erzeugen `audit_failure.json` und stoppen vor dem Test. Winkelkonstanz wird bitgenau geprüft.

Erst danach64 neue, unabhängige Starts bis128, genau16 je φ, zufällig permutierte Posenzuordnung. Eager-Inferenz in einem Batch, kein CUDA-Graph-Setup. Seeds: Audit145710, h/Seedort145740, unabhängiger Posestream2145740. Referenzdaten und Tests sind getrennt. Ein h-Rauschfeld bei anderem φ ist nicht dasselbe wie ein gemeinsam gedrehter Anfangszustand.

Ein Start gilt als erfolgreich, wenn er bis48 erstmals pixelgenau die **vorgeschriebene** seed-relative F-Pose bildet und danach in jedem Schritt bis128 exakt bleibt. Erste Formation, erste Abweichung, erste Erholung, Endfehler, Soft-IoU und separat falsche exakte Posen werden gespeichert. Falsche Posen zählen nie als Erfolg. `decision.json` dokumentiert die erfüllte Schwelle≥60/64 und den Stopp. Ein Trainingspilot ist hier weder notwendig noch gestartet; das Skript besitzt keine automatische Trainings- oder Langzeitfortsetzung.

Für vier deterministisch gewählte Beispiele wird RMS(Δh) über alle16 Kanäle und die20 F- bzw.39 Randzellen getrennt in1…48 und49…128 berechnet. Nur ein kleines NPZ mit Fehler-/IoU-Zeitreihen, Ereignissen, Seedorten, Posen und zwölf Wahrscheinlichkeitsbildern; keine vollständigen h-/θ-Gittertrajektorien, keine PCA oder Spektren. Die einzige PNG behält die tatsächlichen Posen und verschiebt nur den Seed zum Bildzentrum.

## Reproduktion

Aus diesem Ordner, mit PyTorch, NumPy und für den CPU-Bericht Matplotlib:

```bash
CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4 \
  /home/claus/projects/Morphogenesis/.venv/bin/python -Bu experiment.py --device cuda
python report.py
```

Rechnung auf Research-GPU, physische GPU1, GTX TITAN X, PyTorch2.5.1+cu118. Serverordner `/home/claus/projects/SymmetricMorpho/14_Frozen_Polarity`. `experiment.log`, `audit.json`, `test_128.json`, `timing.json` und `decision.json` dokumentieren den kurzen tatsächlichen Lauf. Exakte Float32-Reproduktion setzt dieselbe CUDA-/Bibliotheksumgebung voraus. Die Auswertung funktioniert auch lokal mit CPU-PyTorch2.8, NumPy1.23 und Matplotlib3.4.

`report.py` prüft Quellhash, ausgewertete Gesamt-/Posemetriken und balancierte Kohorte aus den kompakten Rohdaten erneut, schreibt `verification.json`, `quotas.tsv`, `starts.tsv`, `step_rms.tsv`, `ERGEBNISSE.md` und genau eine Abbildung `four_frozen_poses.png`. Der Versuch beantwortet Machbarkeit bis128 für diese Startverteilung, nicht Regeneration oder neue Langzeitstabilität bis4096.
