# Orientierungsdynamik und Formerhaltung

Alle Läufe verwenden denselben Phase-B-Checkpoint aus
`3_Long_Term_Stability/runs/stability_v1/phase_b/best.pt`. Die lokale
Kopie `phase_b.pt` wird vor der Simulation per SHA-256 verifiziert
(`9f1a45a1cd764ba993639db087adc08d2e87638f5cc95f50d4dec6bcbeb5844f`).
`model.py` und `targets.py` sind bytegleiche Kopien aus Experiment 3.
Alle Rechnungen laufen im Inferenzmodus ohne Gradienten.

## Versuchsablauf

256 unabhängige Seeds auf dem 24×24-Torus beginnen mit dem globalen
Anfangswinkel 0°. Startparameter und an den Seed gebundene J-Zielpose
entsprechen Experiment 3. Der neue Startseed ist 44740. Alle Läufe
entwickeln sich zuerst unverändert bis Schritt 64. Gespeichert werden
sämtliche vollständigen 16D-Felder und Winkel in Float32, die
Seedpositionen, die Metriken der Schritte 0–64 und der Eignungsstatus.
Voraussetzung für die Eingriffe ist ein pixelgenaues J bei Schritt 64.
Die ungekürzte Kontrolle A umfasst alle 256 Starts. Der gepaarte
Vergleich mit Interventionen verwendet nur die geeigneten Starts.

| Bedingung | Winkel bei 64⁺ | Winkel nach 64⁺ |
|---|---|---|
| A | unverändert | dynamisch |
| B | unverändert | auf den Werten bei 64 gehalten |
| C1 | überall null | dynamisch |
| C2 | überall null | dauerhaft null |
| D1–D3 | je Trajektorie räumlich permutiert | dynamisch |

Bei jeder Bedingung wird der gespeicherte Zustand geladen. Der sichtbare
Readout bei 64⁺ ist unverändert, weil h unverändert bleibt. Der erste
reguläre Update nach dem Eingriff führt zu Schritt 65. Die Permutationen
sind unabhängige Ziehungen mit NumPy PCG64 und Seeds 44741–44743,
jeweils ohne Zurücklegen innerhalb eines Gitters. Die Zuordnung zu Seeds
steht in `permutations.npz`. Die sortierten Winkel sind vor und nach
jeder Permutation bitgleich. D1–D3 teilen die Ausgangsorganismen und
werden einzeln ausgewertet. Die gepoolte D-Kurve beschreibt die drei
Beobachtungen je Organismus.

## Auswertung

Die Simulation läuft bis Schritt 4.096. Schwarz entspricht
Readout-Wahrscheinlichkeit ≥ 0,5. Die Bildfehler zählen abweichende
Pixel der festen 21-Pixel-Zielpose. Soft-IoU verwendet die
kontinuierlichen Wahrscheinlichkeiten. Die Überlebenskurve bildet den
Anteil ohne jeden zwischenzeitlichen Pixelfehler seit Schritt 64 ab.
Daneben wird getrennt angegeben, ob das J am jeweiligen Schritt
exakt ist, seit der ersten exakten Bildung durchgehend exakt blieb
oder sich nach einem intervenierenden Fehler wieder korrigierte.
Die Verzögerung des ersten Fehlers ist der erste fehlerhafte
Schritt abzüglich 64. Nicht beobachtete Erstereignisse stehen in
`event_times.npz` als −1. Pro Bedingung enthält Zeile 0 die Zeit
des ersten Folgefehlers nach erster exakter Bildung, Zeile 1 die
Zeit des ersten Fehlers nach der Intervention.

Die Zustandsaktivität ist der RMS-Schrittunterschied von h über
sämtliche Zellen und Kanäle, getrennt von der mittleren absoluten
kürzesten Winkeldifferenz. Die Kohärenz ist der mittlere Kosinus
der Winkeldifferenz über horizontale und vertikale direkte Nachbarn.
Die Winkelschritte erfassen reguläre Modellupdates. Die unmittelbare
Winkeländerung 64⁻→64⁺ wird als `anchor_angle_shock` separat
gespeichert. Die Kohärenz bei 64 ist die nach dem Eingriff.

Für die erste feste Gruppe von acht Kontrolltrajektorien werden
vier vorab gewählte Zellen relativ zum Seed abgetastet. Die Offsets
in (Zeile, Spalte) lauten (0,0), (0,4), (4,4), (12,12).
Aus den Winkelspuren ab Schritt 1.024 wird der mittlere Kosinus
der Winkeldifferenz je Zeitverzögerung über alle verfügbaren Paare
berechnet. Der gleiche zirkuläre Vergleich und der 16D-RMS-Abstand
werden für das ganze Gitter aus Referenzzeiten 1.536–4.096 in
Viererschritten berechnet. Verzögerungen sind 4, 8, …, 128, 192,
256, 384 und 512. Ein Ringpuffer hält die dafür benötigten
Zustände. Außer den Ankern, ausgewählten Winkelfeldern und
Diagnosedaten werden nur die laufenden Zustände gehalten.

## Reproduktion

```sh
python experiment.py runs/main_v1 --capture
python plot_results.py runs/main_v1
```

Verwendet wurde Research-GPU, physische GPU 1, PyTorch 2.5.1+cu118
in `~/projects/Morphogenesis/.venv`. Der Lauf nutzte eine
persistente tmux-Sitzung und Batches zu 32. Für dynamische und
eingefrorene Winkel wurde der CUDA-Graph gegen Eager-Ausführung
geprüft. Für die Abbildungen wird Matplotlib benötigt.
`A.npz` bis `D3.npz` enthalten die vollständigen metrischen
Zeitreihen, Quellindizes und Beispielbilder samt Winkeln.
`control_recurrences.npz` enthält die Winkelspuren,
Autokorrelationen und Rückkehrabstände. Die Beispielabbildung
zeigt den ersten geeigneten gepaarten Teststart. Bild und Winkel
sind dort gemeinsam so verschoben, dass der Seed im Zentrum liegt.
