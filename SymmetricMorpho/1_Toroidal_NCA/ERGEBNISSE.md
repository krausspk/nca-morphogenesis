# J-Morphogenese auf dem Torus

Alle Läufe verwenden ein 24 × 24-Gitter mit periodischen Rändern,
16 Zustandskanälen und vier direkten Nachbarn. Pro Bedingung wurden
256 unabhängige Teststarts bis Schritt 256 beobachtet. Die Checkpoints
wurden auf einem separaten Satz von 64 Validierungsstarts gewählt.

## Samenzelle

| Lauf | Berechnete Updates | Gewählter Stand | Mindestens einmal exakt, 0–256 | Exakt in fester Pose, 32–48 | Mittlere Soft-IoU, 32–48 |
|---|---:|---:|---:|---:|---:|
| Pilot | 4.000 | 3.800 | 0/256 | 0/256 | 0,375 |
| Fortsetzung | 12.000 zusätzlich | 10.000 zusätzlich | 0/256 | 0/256 | 0,473 |
| Lokale Orientierungsverstärkung | 8.000 | 4.000 | 0/256 | 0/256 | 0,270 |

Die Fortsetzung startet mit dem gewählten Pilot-Checkpoint und einem
neu initialisierten Adam-Optimizer. Die beste mittlere Soft-IoU zu den
ausgewiesenen Zeitpunkten liegt bei 0,481 an Schritt 40. Bis Schritt 256
sinkt sie auf 0,218. Die erste Testtrajektorie zeigt sich überlagernde
Fragmente verschiedener Orientierungen. Bei Schritt 48 beträgt der Median
18 Pixelfehler. Über alle Zeitpunkte und Teststarts beträgt das Minimum
10 Pixelfehler. Ohne exakte Formation bleiben
die Verteilungen von Bildungszeit, Position und Orientierung leer.
Auch die Variante mit eingebauter lokaler Verstärkung der zufälligen
Orientierungsunterschiede bildet in diesen Tests kein vollständiges J.
Sie startet mit neuen Gewichten und verwendet andere Teststarts.

## Flächiges Rauschen

Die Gewichte der Fortsetzung wurden direkt auf 256 reine Rauschstarts
angewandt. In keinem Start entstand bis Schritt 256 ein pixelgenaues J.
Bei Schritt 48 blieb jedes binarisierte Gitter leer. Die mittlere Soft-IoU
über Schritte 32–48 beträgt rund 0,000031.
Auch die Variante mit lokaler Orientierungsverstärkung erreicht beim
direkten Transfer 0/256 exakte J bei einer Soft-IoU von 0,0088.
Das gewählte Kriterium für zusätzliches Rauschtraining verlangt
mindestens 90 % stabile, pixelgenaue Bildung in der Seed-Validierung.
Kein Lauf erreicht diese Schwelle. Es wurde daher kein Modell auf reines
Rauschen nachtrainiert.

## Geometrische Prüfung

Getestet wurden die vier Vierteldrehungen und die periodische Verschiebung
um fünf Zeilen und minus sieben Spalten als Einzel- und kombinierte
Transformationen. Die Prüfung vergleicht alle 16 Zustandskomponenten
und die sichtbaren Logits an jedem der ersten 32 Schritte. Für den
Checkpoint der Fortsetzung beträgt die größte absolute Differenz
5,28 × 10⁻⁶ im Zustand und 8,11 × 10⁻⁶ im Readout. Die einzelne
Verschiebung hat in diesem Versuch Differenz null. Die CPU- und
CUDA-Tests für Lokalität, Zielorbit sowie Loss und Gradienten bestanden.
Die Orientierungsverstärkung zeigt größere numerische Abweichungen nach
32 Schritten. In Float32 liegen die Maxima bei 3,00 × 10⁻³ im Zustand
und 7,47 × 10⁻⁴ im Readout. Mit demselben Checkpoint und denselben
Anfangszuständen sinken die Maxima in Float64 auf 3,01 × 10⁻¹² und
7,50 × 10⁻¹³.

## Dateien

- [Start und Versuchsaufbau](README.md)
- [Pilot](runs/baseline_v1/results.json)
- [Fortsetzung samt direktem Rauschtransfer](runs/continued_v2/results.json)
- [Vergleichslauf mit lokaler Orientierungsverstärkung](runs/competition_v3/results.json)
- [Äquivarianzprüfung des Vergleichslaufs in Float64](runs/competition_v3/equivariance_float64.json)
- [Zeitreihen der Fortsetzung](runs/continued_v2/test_curves.png)
- [Erste Testtrajektorien der Fortsetzung](runs/continued_v2/test_snapshots.png)

Die Checkpoints, Validierungsprotokolle und rohen Testtrajektorien
liegen in den jeweiligen Laufordnern unter `runs/`.
