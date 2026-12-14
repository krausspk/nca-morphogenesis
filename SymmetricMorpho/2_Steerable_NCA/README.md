# Steerable NCA auf dem 24×24-Torus

Der Zustand einer Zelle besteht aus 16 skalaren Komponenten und einem
Winkel in `[0, 2π)`. Die x-Achse zeigt nach rechts, die y-Achse nach oben.
Eine positive Vierteldrehung dreht das Gitter gegen den Uhrzeigersinn
und addiert π/2 zu sämtlichen Winkeln.

Die gemeinsame Regel bildet die zentralen Differenzen
`gx = (Ost − West)/2`, `gy = (Nord − Süd)/2` und
`L = (Ost + West + Nord + Süd)/4 − h`.
Das MLP (64–64–17, ReLU) erhält `h, L, cos(θ) gx + sin(θ) gy,
cos(θ) gy − sin(θ) gx`. Für seine Ausgaben `u, a` gilt
`h' = 4 tanh((h + 0,2 u)/4)` und
`θ' = (θ + 0,2 tanh(a)) mod 2π`. Der lineare skalare Readout mit
Sigmoid erhält ausschließlich `h`.
Das Modell hat 5.282 trainierbare Parameter. Die Gewichte der letzten
MLP-Schicht beginnen normalverteilt mit σ = 0,02, ihr Bias bei 0.
Der Readout-Bias beginnt bei −1. Für die übrigen Gewichte und Biases
gelten die Standardinitialisierungen von `torch.nn.Linear`.

## Vorab festgelegtes Protokoll

- Kontrolle: 6.000 Adam-Updates, Batch 8, Lernrate 0,001. Die ersten vier
  Kanäle der gleichverteilt platzierten Samenzelle erhalten den Zusatz 2.
  Alle h-Kanäle erhalten unabhängiges Gaußrauschen mit σ = 0,05. Die
  Anfangswinkel sind 0. Danach entwickelt die Regel sie dynamisch.
- Das 21-Pixel-J aus Experiment 1 hat seine obere linke Ecke bei
  `Seed + (−4, −4)`. Das Training verwendet gewichtete BCE (Vordergrund 4)
  an den Schritten 32, 36, 40, 44 und 48. Der Seed-Ort verschiebt nur das Ziel.
  Der Gradientenbetrag wird auf 1 begrenzt.
- Alle 200 Updates werden 64 feste Validierungsstarts ausgewertet. Die
  Auswahl maximiert zuerst die Anzahl exakter J in derselben Pose an
  jedem Schritt 32–48, dann die mittlere Soft-IoU im selben Fenster.
  Die Testdaten bleiben von der Checkpoint-Auswahl getrennt.
- Adam verwendet β₁ = 0,9, β₂ = 0,999 und ε = 10⁻⁸ ohne Weight Decay.
- Unabhängige Tests: 256 Starts bis Schritt 256. Bei mindestens 90 %
  exakten Kontrolltrajektorien in fester Pose an allen Schritten 32–48
  folgen die drei gepaarten Vierteldrehungen ohne weiteres Training.
- Wenn alle vier Kontrollen die Schwelle erreichen, folgen unabhängige
  uniforme Zellwinkel in `[0, 2π)`. Der Transfer wird vor dem Training
  gemessen. Das Modell startet vom Kontrollcheckpoint, mit neuem Adam
  (6.000 Updates, Lernrate 0,0006). Die BCE minimiert über genau vier
  um die Samenzelle gedrehte J, mit einer Pose je Trainingsrollout.
- Verfehlt der synchrone Ansatz die Validierungsschwelle, erhält die
  stochastische Variante dasselbe Budget, dieselben Gewichte und dieselben
  anfänglichen Validierungs- und Testzustände. Zwei unabhängige
  Bernoulli(0,5)-Masken pro ausgewiesenem Schritt ergeben im Erwartungswert
  ein Update je Zelle. Inaktive Zellen behalten h und θ.
- Der direkte Transfer ohne Samenzelle folgt nur nach zuverlässiger
  Entwicklung mit individuellen Zellwinkeln in Validierung und Test.
  Zur Auswertung werden dann alle 2.304 Torusposen berücksichtigt.

Zufallsseeds für Training: 22720 (Kontrolle), 22721 (beide individuellen
Varianten). Validierung: 22730 und 22731. Test: 22740 (alle globalen
Drehungen), 22741 (individuelle Winkel), 22742 (ohne Seed). Zur Testzeit
kommen Update-Masken aus einem separaten Generator mit Seed + 100000.

## Ausführung

```sh
python verify.py
python verify.py --device cuda
python train.py runs/main_v1 --capture
python diagnose.py runs/main_v1
python plot_results.py runs/main_v1
```

Python ≥ 3.9, PyTorch und NumPy, für Abbildungen zusätzlich Matplotlib.
Der Lauf auf Research-GPU verwendet physische GPU 1, PyTorch 2.5.1+cu118
aus `~/projects/Morphogenesis/.venv` und eine persistente tmux-Sitzung.
Jede Phase speichert `best.pt`, `last.pt`, Validierung und separate
Äquivarianzberichte für Float32 und Float64. NPZ-Dateien enthalten
Fehler, Soft-IoU, Pose, Seed-Position, Winkelstatistiken und ausgewählte
Bild-/Winkelfelder. Pixelfehler und Soft-IoU werden je Schritt über die
zugelassenen Posen optimiert. Die Stabilitätsmetrik hält eine einzige
Pose fest und verlangt bei Schwelle 0,5 null Pixelfehler in jedem Schritt
des angegebenen Fensters. Die räumliche Kohärenz ist der mittlere Kosinus der
Winkeldifferenz über horizontale und vertikale Nachbarkanten. Der
globale Resultantenbetrag misst die Konzentration der Winkel pro Gitter.
`diagnose.py` wiederholt die individuellen Teststarts, vergleicht ihre
Pixelfehler mit den gespeicherten Daten und berechnet Winkelhistogramme
in 30°-Klassen. Zusammenhängende Winkelregionen bestehen aus direkten
Nachbarn mit einer kürzesten Winkeldifferenz von höchstens 30°.
Die Diagnose zählt außerdem Vordergrundpixel, die nur in einer zweiten
Zielpose vorkommen. Dieser Test erfasst konkurrierende Fragmente als
Indikator und prüft ihre Form nur anhand der Zielmasken.
Die Kurven fassen die vier gepaarten globalen Drehungen zusammen.
Die Feldabbildung zeigt pro Bedingung den ersten Teststart. Bild und
Winkel werden gemeinsam periodisch verschoben, um den Seed in der
Bildmitte darzustellen.
