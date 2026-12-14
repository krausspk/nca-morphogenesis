# Ein einzelnes J auf dem 24 × 24-Torus

Das NCA aktualisiert pro Zelle 16 Zustandskomponenten mit derselben Regel.
Ein Schritt liest den Zellzustand und die vier direkten Nachbarn.
Beide Gitterachsen sind periodisch. Die 16 Komponenten bilden vier Gruppen
zu je vier Kanälen. Eine Vierteldrehung des Gitters verschiebt zugleich die
Gruppen zyklisch um eins. Die Filter für die vier Gruppen entstehen aus
einem gemeinsamen Filter durch passende Drehung der Nachbarschaft und
Permutation der Eingangsgruppen. Der skalare Readout mittelt über die Gruppen.
Die Regel kann im Uhrzeigersinn und gegen den Uhrzeigersinn unterscheiden.

Die Samenzelle erhält in der ersten Komponente aller vier Gruppen den
gleichen Zusatzwert 2. Ihre Position wird gleichverteilt gezogen.
Unabhängiges Gaußrauschen mit Standardabweichung 0,10 auf dem ganzen Gitter
liefert die Symmetriebrechung. Im zweiten Versuch besteht der gesamte
Anfangszustand aus demselben Rauschen.

Im Vergleichslauf `competition_v3` enthält die lokale Regel zusätzlich
eine fest eingebaute Verstärkung der zufälligen Orientierungsunterschiede.
Wenn alle vier Orientierungsmarker einer Zelle in der Nähe des
Seed-Niveaus liegen, werden die Unterschiede mittels Softmax verstärkt.
Die Operation ist unter der zyklischen Permutation der Marker
äquivariant. Der Seed im Anfangszustand ist in beiden Varianten gleich.

Das Ziel verwendet die 21 Pixel aus `Morphogenesis_1/9_J_Pattern`.
Die gewichtete binäre Kreuzentropie wählt je Trajektorie eine gemeinsame
Pose für die Schritte 32, 40 und 48 aus 2.304 Kandidaten. Jede Vorlage
enthält genau ein J. Vordergrundpixel erhalten Gewicht 8.
Zur Checkpoint-Auswahl zählt zuerst die Zahl der Validierungstrajektorien,
die an **jedem** Schritt von 32 bis 48 in derselben Pose exakt sind. Bei
Gleichstand entscheidet die mittlere Soft-IoU im Fenster.

## Ausführung

Benötigt werden Python 3.9+, PyTorch und NumPy. Matplotlib wird nur für
die Ergebnisgrafiken benötigt.

```bash
python verify.py
python verify.py --device cuda
python train.py runs/baseline_v1 --capture
python train.py runs/continued_v2 --capture --initialize runs/baseline_v1/seed/best.pt \
  --updates 12000 --noise-updates 6000 --validate-every 400 --test-seed 186610
python verify.py --device cuda --seed-competition
python train.py runs/competition_v3 --capture --seed-competition \
  --updates 8000 --noise-updates 6000 --validate-every 400 --test-seed 186710
python plot_results.py runs/competition_v3
```

Für einen kurzen CPU-Durchlauf eignet sich
`python train.py runs/smoke --device cpu --updates 1 --batch 2 --validation-samples 2 --test-samples 2 --test-steps 48`.
Das Ausgabeverzeichnis muss neu sein. Auf Research-GPU laufen die Versuche
in eigenen tmux-Sitzungen unter
`/home/claus/projects/SymmetricMorpho/1_Toroidal_NCA` auf der physischen GPU 1.
Die verwendete Python-Umgebung ist `~/projects/Morphogenesis/.venv`.
Beim Laden eines Checkpoints aus `competition_v3` muss das Modell mit
`ToroidalNCA(seed_competition=True)` erstellt werden.

## Auswertung

Die Tests messen für jeden Schritt bis 256 die minimale Zahl binärer
Pixelfehler bei Schwelle 0,5 über alle Posen, die beste Soft-IoU und die
Stabilität des J in einer festen Pose. Die Ergebnisdateien zählen
Vierteldrehungen und Positionen bei der ersten pixelgenauen Bildung,
bei Schritt 48 und am Ende. Die Position ist der Ursprung der gedrehten
8 × 8-Vorlage auf dem Torus, in Zeilen- und Spaltenkoordinaten ab null.
Die Statistik verwendet dafür ausschließlich exakte J.

Für den Transfer werden die trainierten Gewichte direkt auf flächiges
Rauschen angewandt. Die Fortsetzung trainiert zusätzlich auf reinen
Rauschstarts, wenn mindestens 90 % der Seed-Validierung im Fenster exakt
sind und der direkte Rauschtransfer unter dieser Quote liegt.
Vor und nach der Anpassung werden dieselben unabhängigen Rausch-Teststarts
ausgewertet. Die Rauschauswertung der ersten Pilotversion war an die
Seed-Schwelle gebunden.

`verify.py` prüft Zielorbit, Loss und Gradienten, die symmetrische Samenzelle,
die toroidale Nachbarschaft und die Entwicklung transformierter Zustände.
Auf CUDA prüft es zusätzlich die Übereinstimmung zwischen herkömmlichem
Training und CUDA-Graphen. Für trainierte Modelle werden die maximalen
Abweichungen im 16D-Zustand und im Readout separat protokolliert.

Jeder vollständige Lauf enthält `config.json`, `results.json`,
die Äquivarianzprotokolle und `seed/best.pt` mit dem Validierungsverlauf.
Die NPZ-Dateien sichern die sichtbaren Trajektorien, die Fehler, die
besten Posen und die Zeitpunkte der ersten exakten Bildung.
Die sichtbaren Bilder werden zur Ablage in Float16 konvertiert.
Die Metriken werden vorher in Float32 berechnet.
Die Grafiken zeigen Messkurven aller Teststarts und die jeweils erste
Testtrajektorie.
