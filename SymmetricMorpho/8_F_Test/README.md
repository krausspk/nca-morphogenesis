# Unabhängiges Training auf F

`model.py` ist bytegleich mit der Version aus Experiment 2
(SHA-256 `9cf25b054dafd089c8fce6c8184c07109b0d858b3a6a90dc07685bc69def1745`).
Der Automat besitzt dieselbe lokale Regel mit vier Nachbarn,
16 skalaren Zustandskomponenten und dynamischem Winkel auf dem
24×24-Torus. Der lineare Readout wird gemeinsam mit der Regel aus
neuen, zufällig initialisierten Gewichten trainiert. Kein J-Checkpoint
geht in den Lauf ein.

Die seed-relative F-Maske ist 8×8 und enthält 20 Zielpixel. Der obere
Balken hat acht Pixel, der mittlere sechs. Der linke Schaft hat Höhe
acht. Der Seed sitzt wie beim J an Offset (4,4) in der 8×8-Box.
Alle Zellen starten mit Winkel 0. Der Seed-Ort ist gleichverteilt
und verschiebt nur die Zielmaske periodisch für die Gütemessung.

## Training und Auswahl

Das unabhängige Basistraining verwendet wie die J-Kontrolle
6.000 Adam-Updates, Batchgröße 8, Lernrate 0,001, BCE mit
Vordergrundgewicht 4 und Aufsicht bei Schritten 32, 36, 40, 44, 48.
Startseed 85720, Validierungsseed 85730. Die Auswahl auf 64
Validierungsstarts maximiert zunächst durchgehend pixelgenaue
Trajektorien in Schritt 32–48, danach die Soft-IoU dieses Fensters.

Für eine Winkelmessung am ausgebildeten F wird der Basisstand
separat bis 512 validiert. Bei mindestens 90 % Exaktheit von 32 bis
48 und weniger als 90 % von 32 bis 512 folgt das
Langzeitprotokoll aus Experiment 3. Es verwendet ausschließlich aus
dem F-Training stammende Gewichte. Phase A erweitert den Horizont
64→96→128 (400, 500, 900 Updates), Phase B trainiert bei Bedarf
mit einem Pool vollständiger F-Zellzustände (bis zu 1.500 Updates).
Eine Phase kann bei 64/64 durchgehend exakten Validierungsstarts
bis 512 enden. Seeds 85820/85821, Pool 85822, Validierung 85830.
Alle Auswahlentscheidungen verwenden ausschließlich Validierungsdaten.

Eine anfängliche CPU-Ausführung während einer SSH-Unterbrechung
wurde beim Übergang auf Research-GPU abgebrochen. Sie ist als
`runs/formation_cpu` separat abgelegt und dient nicht der Auswahl.
Der GPU-Hauptlauf verwendet Eager-Ausführung. Die technische
CUDA-Graph-Probe überschritt die enge Parametervergleichstoleranz.

## Richtungsvektoren

Der Abschlusstest verwendet 256 neue Starts mit Seed 85940.
Ausgewertet werden die signierten Winkelinkremente modulo 2π,
die entfalteten Nettoumdrehungen und die entfaltete Spannweite
von t=1.024 bis 4.096. Die kürzeste Winkeldifferenz ist eindeutig,
da die Regel einen Schritt auf höchstens 0,2 rad begrenzt.
Mindestens ein positiver oder negativer Nettoumlauf zählt als
Rotation. Für begrenzte periodische Bewegung verlangen wir eine
Spannweite von weniger als einem Umlauf, Standardabweichung von
sin θ ≥0,01 und einen aufgelösten Hann-Spektralpeak mit mindestens
15 % Leistungsanteil in ±1 Bin und mindestens drei Perioden
im Messfenster. Ein kleiner Winkelhub ohne aufgelösten Peak
zählt dabei nicht.

Die Regionen sind sichtbare F-Zellen, direkter Außenrand,
weitere Umgebung (Torusabstand 2–7) und Hintergrund (≥8).
Die Richtungsmessung bezieht sich auf Starts mit durchgehend
pixelgenauem F im Analysefenster, sofern vorhanden. Ist dieser
Kohort im langen Fenster leer, wird zusätzlich 128–512 geprüft.
Der hervorgehobene Start ist der erste geeignete in der
Auswertung. Die Statistik verwendet alle geeigneten Starts.

## Reproduktion

```sh
python verify.py
python train.py runs/formation_v1
python finish.py runs/formation_v1 runs/analysis_v1
python plot_results.py runs/analysis_v1/long_test
```

Research-GPU verwendet physische GPU 1 und PyTorch 2.5.1+cu118.
Die Rohdaten enthalten Fehler und Soft-IoU aller Schritte,
zellweise Winkelstatistiken und eine komplette Winkelspur
des dargestellten Beispielorganismus im Messfenster.
