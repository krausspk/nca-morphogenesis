# Verborgene 16D-Dynamik des Steerable NCA

Dieses Experiment verwendet den archivierten Phase-B-Checkpoint mit
SHA-256 `9f1a45a1cd764ba993639db087adc08d2e87638f5cc95f50d4dec6bcbeb5844f`.
Die Modellgleichung, Ziele und Gewichte stammen aus den vorigen
Experimenten. Alle Läufe sind Inferenz ohne Gewichtsupdates und
ohne Eingriffe.

## Stichprobe und Geometrie

256 unabhängige Starts mit PyTorch-Seed 75740, einer zufällig
platzierten Samenzelle, h-Rauschen σ=0,05 und θ=0 führen bis
t=4.096. Einbezogen werden nur J, die seit ihrem ersten exakten
Auftreten pixelgenau bleiben. Regionen liegen in seed-relativen
Koordinaten auf dem Torus. Der Abstand ist der minimale
Vierergraphabstand zum J. Die Regionen sind J (0), direkter
Außenrand (1), weitere Umgebung (2–7) und fern (≥8).

h und θ werden in ganzen Schritten gemessen. Das reife Hauptfenster
ist 1.024–4.096 einschließlich (3.073 Samples, 3.072 Übergänge).
Zur Prüfung des Zeitfensters dient 256–1.024 (769 Samples).
Die beiden vollständigen Beispielgitter 0 und 1 sind für alle
Schritte 256–4.096 archiviert. Andere Vollgitterverläufe leben
jeweils nur für einen Batch im GPU-Speicher.

## Metriken und Zentrierung

- **Aktivität.** Zeitliche Kanalvarianz, 16D-RMS-Bewegung und
  RMS-Abstand der Mittelzustände der ersten und letzten 256 Schritte.
  Die Norm entspricht der euklidischen 16D-Norm mit zeitlicher
  RMS-Mittelung. Kanalspezifische lineare Steigungen stehen separat
  in den Rohdaten. Die Varianzzerlegung bezieht sich auf
  `u = w/||w||` und den Projektor `I − uuᵀ`. Zeitlich zentrierte
  Zustände und Schrittänderungen werden getrennt zerlegt.
  Die Anteile sind Quotienten der summierten Quadrate je Organismus
  und Region. Zusätzlich werden Logit und Sigmoid-Readout
  ausgewertet und die Binärmaske protokolliert.
- **Spektren.** Je Organismus, Zelle und Kanal wird ein linearer
  Trend samt Mittelwert entfernt. Ein Hann-Fenster und auf 4.096
  gepaddete FFT liefern Leistung pro Frequenzbin. Die Dominante
  wird akzeptiert, wenn die detrendete SD ≥10⁻⁵ ist, der stärkste
  Bin mindestens Index 4 hat und seine ±1-Bin-Nachbarschaft ≥15 %
  der Gesamtleistung enthält. Die Bandbreite ist der
  leistungsgewichtete RMS-Abstand von der Hauptfrequenz.
  Harmonische werden als Anteil in ±1 Bin um das Doppelte bzw.
  Dreifache der Hauptfrequenz erfasst. Die Autokorrelation
  verwendet das detrendete Signal ohne Hann-Fenster, Nullpadding
  für lineare Korrelation und eine Korrektur für die Zahl der
  beitragenden Zeitpaare. Gespeichert sind Kennzahlen und
  Autokorrelationswerte pro Zelle und Kanal und vollständige
  aggregierte Leistungsspektren je Organismus, Region und Kanal.
- **PCA.** Die Einzelzell-PCA zieht pro Zelle ihren Zeitmittelwert
  ab (3.073 Zeilen × 16). Die PCA eines Organismus umfasst
  1.770.048 Zell-Zeitschritt-Beobachtungen. Sie wird mit einem
  gemeinsamen Mittelwert und zusätzlich für die reine Dynamik
  nach Abzug der Zellzeitmittel berechnet. Die Ensemble-PCA
  umfasst 453.132.288 Beobachtungen und zieht je nach Auswertung
  einen globalen Mittelwert oder das gepoolte Zeitmittel je
  seed-relativer Position ab. Es erfolgt keine Standardisierung
  der Kanäle. Eigendekompositionen arbeiten auf Kovarianzmatrizen.
  Participation Ratio ist `(Σ λ)²/Σ λ²`. Auswertungen werden
  regional sowie für frühe und späte Teilfenster berechnet.
  Die 256 Starts werden für die Stabilitätsprüfung des dynamischen
  PC-Spektrums in zwei Hälften geteilt. Eine ergänzende zeitliche
  PCA behandelt pro Beispiel das ganze Gitter als 9.216D-Vektor.
  Hier wird nur für die PCA jeder 16. reife Schritt genutzt
  (193 Zeilen je Beispielorganismus).
- **Raum.** Räumliche Distanz statischer h-Mittelwerte und
  dynamische Korrelation zeitlich zentrierter 16D-Zustände
  werden je Nachbarkante getrennt bestimmt. Die vier Linien
  sind oberer Balken, langer Schenkel, Randreihe oberhalb des
  Balkens und eine ferne Reihe. Die 16D-Kreuzkorrelationen
  vergleichen dort aufeinanderfolgende Zellen über Verzögerungen
  −12 bis +12. Positive Verzögerung bedeutet, dass die zweite
  Zelle später gelesen wird. Peaks ≤0,25 werden für die
  Verzögerungsdiagnose ausgelassen. Der normale 16D-RMS-Abstand
  bei verschiedenen Verzögerungen prüft Wiederkehr unabhängig
  von den PCA-Projektionen.
- **Winkelbezug.** h-Kanäle sowie die führende dynamische PC
  desselben Organismus werden mit cos θ, sin θ und kürzester
  modulo-2π-Schrittänderung korreliert. Positive Verzögerung
  bedeutet, dass das Winkelsignal später gelesen wird. Liegt
  eine Signal-SD unter 10⁻⁵, wird die Korrelation maskiert.
  Für Δθ wird der früheste Winkel des Fensters ausschließlich
  zur Bildung des ersten echten Übergangs verwendet. Die
  Mittelwertsubtraktion für kleine h-Schwankungen arbeitet
  mit Differenzen zum ersten Messwert und danach zum Zeitmittel.
  Die Abbildung mittelt absolute Korrelationen. Vorzeichen
  und einzelne Kanäle stehen in den Rohdaten. Ungültige
  Korrelationen sind mit 2 codiert. Die PCA-Achse dient der
  Projektion, ihr Vorzeichen ist beliebig.
- **Task 6.** Analysiert werden die archivierten 576er-Karten
  beider Pulse mit verifiziertem Modell-Hash und identischer
  seed-relativer Distanzkarte. Verglichen werden deskriptive
  Spearman-Korrelationen und Gruppen fester Positionen. Die
  95-%-Intervalle wichtiger regionaler Mittelwerte resampeln
  ganze Organismen (1.500 Wiederholungen, PCG64-Seed 75741).
  Zellen zählen für Unsicherheiten nicht als unabhängige Stichproben.

## Reproduktion

```sh
python experiment.py runs/precision_v2 --capture
python analyze.py runs/precision_v2
python plot_results.py runs/precision_v2
```

GPU-Umgebung: Research-GPU, physische GPU 1, PyTorch 2.5.1+cu118
in `~/projects/Morphogenesis/.venv`, Batchgröße 8. Für die
Abbildungen wird Matplotlib benötigt. `analyze.py --task6` kann
einen alternativen Pfad zum unverändert archivierten Task-6-Lauf
erhalten. `stats_*.npz` enthält die pro Organismus reduzierten
Metriken, die vollständigen Fehlerzeitreihen und Soft-IoU.
`example_000.npz` und `example_001.npz` enthalten vollständiges
h und θ im dokumentierten Beispielzeitraum. `summary.json`
und `plot_data.npz` sind abgeleitete Daten.

`runs/precision_v2` ist die ausgewertete Fassung. Der lokale
Vorlauf `runs/main_v1` bleibt zu Vergleichszwecken erhalten.
Er enthält die ältere Korrelation mit einem künstlichen
Nullinkrement am Fensteranfang und dient nicht als Ergebnisreferenz.
