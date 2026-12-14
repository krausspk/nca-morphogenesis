# Task22: Seedrelative Positionen aus 16D-Zellzuständen

**Ergebnis:** Position ist teilweise linear auslesbar; das kleine MLP verbessert die Positionsfehler deutlich. Eine präzise Koordinatenkarte wird damit nicht nachgewiesen. Die Hypothese „nur nichtlinear gut auslesbar“ wird durch einen graduellen Unterschied ersetzt.

## Unabhängige Testorganismen

Alle Werte sind zuerst über die 169 Zellen eines Organismus berechnet und danach über 16 Organismen gemittelt. ± bezeichnet die Standardabweichung zwischen Organismen, keine Unsicherheit aus Tausenden vermeintlich unabhängigen Zellen. R² wird ebenfalls zuerst je Organismus berechnet.

| σ | t | Probe | MAE u | MAE v | Mittlere Distanz ± SD | R² u | R² v |
|---|---|---|---|---|---|---|---|
| 0 | 16 | Mean | 3.231 | 3.231 | 4.961 ± 0.000 | 0.000 | 0.000 |
| 0 | 16 | Ridge | 6.978 | 15.920 | 17.778 ± 0.099 | -3.787 | -20.556 |
| 0 | 16 | MLP | 13.775 | 5.380 | 15.337 ± 0.088 | -16.305 | -2.223 |
| 0 | 16 | ShuffleRidge | 3.237 | 3.296 | 5.004 ± 0.002 | -0.000 | -0.034 |
| 0 | 32 | Mean | 3.231 | 3.231 | 4.961 ± 0.000 | 0.000 | 0.000 |
| 0 | 32 | Ridge | 2.716 | 2.509 | 3.977 ± 0.021 | 0.199 | 0.304 |
| 0 | 32 | MLP | 1.761 | 1.712 | 2.691 ± 0.030 | 0.540 | 0.552 |
| 0 | 32 | ShuffleRidge | 3.229 | 3.246 | 4.961 ± 0.001 | 0.003 | -0.007 |
| 0 | 48 | Mean | 3.231 | 3.231 | 4.961 ± 0.000 | 0.000 | 0.000 |
| 0 | 48 | Ridge | 2.523 | 2.603 | 3.912 ± 0.011 | 0.259 | 0.307 |
| 0 | 48 | MLP | 1.367 | 1.433 | 2.201 ± 0.020 | 0.713 | 0.675 |
| 0 | 48 | ShuffleRidge | 3.234 | 3.236 | 4.957 ± 0.000 | 0.001 | -0.003 |
| 0 | 128 | Mean | 3.231 | 3.231 | 4.961 ± 0.000 | 0.000 | 0.000 |
| 0 | 128 | Ridge | 2.549 | 2.611 | 3.949 ± 0.001 | 0.242 | 0.286 |
| 0 | 128 | MLP | 1.228 | 1.533 | 2.141 ± 0.003 | 0.776 | 0.694 |
| 0 | 128 | ShuffleRidge | 3.233 | 3.235 | 4.958 ± 0.000 | -0.000 | -0.003 |
| 10 | 16 | Mean | 3.231 | 3.231 | 4.961 ± 0.000 | 0.000 | 0.000 |
| 10 | 16 | Ridge | 6.521 | 14.999 | 16.761 ± 0.100 | -3.311 | -18.206 |
| 10 | 16 | MLP | 11.201 | 5.164 | 12.919 ± 0.109 | -11.078 | -1.941 |
| 10 | 16 | ShuffleRidge | 3.236 | 3.271 | 4.984 ± 0.003 | 0.000 | -0.012 |
| 10 | 32 | Mean | 3.231 | 3.231 | 4.961 ± 0.000 | 0.000 | 0.000 |
| 10 | 32 | Ridge | 2.769 | 2.537 | 4.036 ± 0.070 | 0.183 | 0.287 |
| 10 | 32 | MLP | 1.898 | 1.878 | 2.911 ± 0.126 | 0.488 | 0.516 |
| 10 | 32 | ShuffleRidge | 3.242 | 3.231 | 4.962 ± 0.004 | -0.002 | -0.002 |
| 10 | 48 | Mean | 3.231 | 3.231 | 4.961 ± 0.000 | 0.000 | 0.000 |
| 10 | 48 | Ridge | 2.555 | 2.621 | 3.948 ± 0.040 | 0.257 | 0.296 |
| 10 | 48 | MLP | 1.539 | 1.552 | 2.409 ± 0.072 | 0.669 | 0.656 |
| 10 | 48 | ShuffleRidge | 3.230 | 3.229 | 4.952 ± 0.002 | 0.007 | -0.001 |
| 10 | 128 | Mean | 3.231 | 3.231 | 4.961 ± 0.000 | 0.000 | 0.000 |
| 10 | 128 | Ridge | 2.596 | 2.650 | 4.008 ± 0.033 | 0.233 | 0.271 |
| 10 | 128 | MLP | 1.467 | 1.623 | 2.391 ± 0.058 | 0.703 | 0.665 |
| 10 | 128 | ShuffleRidge | 3.223 | 3.237 | 4.955 ± 0.002 | 0.010 | -0.005 |

## Antworten auf die sechs Pilotfragen

1. **Lineare Auslesbarkeit:** Ja, teilweise. Ab t=32 liegt Ridge im gesamten lokalen Fenster bei etwa 3,9–4,0 Zellen mittlerer Distanz statt 4,961 für die konstante Nullbaseline. Bei t=128 erklärt Ridge für u/v rund 24%/29% (0°) bzw. 23%/27% (10°) der Varianz. Das ist schwache bis mäßige Ortsinformation, keine genaue Positionsrekonstruktion.

2. **Mehrwert des MLP:** Bei t=128 fällt die Distanz von 3.949 auf 2.141 Zellen bei 0° und von 4.008 auf 2.391 bei 10° (45.8% bzw. 40.4% weniger Fehler). MLP-R² beträgt rund 0,78/0,69 bzw. 0,70/0,67. Beide MLPs erreichen das vorgegebene Limit von 100 Epochen mit bestem Validierungswert in Epoche 100; keine Budgeterweiterung. Der Effekt ist spezifisch für diese begrenzten Probes.

3. **Zeitliches Auftreten:** Die auf t=32,48,128 trainierten Decoder liefern erstmals bei dem getesteten Zeitpunkt t=32 Ergebnisse besser als die Nullbaseline. Bei t=16 versagen beide mit stark negativem R². Das zeigt fehlende zeitliche Rückwärtsgeneralisierung dieser Decoder; es beweist nicht, dass bei t=16 keinerlei Ortsinformation vorhanden ist. Es wurde bewusst kein zusätzlicher t=16-Decoder trainiert. Zwischenzeitpunkte wurden nicht untersucht.

4. **Winkelunordnung:** 10° verschlechtert insbesondere die nichtlineare Rekonstruktion: bei t=128 2.141→2.391 Zellen; die lineare Distanz ändert sich nur wenig. Unterschiedliche Organismen und eigenständige Decoder je σ; keine gepaarten Signifikanzbehauptungen.

5. **Innerhalb/außerhalb F:** Innerhalb ist die Rekonstruktion besser. Auch außerhalb des F verbessert das MLP gegenüber der konstanten und linearen Baseline deutlich; der Befund reduziert sich daher nicht auf eine reine Foreground-Klassifikation. Unterschiedliche Ortsverteilungen und h-Zustände der beiden Regionen bleiben mögliche Erklärungen; daraus folgt keine kausale Karte.

6. **Kausalität bleibt offen:** Auslesbarkeit beschreibt statistische Information in h. Sie zeigt weder, dass das NCA diese Koordinaten ausliest, noch dass eine explizite Karte entsteht oder für die Morphogenese notwendig ist. Keine Interventionen, Ablationen oder zusätzlichen NCA-Läufe wurden durchgeführt.

## Innerhalb und außerhalb der vorgeschriebenen F-Maske

Die Region basiert ausschließlich auf der vorgegebenen Zielmaske (20 innen, 149 außen), nicht auf Aktivität oder Vorhersage. Sie beeinflusst kein Probe-Training. Distanzfehler in Zellen:

| σ | t | Region | Konstant | Ridge | MLP |
|---|---|---|---|---|---|
| 0 | 32 | inside_F | 3.863 | 2.650 | 1.425 |
| 0 | 32 | outside_F | 5.108 | 4.156 | 2.861 |
| 0 | 128 | inside_F | 3.863 | 2.764 | 1.229 |
| 0 | 128 | outside_F | 5.108 | 4.108 | 2.264 |
| 10 | 32 | inside_F | 3.863 | 2.686 | 1.570 |
| 10 | 32 | outside_F | 5.108 | 4.217 | 3.091 |
| 10 | 128 | inside_F | 3.863 | 2.911 | 1.432 |
| 10 | 128 | outside_F | 5.108 | 4.155 | 2.519 |

## Orientierung und Formbildung

| σ | t | Probe | φ=0° | 90° | 180° | 270° |
|---|---|---|---|---|---|---|
| 0 | 16 | Ridge | 17.826 | 17.735 | 17.760 | 17.792 |
| 0 | 16 | MLP | 15.386 | 15.293 | 15.327 | 15.344 |
| 0 | 32 | Ridge | 3.968 | 3.980 | 3.977 | 3.984 |
| 0 | 32 | MLP | 2.680 | 2.699 | 2.692 | 2.694 |
| 0 | 48 | Ridge | 3.911 | 3.915 | 3.906 | 3.915 |
| 0 | 48 | MLP | 2.195 | 2.212 | 2.202 | 2.194 |
| 0 | 128 | Ridge | 3.949 | 3.949 | 3.949 | 3.949 |
| 0 | 128 | MLP | 2.141 | 2.139 | 2.142 | 2.143 |
| 10 | 16 | Ridge | 16.759 | 16.816 | 16.749 | 16.718 |
| 10 | 16 | MLP | 12.908 | 12.971 | 12.876 | 12.920 |
| 10 | 32 | Ridge | 4.022 | 4.075 | 4.056 | 3.990 |
| 10 | 32 | MLP | 2.918 | 3.020 | 2.938 | 2.767 |
| 10 | 48 | Ridge | 3.929 | 3.949 | 3.980 | 3.936 |
| 10 | 48 | MLP | 2.399 | 2.448 | 2.451 | 2.339 |
| 10 | 128 | Ridge | 3.983 | 4.004 | 4.043 | 4.002 |
| 10 | 128 | MLP | 2.381 | 2.426 | 2.408 | 2.349 |

Vier Testorganismen je Pose sind eine grobe Kontrolle und erlauben keine belastbare Rangfolge der Orientierungen. In beiden σ-Gruppen sind alle 16/16 Testorganismen sowohl bei t=48 als auch bei t=128 pixelgenau das vorgeschriebene F (je Pose 4/4). Dies sind Zeitpunktprüfungen, kein Nachweis durchgehender Erhaltung zwischen diesen Zeiten. Fehlende Dekodierbarkeit bei t=16 ist daher nicht einfach ein Versagen der späteren F-Bildung.

## Kontrollen, Budget und Grenzen

Die Shuffle-Ridge-Probes verwenden dieselben Trainingsinputs, permutieren aber die gepoolten Trainingslabels über Zell-/Zeit-/Organismusbeobachtungen. Validierungslabels bleiben wahr; α wird nach derselben Regel gewählt. Ihre Testdistanz liegt ab t=32 auf dem trivialen Niveau von etwa 4,96 Zellen und R² nahe null. Die Regression benötigt also die richtige Zuordnung von h und Position.

Standardisierung ausschließlich aus Trainings-h; gemeinsame Trainingszeiten t=32,48,128; keine Zeit-/Winkel-/Nachbar-/Maskeninputs. Ridge-Interzept unbestraft, α∈{0,01;1;100} nur nach Validierungs-MSE. Vier eigenständige Hauptdecoder insgesamt, dazu zwei lineare Shuffle-Kontrollen. Details, Lernkurven und alle Hyperparameter stehen in README.md/results.json. Keine Tests zur Modellwahl.

Die Berechnung erfolgte während der kurzzeitigen Server-Nichterreichbarkeit lokal auf CPU (PyTorch 2.8.0+cpu) in 9.18 s. Bei Eingang der Bitte zu warten war sie bereits abgeschlossen. Nach Wiedererreichbarkeit wurden die Artefakte in den geforderten Serverordner übertragen, ohne Neuberechnung. Genau 96 Organismen bis maximal t=128; h ausschließlich zu t=16,32,48,128 gespeichert. Ein einziges NCA, Original-Task20-R1-Checkpoint; Parameter unverändert, sämtliche Winkel in jedem Schritt bitgenau statisch. Kein NCA-Training. Quellordner unverändert.

Die Figur zeigt ausschließlich den vorab festgelegten Testorganismus 0 je σ (Pose 0°), keine Auswahl nach Ergebnis. Grau sind wahre Positionen, Pfeile zeigen den Fehler, schwarze Umrandungen markieren nur zur Illustration die wahre F-Region. Farbe kodiert wahres u. Sie ist kein Probe-Input.

![Positionsprobes](position_probes.png)

**Pilot abgeschlossen. Keine automatische Folgeaufgabe.**
