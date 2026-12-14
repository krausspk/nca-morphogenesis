# Verborgene Zustandsdynamik des stabilen J

Alle **256/256** unabhängigen Kontrollläufe blieben von ihrer ersten
exakten Bildung bis Schritt 4.096 pixelgenau. Die Erstbildung lag bei
26–30 Schritten, im Median bei 27. Kein Start wurde ausgeschlossen.
Alle Messungen stammen aus Inferenz mit dem unveränderten
Phase-B-Checkpoint. Das Hauptfenster umfasst t=1.024–4.096.

## A · h bleibt in Bewegung, während das sichtbare J stabil bleibt

Zeitliche Streuung und Schrittänderung sind RMS-Werte pro Kanal,
zunächst je Zelle und Organismus berechnet und dann regional gemittelt.
Der Parallelanteil ist der Anteil der jeweils summierten Quadrate
entlang des normierten Readout-Vektors. Seine Norm beträgt 1,582.
Die 16 Koeffizienten und der Bias stehen in den numerischen Ergebnissen.

| Region | Zeitliche h-Streuung | h-Schritt-RMS | Parallelanteil der Varianz | Parallelanteil der Schrittenergie | Logit-SD | Sigmoid-SD |
|---|---:|---:|---:|---:|---:|---:|
| J | 0,10046 | 0,01312 | 47,9 % | 53,3 % | 0,414 | 2,38 × 10⁻⁶ |
| Direkter Rand | 0,04090 | 0,00476 | 26,7 % | 30,4 % | 0,141 | 7,11 × 10⁻⁶ |
| Weitere Umgebung | 0,05436 | 0,00818 | 11,7 % | 14,4 % | 0,119 | 1,33 × 10⁻⁷ |
| Ferner Hintergrund | 0,000297 | 0,0000719 | 7,4 % | 12,2 % | 0,000466 | 1,95 × 10⁻¹⁰ |

Die 95-%-Intervalle über ganze Organismen für den h-Schritt-RMS
betragen 0,013065–0,013162 im J und 0,004742–0,004767 am Rand.
Im J fällt knapp die Hälfte der h-Varianz in die readout-wirksame
Richtung. Der mittlere J-Logit liegt bei +12,84, der mittlere
Rand-Logit bei −10,93. Die Logits schwanken, doch in diesen
gesättigten Bereichen ändern sich die Wahrscheinlichkeiten
nur im Millionstelbereich. Der verbleibende Teil der h-Varianz
liegt orthogonal zum linearen Readout.

Die ferne Region ist heterogen. An Abstand 8 beträgt der
h-Schritt-RMS noch 1,93 × 10⁻⁴, an Abstand 14 etwa 3,82 × 10⁻⁷
und an Abstand 17 rund 6,93 × 10⁻¹⁰. Die zeitliche Streuung
bei Abstand 17 beträgt 2,43 × 10⁻⁸ und liegt unter der
Aktivitätsschwelle. Dort ist h in der verwendeten Rechengenauigkeit
praktisch ruhend, obwohl θ mit rund 0,163 rad pro Schritt rotiert.

Der Abstand zwischen den h-Mittelzuständen der ersten und letzten
256 reifen Schritte liegt im J bei 0,01586 RMS und am Rand
bei 0,00994. Diese Differenz misst Änderungen über das Fenster
und enthält auch Einflüsse unvollständig gemittelter Rhythmen.

## B · Rhythmen und Wiederkehr im vollen Zustandsraum

| Region | Kanalverläufe mit aufgelöster Dominante | Median der Perioden aufgelöster Kanäle | Peak des regionalen Leistungsmittels |
|---|---:|---:|---:|
| J | 96,4 % | 43,12 Schritte | 41,37 Schritte |
| Direkter Rand | 98,5 % | 47,08 Schritte | 63,02 Schritte |
| Weitere Umgebung | 62,0 % | 41,80 Schritte | 47,08 Schritte |
| Fern | 9,18 % | 37,93 Schritte | 37,93 Schritte |

Im J liegen die mittleren 80 % der aufgelösten Kanalperioden
zwischen 41,37 und 78,77 Schritten, am Rand zwischen 41,37 und
63,02. Der Leistungsanteil im Band der Hauptfrequenz liegt im
Mittel bei 66,7 % im J und 51,8 % am Rand. Um das Doppelte
der Hauptfrequenz liegen im J zusätzlich durchschnittlich 3,4 %
und am Rand 1,1 %. Die spektrale RMS-Bandbreite beträgt 0,00809
bzw. 0,00651 pro Schritt. Die regionalen Spektren zeigen mehrere
Zeitskalen. Die 38,5-Schritt-Referenz des fernen Winkels liegt
nahe bei einem Teil der schwachen fernen h-Signale. Nur 9,18 % der
fernen Kanalverläufe haben überhaupt eine aufgelöste Dominante,
und 36,0 % dieser aufgelösten Verläufe liegen im Referenzband.

Der gesamte 9.216D-h-Zustand hat bei Verzögerung 43 einen
mittleren RMS-Rückkehrabstand von 0,06571, bei Verzögerung 48
von 0,06345 und bei 512 von 0,09494. Die 16D-Zellen des J liegen
bei Verzögerung 43 im Mittel noch 0,08798 RMS auseinander.
Es gibt also wiederkehrende Komponenten in deutlich bewegten
Zellen. Die geprüften Zeitverzögerungen zeigen keine genaue
Rückkehr des ganzen Gitters. Die Daten legen Rhythmen und
zusätzliche langsamere oder unregelmäßigere Komponenten nahe.
Eine eindeutige Klassifikation der Gesamtdynamik bleibt offen.

## C · Effektive Dimension hängt von der Stichprobe und Zentrierung ab

Die Einzelzell-PCA ergibt für aktive J-Zellen eine mittlere
Participation Ratio (PR) von 1,34. Die ersten drei PCs erklären
im Mittel 99,18 % der lokalen Varianz. An direkten Randzellen
betragen die Werte 1,97 und 96,56 %. Drei PCs können damit viele
einzelne Zellzeitreihen gut darstellen.

| PCA über 16D-Beobachtungen | PR | Varianz in PC1–PC3 |
|---|---:|---:|
| Ein Organismus, gemeinsames Mittel, über 256 Organismen gemittelt | 1,24 | 98,09 % |
| Ein Organismus, nach Abzug der Zellzeitmittel | 2,09 | 88,31 % |
| 256 Organismen, gemeinsames globales Mittel | 1,24 | 98,08 % |
| 256 Organismen, seed-relatives anatomisches Mittel je Position | 2,37 | 85,82 % |

Die beiden unabhängigen Starthälften ergeben für die gepoolte
rein zeitliche Kovarianz PR 2,089 bzw. 2,084. Im J liegt die
regionale, um Zellmittel bereinigte PR eines Organismus bei
2,34 im frühen und 2,38 im reifen Fenster. Am Rand liegt sie
bei 3,03 bzw. 3,07. Nach Teilung des reifen Fensters bleiben
die beiden Hälften ähnlich (J 2,38 und 2,38, Rand 3,09 und 3,06).

Bei einer separaten zeitlichen PCA, die das ganze h-Gitter je
Zeitpunkt als einen 9.216D-Vektor behandelt, ergeben die zwei
vorausgewählten Beispiele **PR 28,46 bzw. 27,42**. Ihre ersten
drei PCs erklären nur 20,84 % bzw. 21,91 % der Varianz. Die
geringe lokale Dimension überträgt sich somit in diesen beiden
Beispielen nicht auf das vollständige räumliche Bewegungsmuster.

## D · Räumliche Ähnlichkeit und zeitliche Kohärenz

Die benachbarten mittleren h-Vektoren im fernen Hintergrund
unterscheiden sich im RMS nur um 2,48 × 10⁻⁵, am direkten
Rand um 0,495 und im J um 0,359. Für die zentrierte Bewegung
beträgt die mittlere Vektorkorrelation bei Verzögerung null
im J −0,023, am Rand +0,185 und in der weiteren Umgebung
+0,283. Der Wert +0,517 im fernen Hintergrund enthält nur
messbare korrelierte Beiträge oberhalb der Bewegungsschwelle,
während extrem kleine Beiträge als null geführt werden.
Auf der ausgewählten fernsten Vergleichsreihe lag kein
Kreuzkorrelationspeak über der Diagnosegrenze.

Am oberen Balken zeigen die gestützten Nachbarkanten
beispielsweise maximale Korrelationen bei +8, +10, −5
und +7 Schritten. Am Rand treten bei aufeinanderfolgenden
Kanten positive und negative Verzögerungen auf (u. a. +4,
+3, −3, −1). Die räumliche Organisation unterscheidet sich
zwischen Balken, Schenkel, Rand und Hintergrund. Die
Verzögerungsfolgen liefern keinen robusten Hinweis auf eine
einheitlich gerichtete Ausbreitung entlang dieser Linien.

## E · Winkelbezug und archivierte Task-6-Sensitivität

Bei Verzögerung null beträgt das mittlere `|r|` zwischen
h-Signalen und sin θ im J 0,624, am Rand 0,526 und fern 0,083.
Für cos θ sind es 0,500, 0,525 und 0,086. Die gemeinsame
dynamische PC1 eines Organismus erreicht mit sin θ 0,604
im J und 0,557 am Rand. Der Zusammenhang mit Δθ ist zeitlich
verschoben teilweise stärker. Am Rand steigt das mittlere
`|r|` von 0,322 bei null auf bis zu 0,476 über die geprüften
Verzögerungen. Korrelationen der fast konstanten Winkelinkremente
im fernsten Gebiet bleiben maskiert. Diese Beziehungen
belegen Ko-Variation im ungestörten Verlauf.

Die beiden vollständigen Task-6-Sensitivitätskarten wurden
aus dem Archiv geladen und seed-relativ abgeglichen. Die
folgenden Spearman-Korrelationen vergleichen Startmittel
an festen Positionen, getrennt nach Puls.

| Ortsbereich und Puls | h-Gradient | h-Schritt-RMS | Laplace-Term | Absoluter Winkelschritt | Lokale PCA-PR |
|---|---:|---:|---:|---:|---:|
| Abstand ≤3, +90° | +0,276 | −0,218 | +0,200 | −0,238 | +0,221 |
| Abstand ≤3, +180° | +0,428 | −0,286 | +0,290 | −0,367 | +0,396 |
| Nur Rand, +90° | +0,472 | −0,253 | +0,487 | −0,215 | +0,139 |
| Nur Rand, +180° | +0,197 | +0,249 | +0,214 | +0,161 | +0,058 |

Der h-Gradient charakterisiert die räumliche Fehlerrate in
beiden Pulsen stärker als der absolute Winkelschritt. Am Rand
bei +180° ist der h-Schritt-RMS das stärkere der beiden
Bewegungsmaße, aber auch dort bleibt der Zusammenhang moderat.
Für +90° haben die vier empfindlichen Randpositionen im
Mittel Gradienten-RMS 2,84 gegenüber 2,32 an den 38 übrigen
Randpositionen. Für +180° beträgt der entsprechende
Kontrast 2,46 gegenüber 2,32. Die PCA-Positionen und
Zeitverläufe der Hotspots unterscheiden sich, ohne dass
eine einzelne Größe beide Pulsantworten trennt.

Beispielsweise hat (−3,+1), der stärkste +90°-Hotspot,
h-Schritt-RMS 0,00411 und Gradienten-RMS 2,92. Bei
(−3,+3), dem durchgehend vorübergehend gestörten
+180°-Hotspot, sind es 0,00494 und 2,88. Die
Zeitreihen dieser Orte zeigen deutlich kleinere
Winkelbewegungen als im fernen Hintergrund, während
h messbar variiert. Task 6 belegt eine kausale
Wirkung bestimmter Winkelimpulse auf die sichtbare Form.
Die hier gemessenen 16D-Unterschiede sind Beobachtungsbefunde.

## Abbildungen

- [16D-Aktivität und Readout](runs/precision_v2/01_h_activity_maps.png)
- [Mittel- und Streukarten je Kanal](runs/precision_v2/01_channels_mean.png) · [Standardabweichungen](runs/precision_v2/01_channels_std.png)
- [Zellzeitreihen aus zwei Starts](runs/precision_v2/02_cell_traces.png)
- [Spektren, Autokorrelation und Frequenzkarte](runs/precision_v2/03_power_spectra.png)
- [Drei PCA-Ebenen und volle 16D-Wiederkehr](runs/precision_v2/04_pca_trajectories.png) · [9.216D-PCA zweier Beispielgitter](runs/precision_v2/04_full_grid_examples.png)
- [Raum-Zeit-Diagramme und Nachbarverzögerungen](runs/precision_v2/05_space_time.png)
- [Winkel-h-Korrelationen](runs/precision_v2/06_angle_h_coupling.png)
- [Task-6-Hotspots und h-Merkmale](runs/precision_v2/07_task6_hotspot_comparison.png)
- [Protokoll und Reproduktion](README.md) · [Numerische Zusammenfassung](runs/precision_v2/summary.json)
