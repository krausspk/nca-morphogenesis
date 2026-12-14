# Phasenorganisation und lokale Winkelimpulse

Alle 256 unabhängigen Kontrollstarts bildeten zwischen Schritt 26 und 29
ein exaktes J (Median 27) und blieben von der ersten exakten Bildung
bis Schritt 4.096 ununterbrochen pixelgenau. Die mittlere Soft-IoU am
Ende betrug 0,999914. Alle Anker bei Schritt 512 waren geeignet.
Es wurde ausschließlich der archivierte Phase-B-Checkpoint verwendet.

## Rotierender Hintergrund und räumliche Struktur des J

Die folgenden Mittelwerte stammen aus 256 Starts, jeweils über
das Zeitfenster 1.024–4.096. Die Referenzzelle liegt seed-relativ bei
(10, 11) und ist auf dem Torus 17 Kanten vom J entfernt.

| Region | Zellen je Start | Mittlere Winkelgeschwindigkeit (rad/Schritt) | Räumliche SD der mittleren Geschwindigkeiten | R zur fernen Referenz | Nachbarbindung | Mittlerer absoluter Nachbarwinkel (rad) |
|---|---:|---:|---:|---:|---:|---:|
| J | 21 | +0,094015 | 0,066878 | 0,00165 | 0,43313 | 1,53157 |
| Direkter äußerer Rand | 42 | −0,000001 | 0,000014 | 0,00138 | 0,99854 | 0,31102 |
| Ferner Hintergrund (Abstand ≥8) | 240 | −0,163344 | 0,0000043 | 0,999979 | 0,999984 | 0,04294 |

Im fernen Hintergrund rotieren alle gemessenen Zellen negativ mit
rund 38,5 Schritten pro Umlauf. Die mittlere absolute
Geschwindigkeitsdifferenz an einer Hintergrundkante betrug
1,93 × 10⁻⁶ rad pro Schritt. Ihre relativen Phasen bleiben über
das Zeitfenster fast konstant und nahe an null.

Im J machen 71,37 % der Zellen mindestens einen vollen positiven
Nettoumlauf. Die übrigen 28,63 % bleiben in einem entfalteten
Winkelintervall unter einer Umdrehung. Auch der gesamte direkte
Außenrand bleibt in solchen begrenzten Intervallen. Er ist intern
stark phasengebunden, obwohl ihm wegen der Rotation der fernen
Referenz kein stabiler Phasenwinkel relativ zu dieser Referenz
zugeordnet werden kann. Die mittlere Bindung an die Referenz
erreicht ab Abstand sechs bereits 0,987 und ab Abstand acht
mindestens 0,9999 im Mittel pro Abstandsschale. Für die
räumliche Struktur am J sind deshalb neben φ und R insbesondere
die Karten der Geschwindigkeit und Umdrehungsrichtung aussagekräftig.

## Lokale Störimpulse ab Schritt 512

Die Tabelle fasst je Lage und Winkel zwei Patchplatzierungen
auf denselben 256 Ausgangsorganismen zusammen. Eine Rückkehr
verlangt Patch- und Kantenfehler ≤0,10 rad für 64 aufeinanderfolgende
Schritte. Der lokale Patchfehler wird dabei um einen gemeinsamen
Hintergrundoffset korrigiert. Alle Zahlen beziehen sich auf die
2.048 Updates nach dem Eingriff.

| Lage und Impuls | Relative Rückkehr | Durchgehend pixelgenau | Exakt am Ende | Höchstens zwei Fehler am Ende |
|---|---:|---:|---:|---:|
| Fern, 90° | 0/512 | 512/512 | 512/512 | 512/512 |
| Fern, 180° | 0/512 | 512/512 | 512/512 | 512/512 |
| Zufälliger Hintergrund, 90° | 0/512 | 512/512 | 512/512 | 512/512 |
| Zufälliger Hintergrund, 180° | 0/512 | 512/512 | 512/512 | 512/512 |
| Am J, 90° | 1/512 | 484/512 | 484/512 | 489/512 |
| Am J, 180° | 1/512 | 257/512 | 279/512 | 499/512 |

Kontrolle und SHAM stimmten über die gesamte gepaarte Fortsetzung
überein. Die beiden Fälle relativer Rückkehr am J kehrten auch
absolut zur Kontrolle zurück. Ihre ersten 64er-Fenster begannen
94 bzw. 155 Schritte nach dem Eingriff. Kein Lauf erfüllte das
vorab definierte Kriterium für ein wieder kohärentes,
global phasenverschobenes Endfeld.

### Ferner Hintergrund

Die mittleren lokalen Phasenfehler blieben nach 2.048 Updates
bei rund 1,571 rad bzw. 3,142 rad, also beim ursprünglichen
90°- bzw. 180°-Offset. Die Frequenzabweichung des Patches war
in den letzten 64 Schritten kleiner als 10⁻⁶ rad pro Schritt.
In der ersten Außenschale betrug der mittlere späte Fehler
etwa 8 × 10⁻⁶ rad. Der gemessene gemeinsame Offset des übrigen
Hintergrunds blieb unter 0,001 rad. Die gestörten Zellen liefen also
mit derselben Frequenz weiter, behielten aber ihre verschobene
Phase gegenüber ihren direkten Nachbarn.

Damit zeigt der Hintergrund eine sehr enge Frequenz- und
Phasenordnung im ungestörten Lauf. Auf die getesteten Impulse
in fernen Vierergruppen reagiert diese Ordnung über 2.048 Schritte
ohne erkennbare Phasenanziehung. Das passt zur sehr schwachen
gerichteten Wahrnehmung an diesen Stellen. Die beiden zentralen
h-Gradienten haben dort bei Schritt 512 gemeinsam im Mittel
RMS 2,52 × 10⁻⁷, an den Randpatches dagegen 2,14. Bei exakt
räumlich konstantem h fällt die Winkelabhängigkeit der
Wahrnehmung aus der Modellgleichung heraus. Die gemessenen
Gradienten machen diesen Grenzfall plausibel.

### Direkte Umgebung des J

Die Form reagierte auf diese Eingriffe stark ortsabhängig. Beim
180°-Impuls blieben an einer Platzierung 254/256 J durchgehend
exakt, an der anderen 3/256. Am Ende waren es 256/256 bzw.
23/256. Erste Fehler traten nach 4–66 Schritten auf. Beim
90°-Impuls lagen die entsprechenden durchgehend exakten Anzahlen
bei 255/256 und 229/256. Die Randimpulse breiteten sich nach
der Phasenkorrektur deutlich stärker aus als die fernen Impulse.
Eine wieder exakte Form war dabei auch bei fortbestehendem
lokalem Phasenfehler möglich.

## Abbildungen und Reproduktion

- [Phasenkarten, Bindung und Winkelgeschwindigkeit](runs/main_v1/phase_maps.png)
- [Phasenantwort aller Eingriffe](runs/main_v1/paired_phase.png)
- [Raum-Zeit-Diagramme und Wiederherstellungskarten](runs/main_v1/space_time_recovery.png)
- [Gepaarte Formerhaltung, Soft-IoU und Rückkehr](runs/main_v1/paired_shape.png)
- [Versuchsprotokoll und Befehle](README.md)
- [Numerische Ergebnisse je Platzierung und Impuls](runs/main_v1/results.json)
