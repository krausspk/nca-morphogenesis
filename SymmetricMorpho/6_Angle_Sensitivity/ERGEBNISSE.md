# Räumliche Sensitivität für einmalige Winkelimpulse

Alle Läufe verwenden den unveränderten Phase-B-Checkpoint aus Experiment 3.
Der vollständige Zustand bei Schritt 512 wurde gespeichert. Nur die
Phase der jeweils ausgewählten Zelle wurde einmalig verschoben. Die
Logits unmittelbar vor und nach dem Impuls waren bitgleich. Kontrolle
und SHAM durchliefen denselben dynamischen Horizont.

## Pilot für die Wahl des Horizonts

| Puls | Verzweigungen | Mindestens ein Fehler nach 512 / 1.024 | Mindestens einmal wieder exakt nach 512 / 1.024 | Exakt am Ende nach 512 / 1.024 |
|---|---:|---:|---:|---:|
| +90° | 4.608 | 8 / 8 | 1 / 1 | 4.601 / 4.601 |
| +180° | 4.608 | 29 / 29 | 15 / 15 | 4.594 / 4.594 |

Der späteste erste Fehler im Pilot trat nach 95 Schritten auf.
Der Hauptlauf verwendet 512 Folgeschritte und prüft beide Pulse
für alle 576 Positionen. Die Auflösung des Hauptexperiments
beträgt 256 unabhängige Startzustände je Position.

## Vollständiger Positionsscan

Alle 256 Starts blieben seit der ersten exakten Bildung bis Schritt
512 pixelgenau. Es gab keine Ausschlüsse. Alle 256 ungepulsten
Kontrollen blieben bis Schritt 1.024 exakt. Die SHAM-Fortsetzungen
stimmten bitgenau mit der Kontrolle überein. Der Hauptlauf umfasst
alle **294.912** Kombinationen aus Start, Zellposition und Impuls.

| Region der gestörten Zelle | Zellen | ≥1 Pixelfehler bei +90° | ≥1 Pixelfehler bei +180° |
|---|---:|---:|---:|
| J selbst | 21 | 0/5.376 | 180/5.376 (3,35 %) |
| Direkter Außenrand | 42 | 148/10.752 (1,38 %) | 979/10.752 (9,11 %) |
| Weitere Umgebung, Abstand 2–7 | 273 | 0/69.888 | 0/69.888 |
| Ferner Hintergrund, Abstand ≥8 | 240 | 0/61.440 | 0/61.440 |

Alle +90°-Fehler gingen von vier direkten Randpositionen aus.
Bei +180° reagierten 14 Randzellen und eine Zelle des J. Insgesamt
war das J am Ende in 147.349/147.456 (+90°) bzw. 146.931/147.456
(+180°) Verzweigungen exakt. Von den betroffenen Fortsetzungen wurden
45/148 bzw. 637/1.159 mindestens einmal wieder exakt. Die maximal
beobachtete Fehlerzahl betrug fünf bzw. vier Pixel. Der späteste
erste Fehler lag bei Schritt +98 bzw. +32. Die späteste erstmalige
Rückkehr trat bei +122 bzw. +77 auf.

Die 95-%-Bootstrapintervalle über ganze Seed-Organismen betragen
am direkten Rand 1,18–1,56 % für +90° und 8,79–9,44 % für +180°.
Die Positionen sind für diese Statistik fest.

### Kritische Positionen und Erholung

Koordinaten sind (Zeile, Spalte) relativ zur Samenzelle, mit modularen
Indizes als kurze vorzeichenbehaftete Offsets geschrieben. Zunehmende
Zeilen gehen im Bild nach unten.

| Position | Lage | Betroffen bei +90° | Betroffen bei +180° | Bei stärker wirkendem Puls exakt am Ende |
|---|---|---:|---:|---:|
| (−3, +1) | Knapp unter dem oberen Balken am langen Schenkel | 109/256 | 0/256 | 186/256 |
| (−3, +3) | Rechts vom langen Schenkel unter dem Balken | 0/256 | 256/256 | 256/256 |
| (+2, −5) | Direkt links am kurzen Haken | 0/256 | 214/256 | 46/256 |
| (+1, −4) | Oberes Ende des kurzen Hakens im J | 0/256 | 180/256 | 76/256 |

Bei (−3,+3) verursachte +180° in jedem Organismus genau einen
vorübergehenden Pixelfehler. Der erste Fehler trat nach 7–9
Schritten auf, die Rückkehr im Median nach 19. Keine der vier
direkten Nachbarpositionen verursachte mit einem der beiden Pulse
einen Fehler. Bei (+2,−5) blieb der Fehler häufiger erhalten.
Von 214 betroffenen Starts erholten sich nur vier innerhalb des
Testfensters. Die stärkste +90°-Position (−3,+1) reagierte im
Median nach 24 Schritten und blieb beim +180°-Impuls durchgehend
exakt. Die Pulsgröße allein sagt die Empfindlichkeit einer
einzelnen Position daher schlecht vorher.

In Experiment 5 wurde beim stärkeren der beiden 2×2-Randpatches
nach +180° in 253/256 Fortsetzungen mindestens ein Fehler
beobachtet. In diesem Einzelzellscan verursachte nur eine der vier
zugehörigen Positionen (Index 45) überhaupt Fehler, in 9/256
Fortsetzungen. Die Vergleichsläufe verwenden verschiedene
Startstichproben und Horizonte. Ein 2×2-Effekt lässt sich daher
aus diesen Einzelzellraten weder direkt auf eine Zelle zurückführen
noch quantitativ in Einzelbeiträge zerlegen.

## Räumliche Korrelate

Die Rangkorrelationen beziehen sich auf feste Zellpositionen mit
Torusabstand höchstens drei zum J. Die Startmittel je Position
gehen gemeinsam in die Berechnung ein.

| Korrelat der Fehlerwahrscheinlichkeit | Spearman ρ bei +90° | Spearman ρ bei +180° |
|---|---:|---:|
| Mittlere absolute Winkeländerung | −0,251 | −0,373 |
| Zirkuläre Winkelstreuung (1−R) | −0,251 | −0,366 |
| Stärke des 16D-Gradienten | +0,277 | +0,427 |
| Stärke des Laplace-Terms | +0,200 | +0,290 |
| RMS-Änderung von h durch den Puls nach einem Update | +0,237 | +0,463 |

Innerhalb dieses Ausschnitts traten Fehler vor allem bei langsam
bewegten Winkeln und starken 16D-Gradienten auf. Alle vier oben
genannten empfindlichen Positionen haben mittlere absolute
Winkelschritte von höchstens 0,0084 rad. Innerhalb des direkten
Rands allein bleibt der Zusammenhang mit dem Gradienten positiv
(ρ=0,479 und 0,192), während der Zusammenhang mit der
Winkelbewegung je nach Puls das Vorzeichen wechselt
(ρ=−0,299 und +0,131). Große Gradienten oder geringe
Winkelbewegung reichen somit als Vorhersage für eine konkrete
Randzelle nicht aus.

Die gewichteten Cosinus- und Sinuskomponenten der relativen Phase
zur fernen Referenz erreichten im Ausschnitt Beträge von ρ≤0,077.
An den vier empfindlichen Positionen beträgt die Phasenbindung
an die ferne Referenz nur etwa 0,03–0,04. Ein gemeinsamer
stationärer Phasenwert relativ zum Hintergrund lässt sich diesen
Positionen in diesem Zeitfenster kaum zuordnen. Die Korrelationen
beschreiben räumliche Zusammenhänge. Die Einzelzellpulse liefern
die kausale Evidenz für die Wirkung der ausgewählten Winkel bei
diesem Checkpoint, an diesem Ankerzeitpunkt und für diese Pulse.

## Dateien

- [Ausschnitt der Sensitivitätskarten](runs/main_v1/sensitivity_zoom.png)
- [Vollständige 24×24-Sensitivitätskarten](runs/main_v1/sensitivity_maps.png)
- [Winkelbewegung, Winkelstreuung und Gradienten](runs/main_v1/mechanistic_correlates.png)
- [Gepaarte Beispielverläufe](runs/main_v1/paired_examples.png)
- [Numerische Zusammenfassung](runs/main_v1/summary.json)
- [Versuchsprotokoll und Reproduktion](README.md)
