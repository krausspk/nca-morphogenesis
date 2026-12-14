# Langzeitstabilität des Steerable NCA

Ausgangspunkt war der archivierte Kontrollcheckpoint aus Experiment 2.
Beide Phasen trainierten dieselbe lokale Regel weiter. Architektur,
Initialisierung und relativ zur Samenzelle festgelegte J-Pose wurden
übernommen.

## Training und Auswahl

Phase A erreichte nach 1.800 Updates auf 64 Validierungsstarts
64/64 durchgehend exakte J von Schritt 32 bis 48 und bis 128,
55/64 bis 256 und 50/64 bis 512. Damit wurde die vorab bestimmte
90-%-Schwelle bis 512 verfehlt. Der Checkpoint nach 1.800 Updates
wurde als Ausgangspunkt für Phase B ausgewählt.

Die frühen Fähigkeiten blieben während des Weitertrainings zeitweise
gefährdet. Der A-Zwischenstand nach Update 1.600 hatte 0/64
durchgehend exakte J im frühen Fenster und war damit von der Auswahl
ausgeschlossen. Nach Update 1.800 waren es wieder 64/64.

Im Pooltraining kamen frische Seed-Starts und bereits entwickelte
Zustände mit unveränderten Winkeln zu gleichen Teilen vor. Nach
200 Updates erreichte Phase B erstmals 64/64 durchgehend exakte
J bis Schritt 512 in der Validierung.
Der Stand nach Update 1.100 lag mit 57/64 im frühen Fenster
unter der Auswahlgrenze. Ausgewählt wurde Update 1.500 mit
64/64 durchgehend exakten J bis 512 und der höchsten mittleren
Soft-IoU unter den Ständen mit gleicher Stabilität.

## Gepaarter Abschlusstest

Alle Modelle wurden auf denselben 256 frischen Seed-Starts bis Schritt
512 geprüft. Die Tabelle zeigt bei Anfangswinkel 0° jeweils die Zahl
exakter J am angegebenen Schritt und die Teilmenge, die seit Schritt 32
durchgehend exakt war.

| Schritt | Kontrolle exakt / durchgehend | Phase A exakt / durchgehend | Phase B exakt / durchgehend |
|---|---:|---:|---:|
| 48 | 256 / 256 | 256 / 256 | 256 / 256 |
| 64 | 16 / 16 | 256 / 256 | 256 / 256 |
| 96 | 0 / 0 | 256 / 256 | 256 / 256 |
| 128 | 0 / 0 | 256 / 256 | 256 / 256 |
| 256 | 0 / 0 | 223 / 217 | 256 / 256 |
| 512 | 0 / 0 | 207 / 188 | 256 / 256 |

| Kennzahl bei 0° | Kontrolle | Phase A | Phase B |
|---|---:|---:|---:|
| Erste exakte Bildung, Median (Spanne) | 27 (25–28) | 29 (27–32) | 27 (26–29) |
| Läufe mit einem Fehler nach erster exakter Bildung | 256 | 68 | 0 |
| Erster Folgefehler, Median der betroffenen Läufe | 62 | 224 | – |
| Pixelfehler bei erster Abweichung, Mittel der betroffenen Läufe | 1,098 | 1,000 | – |
| Mittlere Soft-IoU über 0–512 | 0,275 | 0,956 | 0,965 |
| Mittlere Soft-IoU bei 512 | 0,044410 | 0,986326 | 0,999908 |

Phase A verzögerte die erstmalige exakte Formbildung im Median um
zwei Schritte. Phase B erreichte wieder den Median der Kontrolle.
Im 0°-Test blieb jedes Phase-B-J bereits ab seiner jeweils ersten
exakten Bildung bis zum Testende pixelgenau.

### Vier gepaarte Orientierungen

| Globale Anfangsorientierung | Kontrolle durchgehend 32–512 | Phase A durchgehend 32–512 | Phase B durchgehend 32–512 |
|---|---:|---:|---:|
| 0° | 0/256 | 188/256 | 256/256 |
| 90° | 0/256 | 188/256 | 256/256 |
| 180° | 0/256 | 188/256 | 256/256 |
| 270° | 0/256 | 187/256 | 256/256 |

Bei Phase A wechselte genau eine gepaarte Trajektorie zwischen 0° und
270° die Klassifikation der durchgehenden Exaktheit. Über die ersten
32 Schritte blieb die geometrische Prüfung für Phase B in Float32
bei maximal 1,22 × 10⁻⁵ im Zustand, 7,63 × 10⁻⁶ rad im Winkel und
2,91 × 10⁻⁵ in den Logits. In Float64 betrugen die Maxima
2,48 × 10⁻¹⁴, 1,42 × 10⁻¹⁴ rad und 6,04 × 10⁻¹⁴.
Der Test umfasst jede Vierteldrehung mit Nullverschiebung und
drei periodischen Verschiebungen.

## Interne Dynamik

| Schritt | Phase B, RMS-Schrittänderung von h | Mittlerer absoluter Winkelschritt (rad) | Mittlere Nachbarkohärenz |
|---|---:|---:|---:|
| 48 | 0,02626 | 0,14674 | 0,854 |
| 128 | 0,00891 | 0,14026 | 0,784 |
| 256 | 0,00862 | 0,13914 | 0,796 |
| 512 | 0,00902 | 0,13933 | 0,720 |

Die 16D-Schrittänderung sinkt nach der Formbildung und bleibt von
Schritt 128 bis 512 in derselben Größenordnung. Auch bei pixelgenauem
J ändern sich die Winkel bei Schritt 512 im Mittel um rund 8° pro
Schritt. Das sichtbare Muster bleibt auf dem Testhorizont stabil,
während der vollständige interne Zustand dynamisch bleibt.

## Dateien

- [Trainingsplan und Befehle](README.md)
- [Ausgewählter Phase-B-Checkpoint](runs/stability_v1/phase_b/best.pt)
- [Gepaarte Beispieltrajektorie](runs/stability_v1/paired_trajectory.png)
- [Zeitverläufe von Form und interner Dynamik](runs/stability_v1/test_curves.png)
- [Messwerte aller Modelle und Drehungen](runs/stability_v1/results.json)
