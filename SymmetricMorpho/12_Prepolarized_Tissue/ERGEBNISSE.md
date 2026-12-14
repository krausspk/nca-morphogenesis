# Task 12 · Morphogenese im vorpolarisierten Gewebe

Der F-Basisversuch mit perfekter gemeinsamer Anfangspolarität ist abgeschlossen.

**F_r2 bildete in 128/128 neuen Teststarts das F an der vorgegebenen Seedposition und in der durch φ vorgegebenen Orientierung. 128/128 blieben bis t=4096 seit der ersten exakten Formation pixelgenau.** Die Winkel waren während Training und Simulation dynamisch aktualisierbar.

## Geometrie, Modell und Aufwand

Zielrotation und inverse Kanonisierung wurden für alle 576 Seedorte und alle vier Posen numerisch geprüft. Positive Vierteldrehung transformiert relative Offsetkoordinaten als (ΔZeile, ΔSpalte) → (−ΔSpalte, ΔZeile). Bei einer ganzen Gitterdrehung wird zusätzlich der Seedort als (Zeile, Spalte) → (23−Spalte, Zeile) transformiert. θ nimmt gleichzeitig um π/2 zu.

Die gemeinsame Rotation von h, Seed, θ und Ziel ergab über 32 Schritte maximale Float32-Abweichungen von 1.19e-07 in h, 3.81e-06 rad in θ und 1.19e-07 in den Logits. Der größte Float64-Fehler betrug 7.11e-15. Die ursprüngliche φ=0-Initialisierung und der auf eine vorgeschriebene Pose beschränkte Morphologie-Loss stimmen bitgenau mit der Referenz überein.

Der Smoke-Test mit 50 Updates benötigte 1.702 Sekunden, entsprechend 0.03404 s/Update. Der gemessene Peak betrug 85.1 MiB belegten und 726.0 MiB reservierten CUDA-Speicher. Graph-/Eager-Training und die Wiederaufnahme von Optimizer und RNG wurden bitgleich geprüft.

Regulär wurden 8000 Adam-Updates mit 275.41 Sekunden reiner Updatezeit ausgeführt. Validierung, Audit, Setup und Diagnostik kommen hinzu. Alle GPU-Phasen liefen seriell. Es gab keine Winkelstrafe, keine zusätzliche Nachbarkopplung und keine nachträgliche Auswahl einer erfolgreichen Zielpose.

## Vollständige Trainingsübersicht

| Lauf | Trainingsseed | Updates | Bester Checkpoint | Frühe Exaktheit | 0° / 90° / 180° / 270° | Soft-IoU | Trainingszeit s |
|---|---:|---:|---:|---:|---|---:|---:|
| F_r1 | 125720 | 4000 | 3300 | 64/64 | 16/16 / 16/16 / 16/16 / 16/16 | 0.999723 | 137.45 |
| F_r2 | 125721 | 4000 | 3600 | 64/64 | 16/16 / 16/16 / 16/16 / 16/16 | 0.998538 | 137.96 |

Die zufälligen Trainingsposen von F_r1 verteilten sich auf 8083 / 7990 / 7925 / 8002 Organismen (0° / 90° / 180° / 270°).

Die zufälligen Trainingsposen von F_r2 verteilten sich auf 8124 / 8056 / 7927 / 7893 Organismen (0° / 90° / 180° / 270°).


Die Auswahl benutzt ausschließlich 64 feste Validierungsstarts, 16 je Orientierung. Zuerst zählt durchgehende pixelgenaue Exaktheit t=32…48, danach der mittlere Soft-IoU. Das Auswahlkriterium ist über Pilot und Fortsetzung identisch. Die unabhängigen Testdaten werden dabei nicht betrachtet.

## Vorgeschriebene Position und Orientierung im Test

| Lauf | Horizont | φ | Starts | Exakt gebildet bis 48 | Median Bildung t | Exakt bei 48 | Seit Formation durchgehend exakt | Ende exakt | Median Ausfall t | Endfehler Ø | Exakte falsche Pose am Ende |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F_r1 | 128 | gesamt | 64 | 64/64 | 28 | 64/64 | 0/64 | 0/64 | 73 | 1.000 | 0 |
| F_r1 | 128 | 0 | 16 | 16/16 | 28 | 16/16 | 0/16 | 0/16 | 73 | 1.000 | 0 |
| F_r1 | 128 | 90 | 16 | 16/16 | 28 | 16/16 | 0/16 | 0/16 | 73 | 1.000 | 0 |
| F_r1 | 128 | 180 | 16 | 16/16 | 28 | 16/16 | 0/16 | 0/16 | 73 | 1.000 | 0 |
| F_r1 | 128 | 270 | 16 | 16/16 | 28 | 16/16 | 0/16 | 0/16 | 73 | 1.000 | 0 |
| F_r2 | 128 | gesamt | 64 | 64/64 | 31 | 64/64 | 64/64 | 64/64 | — | 0.000 | 0 |
| F_r2 | 128 | 0 | 16 | 16/16 | 31 | 16/16 | 16/16 | 16/16 | — | 0.000 | 0 |
| F_r2 | 128 | 90 | 16 | 16/16 | 31.5 | 16/16 | 16/16 | 16/16 | — | 0.000 | 0 |
| F_r2 | 128 | 180 | 16 | 16/16 | 31 | 16/16 | 16/16 | 16/16 | — | 0.000 | 0 |
| F_r2 | 128 | 270 | 16 | 16/16 | 32 | 16/16 | 16/16 | 16/16 | — | 0.000 | 0 |
| F_r2 | 512 | gesamt | 64 | 64/64 | 31 | 64/64 | 64/64 | 64/64 | — | 0.000 | 0 |
| F_r2 | 512 | 0 | 16 | 16/16 | 31 | 16/16 | 16/16 | 16/16 | — | 0.000 | 0 |
| F_r2 | 512 | 90 | 16 | 16/16 | 31.5 | 16/16 | 16/16 | 16/16 | — | 0.000 | 0 |
| F_r2 | 512 | 180 | 16 | 16/16 | 31 | 16/16 | 16/16 | 16/16 | — | 0.000 | 0 |
| F_r2 | 512 | 270 | 16 | 16/16 | 32 | 16/16 | 16/16 | 16/16 | — | 0.000 | 0 |
| F_r2 | 4096 | gesamt | 128 | 128/128 | 31 | 128/128 | 128/128 | 128/128 | — | 0.000 | 0 |
| F_r2 | 4096 | 0 | 32 | 32/32 | 31 | 32/32 | 32/32 | 32/32 | — | 0.000 | 0 |
| F_r2 | 4096 | 90 | 32 | 32/32 | 31.5 | 32/32 | 32/32 | 32/32 | — | 0.000 | 0 |
| F_r2 | 4096 | 180 | 32 | 32/32 | 32 | 32/32 | 32/32 | 32/32 | — | 0.000 | 0 |
| F_r2 | 4096 | 270 | 32 | 32/32 | 32 | 32/32 | 32/32 | 32/32 | — | 0.000 | 0 |

Nur die durch φ vorgegebene Pose zählt als Erfolg. Die zusätzlich gespeicherten Fehler zu allen vier Zielmasken dienen ausschließlich zur Diagnose von Poseverwechslungen. Fehlformen werden nicht durch nachträgliches Drehen oder Verschieben als korrekt gewertet. Jeder Schritt und jede erste Abweichung, spätere Wiederherstellung, minimale Soft-IoU und Endexaktheit sind pro Start archiviert.

Der 128-Test verwendet 64 neue Starts, 16 je φ. Die Fortsetzung bis 512 setzt mindestens 32 dieser Starts voraus, die bis 48 korrekt formten und seitdem bis 128 exakt blieben. Der unabhängige 4096-Test verwendet 128 neue Starts, 32 je φ, und setzt zuvor mindestens 48/64 durchgehend exakte Starts bis 512 voraus. Entscheidungen und ausgelassene Stufen stehen in `testing_decisions.json`.

F_r2 erreichte am Ende einen Soft-IoU von 0.999260. Die mittlere minimale Soft-IoU ab t=48 betrug 0.998869.

## Gemeinsame Winkel- und 16D-Dynamik

| Lauf | Fenster | Exakte Beispiele im ganzen Fenster | Region | θ-RMS/Schritt | Netto-Rotoren | Aufgelöste θ-Periode | Nachbar-R | h-RMS | h-Schritt-RMS | h-Gradient | h-Zell-PR | Logit-SD |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F_r1 | 256…512 | 0/4 | Figur | 0.05246 | 52.5% | 78.42 | 0.5501 | 0.4244 | 0.03241 | 1.327 | 1.215 | 1.7 |
| F_r1 | 256…512 | 0/4 | Rand | 0.06233 | 14.7% | 36.57 | 0.5381 | 0.1166 | 0.01621 | 2.232 | 1.476 | 0.2781 |
| F_r1 | 256…512 | 0/4 | Umgebung | 0.1832 | 99.8% | 34.13 | 0.9239 | 0.06432 | 0.01289 | 0.1701 | 1.526 | 0.1767 |
| F_r1 | 256…512 | 0/4 | Fern | 0.1858 | 100.0% | 34.13 | 1 | 5.379e-05 | 2.521e-05 | 0.000143 | 1.545 | 0.0001781 |
| F_r2 | 256…512 | 4/4 | Figur | 0.002648 | 0.0% | 73.14 | 0.9849 | 0.004583 | 0.0003841 | 0.7946 | 1.091 | 0.01894 |
| F_r2 | 256…512 | 4/4 | Rand | 0.0008859 | 0.0% | 85.33 | 0.7991 | 0.01629 | 0.002159 | 2.576 | 1.106 | 0.02357 |
| F_r2 | 256…512 | 4/4 | Umgebung | 0.188 | 100.0% | 32 | 0.8699 | 0.01476 | 0.002386 | 0.1422 | 1.929 | 0.02595 |
| F_r2 | 256…512 | 4/4 | Fern | 0.1929 | 100.0% | 32 | 1 | 6.632e-08 | 2.153e-08 | 4.822e-07 | — | 1.734e-07 |
| F_r2 | 1024…4096 | 4/4 | Figur | 0.002164 | 5.0% | 819.2 | 0.9647 | 0.0088 | 0.0003998 | 0.8152 | 1.035 | 0.03646 |
| F_r2 | 1024…4096 | 4/4 | Rand | 0.0009015 | 0.0% | 78.77 | 0.794 | 0.0384 | 0.002238 | 2.578 | 1.092 | 0.04909 |
| F_r2 | 1024…4096 | 4/4 | Umgebung | 0.188 | 100.0% | 32.51 | 0.7985 | 0.01488 | 0.002402 | 0.1436 | 2.002 | 0.02612 |
| F_r2 | 1024…4096 | 4/4 | Fern | 0.1929 | 100.0% | 32.51 | 1 | 6.457e-08 | 2.045e-08 | 4.865e-07 | — | 1.363e-07 |

Im reifen F_r2 rotiert ein Anteil von 5.0% der F-Zellen netto, während der direkte Rand keinen vollständigen Netto-Umlauf zeigt. Die θ-RMS beträgt auf der Figur 0.002164 und am Rand 0.0009015 rad/Schritt. Der ferne Hintergrund rotiert mit signierter Geschwindigkeit -0.1929 rad/Schritt und einer aufgelösten sin(θ)-Peakperiode von etwa 32.51 Schritten.

Die h-RMS liegt gleichzeitig bei 0.0088 auf der Figur und 0.0384 am Rand, fern bei 6.457e-08. Die sichtbare Form bleibt trotz dieser unterschiedlichen Zustandsbewegungen exakt. Die gemeinsame Anfangspolarität muss sich dafür nicht als überall gleiches Winkelbild bis zum Ende erhalten.


Jede Dynamikserie verwendet vier neue Beispielorganismen, einen pro φ. Für die räumliche Auswertung wird der Seed zum Ursprung verschoben, die vorgegebene Vierteldrehung rückgängig gemacht und φ von θ abgezogen. Diese Kanonisierung verändert ausschließlich die Darstellung und Statistik. Die Testgenauigkeit wurde zuvor an den tatsächlich vorgegebenen absoluten Zielen gemessen. Zeitlich veränderliche Winkel im Inneren der Figur werden frei von der unveränderten Modellregel erzeugt.

Die vier Beispielorganismen erlauben kompakte Beschreibungen, keine präzise Schätzung aller möglichen dynamischen Zustände. Figuren mit Fehlern werden im Tabellenkopf durch ihre Exaktheitszahl gekennzeichnet. Ihre Dynamik beschreibt die entstandenen Fehlformen. Gespeichert sind alle 16 h-Komponenten ausgewählter Zellen, lokale PCA, h-Gradienten und Sättigung, ausgewählte Spektren/Autokorrelationen, Winkelperioden, Nachbar-Phasenkohärenz und Korrelationen von h/PC1 mit cos θ, sin θ und Δθ. Korrelationen liefern keine zusätzliche Kausalaussage.

## Antworten auf die vier Leitfragen

1. Die einzelne Samenzelle liefert im untersuchten Setup einen ausreichenden Ortsmarker für die frühe Bildung. Die unabhängigen Teststarts haben zufällige Seedpositionen und das Modell erhält keine Koordinaten.
2. Die anfängliche gemeinsame Polarität legt die Zielorientierung in den Tests zuverlässig fest. Die vier Richtungen werden separat geprüft und die Erfolgsmessung verwendet ausschließlich die vorgeschriebene Pose.
3. Mindestens eines der neu trainierten Modelle erhielt diese Position und Orientierung bis t=4096 exakt, obwohl seine Winkel dynamisch veränderlich blieben.
4. Die konkreten räumlichen Winkel- und h-Aktivitäten stehen pro unabhängigem Modell und Region in der obigen Tabelle und in `dynamik.tsv`. Die Bilder und Beispielkurven zeigen die gemeinsamen Zustandsverläufe.

## Grenzen und mögliche separate Fortsetzung

Es wurden maximal zwei unabhängige Netze mit jeweils 4000 Updates trainiert. Die Erfolgsquoten über viele Anfangszustände eines Netzes sind keine belastbaren Erfolgsraten des Trainingsprozesses. Der Versuch prüft perfekte gemeinsame Anfangspolarität in vier Vierteldrehungen. Er beantwortet noch nicht, wie das System auf verrauschte Polarität, schwache lokale Ordnung oder weitere Glyphen reagiert.

Der erste Lauf verliert nach früher korrekter Bildung ein Pixel. Ein gesonderter Folgeversuch könnte auf neu erzeugten, nach φ korrekt beschrifteten Seedrollouts zusätzlich t=64, 96 und 128 beaufsichtigen und die Auswahl auf einem eigenen längeren Validierungsfenster treffen. Dazu wären getrennte Kontrollläufe mit gleichem Zusatzbudget nötig. Diese Nachtrainingsphase wurde hier nicht ausgeführt.

J, eine Winkelstrafe, Polarisationsrauschen, zusätzliche Winkelkopplung und innere Zielwinkelmuster wurden in diesem Basisversuch ausgelassen.
