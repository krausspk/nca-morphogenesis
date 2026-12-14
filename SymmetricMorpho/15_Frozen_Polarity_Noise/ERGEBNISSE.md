# Task15: eingefrorene Polarität mit räumlichem Winkelrauschen

Einmaliger Inferenztest desselben erfolgreichen B-Netzes: vier fest vorgegebene Standardabweichungen,64 neue Organismen je Stufe,16 je Sollpose φ. h, Seedort, φ und das standardnormale Winkelstörfeld sind über alle vier Stufen identisch gepaart. Die gestörten Winkel bleiben in jedem Schritt bitgenau eingefroren.

| σθ (SD) | Formation ≤48 | Durchgehend bis128 | Exakt bei128 | Endfehler Mittel / Max | End-Soft-IoU |
|---|---|---|---|---|---|
| 0° | 64/64 | 64/64 | 64/64 | 0 / 0 | 0.999843 |
| 5° | 56/64 | 43/64 | 45/64 | 1.23 / 12 | 0.950180 |
| 15° | 5/64 | 0/64 | 1/64 | 10.2 / 25 | 0.623127 |
| 30° | 0/64 | 0/64 | 0/64 | 21.2 / 38 | 0.324290 |

## Ergebnisse je vorgeschriebener Orientierung

| σθ | φ | Gebildet ≤48 | Durchgehend bis128 | Exakt128 | Erste Bildung Median | Erster Fehler Median | Endfehler Mittel / Max | End-Soft-IoU | Falsche exakte Pose irgendwann |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 16/16 | 16/16 | 16/16 | 28.0 | — | 0 / 0 | 0.999843 | 0 |
| 0 | 90 | 16/16 | 16/16 | 16/16 | 28.0 | — | 0 / 0 | 0.999843 | 0 |
| 0 | 180 | 16/16 | 16/16 | 16/16 | 28.0 | — | 0 / 0 | 0.999843 | 0 |
| 0 | 270 | 16/16 | 16/16 | 16/16 | 28.0 | — | 0 / 0 | 0.999843 | 0 |
| 5 | 0 | 15/16 | 13/16 | 13/16 | 28.0 | 90.5 | 0.438 / 5 | 0.981250 | 0 |
| 5 | 90 | 15/16 | 12/16 | 12/16 | 28.0 | 42.0 | 1.81 / 12 | 0.931259 | 0 |
| 5 | 180 | 12/16 | 8/16 | 10/16 | 29.0 | 71.0 | 1.19 / 7 | 0.949914 | 0 |
| 5 | 270 | 14/16 | 10/16 | 10/16 | 29.0 | 82.5 | 1.5 / 9 | 0.938298 | 0 |
| 15 | 0 | 1/16 | 0/16 | 0/16 | 37.0 | 73.0 | 11.2 / 25 | 0.606122 | 0 |
| 15 | 90 | 1/16 | 0/16 | 0/16 | 31.0 | 36.0 | 10.7 / 23 | 0.610732 | 0 |
| 15 | 180 | 2/16 | 0/16 | 1/16 | 32.0 | 48.5 | 8.25 / 23 | 0.671859 | 0 |
| 15 | 270 | 1/16 | 0/16 | 0/16 | 30.0 | 56.0 | 10.9 / 22 | 0.603794 | 0 |
| 30 | 0 | 0/16 | 0/16 | 0/16 | — | — | 20.6 / 29 | 0.341124 | 0 |
| 30 | 90 | 0/16 | 0/16 | 0/16 | — | — | 20.5 / 32 | 0.344155 | 0 |
| 30 | 180 | 0/16 | 0/16 | 0/16 | — | — | 21.4 / 32 | 0.311176 | 0 |
| 30 | 270 | 0/16 | 0/16 | 0/16 | — | — | 22.3 / 38 | 0.300706 | 0 |

Erste Bildung bezeichnet die erste Exaktheit im gesamten beobachteten Fenster; die separate Spalte≤48 zählt nur frühe Formation. Durchgehend verlangt null Fehlerpixel in jedem Schritt seit dieser ersten Formation und eine Bildung bis48. Fehlende Ereignisse sind als—angegeben; `organisms.tsv` enthält für jeden Start die exakten Ereigniszeiten (-1: nicht beobachtet). Eine falsche Zielpose zählt nie als Erfolg.

## Baseline und Interpretation

σθ=0 ergibt hier 64/64 durchgehend korrekte Starts. Der archivierte Task14-Referenztest erreichte 64/64 bei Testseed 145740. Hier wurden neue, unabhängige Starts verwendet; der Quellcheckpoint und die B-Updatefunktion sind unverändert.

- σθ=5°: 56/64 früh gebildet, 43/64 durchgehend erhalten; 13 Starts nach erster Formation abgefallen. Mittleres anfängliches zirkuläres R=0.9962.
- σθ=15°: 5/64 früh gebildet, 0/64 durchgehend erhalten; 5 Starts nach erster Formation abgefallen. Mittleres anfängliches zirkuläres R=0.9664.
- σθ=30°: 0/64 früh gebildet, 0/64 durchgehend erhalten; 0 Starts nach erster Formation abgefallen. Mittleres anfängliches zirkuläres R=0.8721.

Schon eine Standardabweichung von5° wird nur teilweise toleriert: Die frühe Formation sinkt auf87,5%, die durchgehende Erhaltung auf67,2% aller Starts. Von den56 früh gebildeten Formen bleiben43 durchgehend erhalten (76,8%);13 verlieren nach der ersten Exaktheit mindestens ein Pixel. Das Netz ist gegenüber dieser leichten räumlichen Winkelunordnung somit deutlich empfindlich, obwohl das mittlere anfängliche zirkuläre R noch0,9962 beträgt. Bei15° gelingt keine durchgehende Erhaltung, bei30° auch keine exakte Formation. Die Zahlen quantifizieren die beobachtete Toleranz dieses einen bereits trainierten Netzes. Ein Rückgang betrifft seine Empfindlichkeit gegenüber räumlicher Polarisationsunordnung. Er beweist keine Notwendigkeit dynamischer Winkelupdates. Alle Winkeländerungen sind hier exakt0; auch die Samenzelle hat dieselbe ungekürzte Gauß-Störverteilung wie jede andere Zelle. Die angegebenen5°,15°,30° sind Standardabweichungen, keine maximalen Abweichungen.

Die gemeinsame C4-Äquivarianz betrifft eine gleichzeitige Drehung von Gitter und gestörtem Winkelfeld einschließlich Verschiebung der Sollpolarität. Die getrennten φ-Gruppen enthalten unabhängige Rauschfelder und nur16 Starts; Unterschiede ihrer Erfolgszahlen begründen keine allgemeine Orientierungsasymmetrie. Die gepaarten Daten sind keine unabhängigen Trainingsreplikate. Erhaltung jenseits128 und Regeneration wurden nicht geprüft.

## Aufwand und Abschluss

Modell-/Hash-/Maskenaudit: 0.203s. Vier serielle64er-Batches bis128: 0.903s synchronisierte Prozess-Walltime auf GPU1. PyTorch 2.5.1+cu118. Genau256 Trajektorien,0 Trainingsupdates. Start/Import, Übertragung und Bericht sind zusätzlich; keine CUDA-Graph-Erstellung. Alle576 Winkel wurden für jede Stufe nach jedem Schritt bitgenau mit dem jeweiligen gestörten Anfangsfeld verglichen.

**Der Versuch ist nach diesen vier Stufen beendet. Keine weiteren Simulationen, Nachtrainings, Checkpointsuchen, Spektren/PCA oder4096er-Tests wurden gestartet.**
