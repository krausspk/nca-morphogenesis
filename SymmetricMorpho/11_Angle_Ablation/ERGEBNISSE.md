# Task 11 · A/B/C-Ablation der Winkelvariablen

Der F-Vergleich ist abgeschlossen.

**Dynamische Winkel sind für die hier getestete F-Morphogenese keine notwendige Bedingung.** B mit Trainingsseed 115720 lernte mit θ=0 während des gesamten Trainings und Tests ein exaktes F. Im getrennten Langzeittest bildeten 128/128 neue Starts die Form bis t=48 und erhielten sie ohne ein einziges Fehlerpixel bis t=4096. Die mediane erste exakte Formation lag bei t=28. Der dafür ausgewählte Checkpoint stammt von Update 3600 eines 4000-Update-Laufs.

Der zweite B-Seed formte das F ebenfalls exakt, verlor es später. Die beiden frisch trainierten A-Modelle formten es im kurzen Fenster und waren im Test bis 512 instabil. C erreichte in beiden Seeds keine exakte Formation. Der Befund für B ist ein Machbarkeitsnachweis innerhalb dieses Budgets. B besitzt eine feste globale Orientierung und damit eine andere C4-Eigenschaft als das gemeinsame Gitter/Winkel-System A.

## Rechenaufwand und Korrektheit

Der 50-Update-Smoke-Test benötigte 1.667 Sekunden (0.03334 s/Update), mit 316.8 MiB belegtem und 832.0 MiB reserviertem GPU-Peak. Die regulären Trainings umfassen 24000 Adam-Updates und 750.3 Sekunden gemessene Updatezeit, zuzüglich Validierung, Diagnostik und Graph-Setup.

A reproduzierte die h-, θ- und Logit-Trajektorien und den Morphologie-Loss der Referenz bitgenau. B blieb in jedem geprüften Schritt exakt bei θ=0. C behielt sein ursprüngliches Feld exakt. Die C-Uniformitätsprobe mit 73.728 Werten hatte einen KS-Abstand 0.00342 und eine zirkuläre Resultante 0.00302. Eager-/Graph-Training und Wiederaufnahme waren für jede Variante im Implementierungstest bitgleich.

Alle Varianten haben 5282 nominelle Parameter. Bei B/C sind 65 Parameter der letzten Ausgangszeile wirkungslos und haben exakt null Gradienten. Damit haben A 5282 und B/C 5217 funktionell trainierbare Parameter. Die sonstigen Layer, h-Gleichungen und Readouts sind gleich. Im ersten Audit unterschieden sich Eager- und Graph-Adam um bis zu 2,98×10⁻⁸, weil der Eager-Optimierer eine andere capturable-Einstellung hatte. Nach identischer Einstellung waren die Prüfungen bitgleich. Das betraf den Audit vor Beginn der regulären Trainings.

## Trainingsreplikate

| Lauf | Trainingsseed | Updates | Bester Update | Exakt t=32…48 | Soft-IoU | Bildung bis 48 | Trainingszeit s |
|---|---:|---:|---:|---:|---:|---:|---:|
| F_A_r1 | 115720 | 4000 | 3600 | 64/64 | 0.998721 | 64/64 | 135.65 |
| F_A_r2 | 115721 | 4000 | 4000 | 64/64 | 0.999928 | 64/64 | 137.73 |
| F_B_r1 | 115720 | 4000 | 3600 | 64/64 | 0.999824 | 64/64 | 119.28 |
| F_B_r2 | 115721 | 4000 | 4000 | 64/64 | 0.999869 | 64/64 | 119.18 |
| F_C_r1 | 115720 | 4000 | 3600 | 0/64 | 0.380002 | 0/64 | 119.10 |
| F_C_r2 | 115721 | 4000 | 4000 | 0/64 | 0.380650 | 0/64 | 119.32 |

Die Piloten mit Seed 115720 wurden mit ihren Gewichten, Adam-Momenten und RNG-Zuständen fortgesetzt. Der zweite Trainingsseed ist 115721. Die Auswahl erfolgt ausschließlich anhand der festen frühen Validierung. Die 32-Start-Pilotvalidierung und die 64-Start-Vergleichsvalidierung haben getrennte Seeds. Beide 64-Start-Phasen einer eventuellen Fortsetzung verwenden dieselbe Checkpoint-Rangfolge.

Die Entscheidung aus `phase1_decision.json` lautet: Normal GPU performance, exact early F formation for A and B, and visible improvement for C justify the specified comparison to 4000 updates. Resume the existing pilot states and add one independent paired seed. C remains included despite the more difficult learning task. Stop after 4000 and inspect all six validation histories before deciding on 6000.

Die Entscheidung aus `phase2_decision.json` lautet: B mit Seed 1 bildet bei festen Nullwinkeln ein exaktes F und erhält es in 64/64 Starts bis 512 sowie in 128/128 neuen Starts bis 4096. Damit ist die zentrale Machbarkeitsfrage innerhalb des fairen 4000-Update-Vergleichs beantwortet. Weitere 2000 Updates für alle sechs Läufe würden 12000 zusätzliche Trainingsupdates erfordern. Sie werden im rechensparsamen Protokoll ausgelassen. A/B bilden früh, C bleibt bei einem Soft-IoU von etwa 0,38 ohne vollständige Form. Beide Seeds aller Varianten behalten dasselbe 4000-Update-Budget.

## Bildung und Erhaltung

| Lauf | Horizont | Teststarts | Exakt gebildet bis 48 | Durchgehend exakt seit erster Formation | Durchgehend exakt unter den bis 48 gebildeten | Ende exakt | Mittlere Endfehler | End-Soft-IoU | Ausfallmedian t | Erholung |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F_A_r1 | 128 | 64 | 64/64 | 0/64 | 0/64 | 0/64 | 4.891 | 0.755165 | 68 | 0 |
| F_A_r1 | 512 | 64 | 64/64 | 0/64 | 0/64 | 0/64 | 4.891 | 0.755083 | 68 | 0 |
| F_A_r1 | 4096 | übersprungen gemäß Testkriterium | — | — | — | — | — | — | — | — |
| F_A_r2 | 128 | 64 | 63/64 | 0/64 | 0/63 | 0/64 | 4.125 | 0.793226 | 74 | 0 |
| F_A_r2 | 512 | 64 | 63/64 | 0/64 | 0/63 | 0/64 | 12.234 | 0.388266 | 74 | 0 |
| F_A_r2 | 4096 | übersprungen gemäß Testkriterium | — | — | — | — | — | — | — | — |
| F_B_r1 | 128 | 64 | 64/64 | 64/64 | 64/64 | 64/64 | 0.000 | 0.999843 | — | 0 |
| F_B_r1 | 512 | 64 | 64/64 | 64/64 | 64/64 | 64/64 | 0.000 | 0.999828 | — | 0 |
| F_B_r1 | 4096 | 128 | 128/128 | 128/128 | 128/128 | 128/128 | 0.000 | 0.999826 | — | 0 |
| F_B_r2 | 128 | 64 | 64/64 | 0/64 | 0/64 | 0/64 | 10.047 | 0.631404 | 60 | 0 |
| F_B_r2 | 512 | 64 | 64/64 | 0/64 | 0/64 | 0/64 | 57.656 | 0.206971 | 60 | 0 |
| F_B_r2 | 4096 | übersprungen gemäß Testkriterium | — | — | — | — | — | — | — | — |
| F_C_r1 | 128 | 64 | 0/64 | 0/64 | 0/0 | 0/64 | 45.906 | 0.274396 | — | 0 |
| F_C_r1 | 512 | übersprungen gemäß Testkriterium | — | — | — | — | — | — | — | — |
| F_C_r1 | 4096 | übersprungen gemäß Testkriterium | — | — | — | — | — | — | — | — |
| F_C_r2 | 128 | 64 | 0/64 | 0/64 | 0/0 | 0/64 | 27.797 | 0.380154 | — | 0 |
| F_C_r2 | 512 | übersprungen gemäß Testkriterium | — | — | — | — | — | — | — | — |
| F_C_r2 | 4096 | übersprungen gemäß Testkriterium | — | — | — | — | — | — | — | — |

t=128 und t=512 verwenden dieselben 64 Starts, die ab dem gespeicherten Zustand bei 128 weiterlaufen. Für t=4096 werden 128 neue Starts mit einem neuen gemeinsamen Seed verwendet. Ein 512-Test setzt eine exakte Formation bis 128 oder eine aussichtsreiche Endform (≤3 Fehler, Soft-IoU ≥0,9) voraus. Für den 4096-Test sind mindestens 32/64 durchgehend exakte, bis t=48 gebildete Starts bei 512 erforderlich. Die Nenner der bedingten Erhaltungskurven enthalten nur die bereits bis t=48 exakt gebildeten Starts. Alle Erstformations-, Ausfall- und Erholungszeiten sowie minimale Soft-IoU stehen zusätzlich pro Start in den NPZ-Dateien und aggregiert in der TSV.

## Gemeinsame θ- und h-Dynamik

| Lauf | Fenster | Durchgehend exakte Form im Fenster | Region | RMS Δθ | Zeitliche h-RMS | RMS Δh | h-Gradient | h-Zell-PR | Logit-SD | Readout gesättigt |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| F_A_r1 | 256…512 | 0/4 | Figur | 0.1161 | 0.06462 | 0.01198 | 1.287 | 1.261 | 0.274 | 100.0% |
| F_A_r1 | 256…512 | 0/4 | Rand | 0.08602 | 0.1023 | 0.02229 | 2.156 | 1.364 | 0.3613 | 100.0% |
| F_A_r1 | 256…512 | 0/4 | Umgebung | 0.1999 | 0.08591 | 0.02178 | 0.2284 | 1.384 | 0.3383 | 100.0% |
| F_A_r1 | 256…512 | 0/4 | Fern | 0.2 | 0.0006963 | 0.0002173 | 0.001344 | 1.271 | 0.003044 | 100.0% |
| F_A_r2 | 256…512 | 0/4 | Figur | 0.1201 | 0.2953 | 0.01741 | 1.335 | 1.442 | 1.101 | 99.7% |
| F_A_r2 | 256…512 | 0/4 | Rand | 0.1477 | 0.1173 | 0.01523 | 1.128 | 1.559 | 0.4032 | 100.0% |
| F_A_r2 | 256…512 | 0/4 | Umgebung | 0.1859 | 0.01516 | 0.003001 | 0.05576 | 1.618 | 0.06722 | 100.0% |
| F_A_r2 | 256…512 | 0/4 | Fern | 0.1865 | 1.199e-06 | 4.954e-07 | 5.997e-06 | 1.698 | 5.045e-06 | 100.0% |
| F_B_r1 | 256…512 | 4/4 | Figur | 0 | 0.004248 | 0.0002254 | 1.802 | 1.107 | 0.01332 | 100.0% |
| F_B_r1 | 256…512 | 4/4 | Rand | 0 | 0.009024 | 0.0004928 | 2.664 | 1.221 | 0.01336 | 100.0% |
| F_B_r1 | 256…512 | 4/4 | Umgebung | 0 | 0.0002525 | 1.304e-05 | 0.2173 | 1.117 | 0.0005896 | 100.0% |
| F_B_r1 | 256…512 | 4/4 | Fern | 0 | 1.712e-06 | 8.399e-08 | 0.002217 | 1.009 | 3.449e-06 | 100.0% |
| F_B_r1 | 1024…4096 | 4/4 | Figur | 0 | 0.0001393 | 6.156e-06 | 1.804 | 1.074 | 0.0004297 | 100.0% |
| F_B_r1 | 1024…4096 | 4/4 | Rand | 0 | 0.0002735 | 1.303e-05 | 2.665 | 1.194 | 0.0003576 | 100.0% |
| F_B_r1 | 1024…4096 | 4/4 | Umgebung | 0 | 6.231e-06 | 3.109e-07 | 0.2174 | 1.077 | 1.556e-05 | 100.0% |
| F_B_r1 | 1024…4096 | 4/4 | Fern | 0 | 1.062e-08 | 7.383e-10 | 0.002217 | — | 3.765e-08 | 100.0% |
| F_B_r2 | 256…512 | 0/4 | Figur | 0 | 0.0787 | 0.002735 | 2.086 | 1.138 | 0.1198 | 100.0% |
| F_B_r2 | 256…512 | 0/4 | Rand | 0 | 0.2002 | 0.007914 | 2.523 | 1.137 | 0.8647 | 97.8% |
| F_B_r2 | 256…512 | 0/4 | Umgebung | 0 | 0.2836 | 0.0132 | 0.7847 | 1.236 | 1.178 | 99.4% |
| F_B_r2 | 256…512 | 0/4 | Fern | 0 | 0.4508 | 0.02138 | 0.6141 | 1.303 | 1.971 | 98.9% |
| F_C_r1 | 256…512 | 0/4 | Figur | 0 | 0.02794 | 0.0009176 | 2.068 | 1.19 | 0.0499 | 3.6% |
| F_C_r1 | 256…512 | 0/4 | Rand | 0 | 0.03822 | 0.001269 | 2.057 | 1.142 | 0.1109 | 52.9% |
| F_C_r1 | 256…512 | 0/4 | Umgebung | 0 | 0.01079 | 0.0003443 | 0.6249 | 1.098 | 0.02936 | 87.2% |
| F_C_r1 | 256…512 | 0/4 | Fern | 0 | 0.0002824 | 7.864e-06 | 0.09206 | 1.011 | 0.0003633 | 99.6% |
| F_C_r2 | 256…512 | 0/4 | Figur | 0 | 4.193e-07 | 2.775e-08 | 1.748 | 1 | 9.811e-07 | 0.0% |
| F_C_r2 | 256…512 | 0/4 | Rand | 0 | 1.481e-06 | 7.261e-08 | 1.928 | 1 | 2.926e-06 | 84.6% |
| F_C_r2 | 256…512 | 0/4 | Umgebung | 0 | 2.48e-07 | 1.385e-08 | 0.5004 | 1 | 5.326e-07 | 91.4% |
| F_C_r2 | 256…512 | 0/4 | Fern | 0 | 4.916e-10 | 1.534e-10 | 0.07339 | — | 1.854e-09 | 99.6% |

Die dynamischen Messungen verwenden vier gepaarte Beispielstarts pro Netzwerk und Fenster. Bei Fehlformen beschreiben sie den Zustand des sich falsch entwickelnden Netzes. Spektren, lineare Autokorrelationen, lokale PCA und die Zeit-PCA eines ganzen 9216D-Gitters sind in den Dynamikarchiven gespeichert. Readout-Sättigung bezeichnet p<0,01 oder p>0,99. Nahezu konstante Signale unter einer detrendeten RMS von 10⁻⁵ zählen nicht als spektral aufgelöst.

Änderung der h-RMS im gepaarten Trainingsseed gegenüber A:

- Seed 115720, B−A, Fenster 256…512: -0.06037 / -0.09331 / -0.08566 / -0.0006946 (Figur / Rand / Umgebung / fern).
- Seed 115720, C−A, Fenster 256…512: -0.03668 / -0.06411 / -0.07512 / -0.0004139 (Figur / Rand / Umgebung / fern).
- Seed 115721, B−A, Fenster 256…512: -0.2166 / 0.08294 / 0.2684 / 0.4508 (Figur / Rand / Umgebung / fern).
- Seed 115721, C−A, Fenster 256…512: -0.2953 / -0.1173 / -0.01516 / -1.199e-06 (Figur / Rand / Umgebung / fern).

## Interpretation und offene Stufen

Die von zufälligen Gewichten trainierten Modelle F_B_r1 lernten mit während des gesamten Trainings und Tests festen Winkeln ein exaktes, langfristig stabiles F. Für diese konkrete Aufgabe sind dynamische Winkel damit keine notwendige Bedingung. B benötigt auch kein zufällig vorgegebenes Orientierungsfeld.

Im reifen B-Fenster t=1024…4096 sind alle Winkelinkremente exakt null. Die interne 16D-Dynamik bleibt klein und messbar. Auf der Figur beträgt die mittlere zeitliche h-RMS 0,000139 und die Schritt-RMS 0,00000616, am Rand 0,000274 bzw. 0,0000130. Die Logit-SD liegt bei 0,000430 auf der Figur und 0,000358 am Rand. Die binäre Form bleibt dabei in allen vier Dynamikbeispielen über das Fenster exakt.

C erhielt für jeden Trainings- und Teststart ein neues, über die Trajektorie konstantes Uniformfeld. Sein schlechteres Trainingsergebnis kann eine schwierigere Lernaufgabe durch die wechselnden lokalen Koordinatenrahmen anzeigen. Es wird als Befund innerhalb des ausgeführten Budgets ausgewiesen.

A ist bei gemeinsamer Transformation von Gitter und Winkeln C4-äquivariant. B mit festem θ=0 hat diese Eigenschaft als Gesamtverfahren nicht. C kann mit seinem Orientierungsfeld transformiert werden, enthält aber ein eingefrorenes Zufallsfeld. Alle Genauigkeitswerte betreffen dieselbe vorgegebene seed-relative F-Pose.

Zwei Trainingsseeds erlauben einen ersten Machbarkeitsvergleich. Sie schätzen die Erfolgswahrscheinlichkeit des Trainingsprozesses nur sehr ungenau. Die zahlreichen Teststarts eines einzelnen Netzes ersetzen keine unabhängig trainierten Netze. Ein automatisches Langzeit-Finetuning wurde nicht angesetzt. Die optionale J-Stufe wird in `completion.json` dokumentiert.
