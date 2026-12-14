# Task20: zwei Neutrainingsläufe mit statischer Winkelunordnung

**Beobachteter Vorteil gegenüber Task18 bei10° ohne Rückgang der0°-/5°-Gesamtquoten bis256:** R1 und R2 erfüllen diese Bedingung auf dem neuen gepaarten Testset.

Beide Modelle wurden mit vollständig neuen Gewichten und eigenem frischem Adam trainiert. Die Task18-Gewichte wurden ausschließlich für den späteren Vergleich geladen. Architektur und Zustandsdefinitionen blieben unverändert; von Beginn an volles128er-BPTT und dieselbe feste0°/5°/10°-Mischung. Die beiden Replikate werden getrennt berichtet.

## Einmaliger neuer gepaarter Vergleich

Je Modell undσ64 neue Starts,16 jeφ. Dieselben h-Felder, Seedpositionen,φ und Standardnormalfelder für Task18,R1,R2 und alleσ. Beide neuen Checkpoints wurden vor dem Test fixiert. Die historischen Task18-Werte64/60/16/4 bei0°/5°/10°/15° sind nur Kontext und werden nicht mit diesem neuen Test verglichen. Maßgeblich sind die folgenden gleichzeitig erhobenen Task18-Zahlen.

| Modell | σ (SD) | Formation≤48 /64 | Durchgehend128 /64 | Durchgehend256 /64 | Bedingt256 unter früh Gebildeten |
|---|---|---|---|---|---|
| Task18 | 0° | 64 | 64 | 64 | 64/64 |
| Task18 | 5° | 62 | 58 | 56 | 56/62 |
| Task18 | 10° | 30 | 23 | 18 | 18/30 |
| Task18 | 15° | 7 | 2 | 2 | 2/7 |
| R1 | 0° | 64 | 64 | 64 | 64/64 |
| R1 | 5° | 64 | 64 | 64 | 64/64 |
| R1 | 10° | 64 | 61 | 59 | 59/64 |
| R1 | 15° | 56 | 39 | 37 | 37/56 |
| R2 | 0° | 64 | 64 | 64 | 64/64 |
| R2 | 5° | 64 | 64 | 58 | 58/64 |
| R2 | 10° | 63 | 63 | 45 | 45/63 |
| R2 | 15° | 48 | 48 | 32 | 32/48 |

Erfolg verlangt erstmalige Exaktheit spätestens48 und danach in jedem Schritt null Fehlerpixel bis zum Horizont. Ein später wiederhergestelltes F zählt nicht als durchgehend. Primäre Quoten immer über alle64 Starts; bedingte Erhaltung nennt ausdrücklich die frühe Formationszahl. Die128er-Messung ist ein Präfix derselben256er-Trajektorie.15° ist außerhalb der Trainingsmischung.

| Lauf vs Task18 | σ | bis t | Beide erhalten | Nur Task18 | Nur neu | Keines | Netto |
|---|---|---|---|---|---|---|---|
| R1 | 0 | 128 | 64 | 0 | 0 | 0 | 0 |
| R1 | 0 | 256 | 64 | 0 | 0 | 0 | 0 |
| R1 | 5 | 128 | 58 | 0 | 6 | 0 | 6 |
| R1 | 5 | 256 | 56 | 0 | 8 | 0 | 8 |
| R1 | 10 | 128 | 22 | 1 | 39 | 2 | 38 |
| R1 | 10 | 256 | 17 | 1 | 42 | 4 | 41 |
| R1 | 15 | 128 | 2 | 0 | 37 | 25 | 37 |
| R1 | 15 | 256 | 2 | 0 | 35 | 27 | 35 |
| R2 | 0 | 128 | 64 | 0 | 0 | 0 | 0 |
| R2 | 0 | 256 | 64 | 0 | 0 | 0 | 0 |
| R2 | 5 | 128 | 58 | 0 | 6 | 0 | 6 |
| R2 | 5 | 256 | 51 | 5 | 7 | 1 | 2 |
| R2 | 10 | 128 | 23 | 0 | 40 | 1 | 40 |
| R2 | 10 | 256 | 15 | 3 | 30 | 16 | 27 |
| R2 | 15 | 128 | 2 | 0 | 46 | 16 | 46 |
| R2 | 15 | 256 | 1 | 1 | 31 | 31 | 30 |

### Zeitliche Extrapolation

| Modell | σ | Bis128 erhalten | Davon nach128 verloren | Bis256 erhalten |
|---|---|---|---|---|
| Task18 | 0 | 64 | 0 | 64 |
| Task18 | 5 | 58 | 2 | 56 |
| Task18 | 10 | 23 | 5 | 18 |
| Task18 | 15 | 2 | 0 | 2 |
| R1 | 0 | 64 | 0 | 64 |
| R1 | 5 | 64 | 0 | 64 |
| R1 | 10 | 61 | 2 | 59 |
| R1 | 15 | 39 | 2 | 37 |
| R2 | 0 | 64 | 0 | 64 |
| R2 | 5 | 64 | 6 | 58 |
| R2 | 10 | 63 | 18 | 45 |
| R2 | 15 | 48 | 16 | 32 |

`late_losses.tsv` listet die51 Starts mit erstem Verlust nach128 trotz zuvor durchgehender früher Form. Der unbeaufsichtigte Zeitraum endet bei256; darüber hinaus wurde nichts getestet. Hohe Endexaktheit oder Soft-IoU sind kein Ersatz für diese strenge Erhaltung.

Der Unterschied der neuen Lösungen wird im Zeitverlauf deutlich: R2 erreicht bei10° bis128 zunächst63/64 und übertrifft damit R1 mit61/64. Bis256 kehrt sich die Reihenfolge um: R1 hält59/64, R2 nur45/64. R1 verliert zwei, R2 achtzehn zuvor erhaltene10°-Starts. R2 verliert außerdem sechs5°-Formen erst nach128, während R1 dort64/64 hält. R2 ist damit trotz deutlicher Verbesserung gegenüber Task18 zeitlich begrenzt robust und darf nicht als vollständig stabile Lösung bezeichnet werden.

## Echte Initialisierungen, Ressourcen-Gates und Auswahl

| Lauf | Gewichtsseed | Initiale numerische Gewichts-SHA256 | Reguläre Updates | Gewählt bei | Zieltauglich in Validierung |
|---|---|---|---|---|---|
| R1 | 205700 | 05046c1c7f9e97fa1b514e0f3ff39fc78c608e0c50f0ab9f135cc0c75cdfe42f | 4000 | 2500 | ja |
| R2 | 206700 | 35586833237b5e58fe42557ef92fe71761edf271bdea49c9f602283e0fef4785 | 4000 | 3000 | ja |

Die jeweiligen vollständigen Initialgewichte liegen in `runs/R1/init.pt` und `runs/R2/init.pt`. Sie sind verschieden, stimmen mit dem originalen Konstruktor unter ihren Seeds überein und enthalten keine alten h- oder Readoutgewichte. Auch die neuen h-Matrizen unterscheiden sich von Task18. Der Audit/Dry-Run verwendet eine verworfene Kopie derselben R1-Initialisierung, keinen dritten unabhängigen Seed. Graph-Warmup/Capture setzt eigene Gewichte und Adam-Schritt/Momente auf0 zurück.

| Lauf | Ressourcen-Gate erfüllt bei Updates≤2000 | Fortsetzung auf4000 |
|---|---|---|
| R1 | 500, 1000, 1500, 2000 | ja |
| R2 | 500, 1000, 1500, 2000 | ja |

Das Gate prüft beim selben Checkpoint frühe0°-Formation≥8/32 UND5°≥1/32. Es ist ausschließlich ein Ressourcen-Gate und kein wissenschaftlicher Robustheitserfolg. Die Fortsetzung verwendet jeweils die echten2000er-Endgewichte, Adam-Momente und sämtliche RNG-Zustände, auch wenn ein früherer Checkpoint besser war. Wiederherstellung wurde bitgenau geprüft. Keine Rückkehr auf retrospektive Bestgewichte für das Training.

Zieltauglichkeit verlangt32/32 durchgehende0°-Erhaltung bis128 auf der festen Validierung. Darunter:10°-Erhaltung,5°-Erhaltung,10°-Frühbildung,5°-Frühbildung, früherer Update, R1 vor R2. Falls kein zieltauglicher Punkt vorliegt:0°-Erhaltung,0°-Bildung,10°-/5°-Erhaltung und frühere Updates, ausdrücklich als Fallback. Keine nachträgliche Aufweichung.

| Lauf | Update | Mean Loss letzte500 | 0° Bildung / erhalten | 5° Bildung / erhalten | 10° Bildung / erhalten | Zieltauglich |
|---|---|---|---|---|---|---|
| R1 | 0 | — | 0 / 0 | 0 / 0 | 0 / 0 | nein |
| R1 | 500 | 0.0848107 | 32 / 32 | 32 / 29 | 28 / 21 | ja |
| R1 | 1000 | 0.00175381 | 32 / 32 | 32 / 32 | 32 / 31 | ja |
| R1 | 1500 | 0.00171015 | 32 / 32 | 32 / 31 | 32 / 31 | ja |
| R1 | 2000 | 0.000809593 | 27 / 22 | 26 / 19 | 19 / 13 | nein |
| R1 | 2500 | 0.000984406 | 32 / 32 | 32 / 32 | 32 / 32 | ja |
| R1 | 3000 | 0.000232724 | 32 / 32 | 32 / 32 | 32 / 32 | ja |
| R1 | 3500 | 0.0020102 | 32 / 32 | 32 / 32 | 32 / 32 | ja |
| R1 | 4000 | 0.000223495 | 32 / 32 | 32 / 32 | 32 / 32 | ja |
| R2 | 0 | — | 0 / 0 | 0 / 0 | 0 / 0 | nein |
| R2 | 500 | 0.078086 | 32 / 32 | 32 / 32 | 30 / 30 | ja |
| R2 | 1000 | 0.00277665 | 32 / 32 | 32 / 32 | 31 / 29 | ja |
| R2 | 1500 | 0.00170195 | 32 / 26 | 32 / 25 | 31 / 23 | nein |
| R2 | 2000 | 0.00133741 | 32 / 32 | 32 / 30 | 30 / 25 | ja |
| R2 | 2500 | 0.00278729 | 32 / 32 | 32 / 32 | 31 / 31 | ja |
| R2 | 3000 | 0.0001912 | 32 / 32 | 32 / 32 | 32 / 32 | ja |
| R2 | 3500 | 0.00217759 | 32 / 32 | 32 / 32 | 32 / 32 | ja |
| R2 | 4000 | 0.000394753 | 32 / 32 | 32 / 32 | 32 / 32 | ja |

Die vor dem Test bevorzugte Lösung lautetR1; beide eigenen Bestcheckpoints wurden trotzdem vollständig getestet. Diese Präferenz wurde nicht anhand der Testzahlen verändert. Die Validierung besteht für beide Replikate aus **denselben32 Starts jeσ**, acht jeφ. Sie wird nicht zu128 unabhängigen Validierungsstarts zusammengezählt.

## Endqualität, Ausfälle und vier Posen

| Modell | σ | t | Endexakt /64 | Fehlpixel Mittel / Max | Soft-IoU Mittel | Ausfälle nach erster Bildung | Erholt |
|---|---|---|---|---|---|---|---|
| Task18 | 0 | 128 | 64 | 0 / 0 | 0.999287 | 0 | 0 |
| Task18 | 0 | 256 | 64 | 0 / 0 | 0.999272 | 0 | 0 |
| Task18 | 5 | 128 | 60 | 0.125 / 5 | 0.993475 | 4 | 3 |
| Task18 | 5 | 256 | 59 | 0.21875 / 10 | 0.989524 | 6 | 4 |
| Task18 | 10 | 128 | 24 | 1.6406 / 7 | 0.924350 | 10 | 2 |
| Task18 | 10 | 256 | 21 | 1.8281 / 10 | 0.916455 | 15 | 5 |
| Task18 | 15 | 128 | 2 | 5.1719 / 19 | 0.785319 | 6 | 0 |
| Task18 | 15 | 256 | 3 | 6.0625 / 23 | 0.749194 | 6 | 1 |
| R1 | 0 | 128 | 64 | 0 / 0 | 0.997577 | 0 | 0 |
| R1 | 0 | 256 | 64 | 0 / 0 | 0.997334 | 0 | 0 |
| R1 | 5 | 128 | 64 | 0 / 0 | 0.997622 | 0 | 0 |
| R1 | 5 | 256 | 64 | 0 / 0 | 0.997339 | 0 | 0 |
| R1 | 10 | 128 | 62 | 0.046875 / 2 | 0.995444 | 3 | 1 |
| R1 | 10 | 256 | 60 | 0.078125 / 2 | 0.993402 | 5 | 1 |
| R1 | 15 | 128 | 46 | 0.40625 / 5 | 0.974913 | 19 | 7 |
| R1 | 15 | 256 | 42 | 0.65625 / 11 | 0.965051 | 21 | 8 |
| R2 | 0 | 128 | 64 | 0 / 0 | 0.999375 | 0 | 0 |
| R2 | 0 | 256 | 64 | 0 / 0 | 0.999358 | 0 | 0 |
| R2 | 5 | 128 | 64 | 0 / 0 | 0.999321 | 0 | 0 |
| R2 | 5 | 256 | 58 | 0.1875 / 3 | 0.990866 | 6 | 0 |
| R2 | 10 | 128 | 63 | 0.015625 / 1 | 0.998466 | 0 | 0 |
| R2 | 10 | 256 | 45 | 0.96875 / 6 | 0.957781 | 18 | 0 |
| R2 | 15 | 128 | 50 | 0.67188 / 7 | 0.970351 | 1 | 0 |
| R2 | 15 | 256 | 33 | 1.9375 / 10 | 0.918804 | 18 | 0 |

Ausfälle/Erholung berücksichtigen auch erst nach48 gebildete Formen; diese sind keine frühen Erhaltungserfolge. Erste Bildung, erste Abweichung und erste Erholung je Start stehen in `test_organisms.tsv`, Mediane sowie vollständigeσ-/φ-Kennzahlen in `final_summary.tsv`. Nicht beobachtete Einzelereignisse sind−1.

| Modell | σ | φ0°:128→256 | φ90°:128→256 | φ180°:128→256 | φ270°:128→256 |
|---|---|---|---|---|---|
| Task18 | 0 | 16→16 | 16→16 | 16→16 | 16→16 |
| Task18 | 5 | 15→15 | 13→11 | 14→14 | 16→16 |
| Task18 | 10 | 7→6 | 5→3 | 4→3 | 7→6 |
| Task18 | 15 | 2→2 | 0→0 | 0→0 | 0→0 |
| R1 | 0 | 16→16 | 16→16 | 16→16 | 16→16 |
| R1 | 5 | 16→16 | 16→16 | 16→16 | 16→16 |
| R1 | 10 | 16→16 | 16→15 | 15→15 | 14→13 |
| R1 | 15 | 12→12 | 10→8 | 8→8 | 9→9 |
| R2 | 0 | 16→16 | 16→16 | 16→16 | 16→16 |
| R2 | 5 | 16→16 | 16→13 | 16→15 | 16→14 |
| R2 | 10 | 16→11 | 16→12 | 15→9 | 16→13 |
| R2 | 15 | 15→8 | 12→9 | 10→7 | 11→8 |

Jede Zahl in den Posezellen hat Nenner16. Die Pfeile vergleichen die beiden Zeithorizonte, nicht unterschiedliche Startgruppen. Es zählt stets die vorgegebene seed-relative Pose; eine andere gedrehte Form ist ein Fehler. Alle weiteren Bildungs-/End-/Ereignismaße je Pose stehen im vollständigen TSV.

## Audit und tatsächliche Kosten

Full-BPTT und Frozen-Winkel bestanden. Der Loss bei128 hat einen zusammenhängenden Pfad bis zum initialen h (Gradientennorm0.01149); h-Ausgangszeilen-Gradient1.36742; Winkelausgangszeile exakt null. C4-/Torusgeometrie und bitgleicher Regelabgleich mit derselben frisch initialisierten Archivimplementierung bestanden. Alle576 Winkel wurden im finalen Test bei jedem Schritt bis256 bitgenau geprüft.

Audit einschließlich Setup und drei verworfenen Dry-Updates:2.462s; Dry-Updates:0.233s, 0.07759s/Update, Peak397.5MiB. Grenzen0,25s/Update und2048MiB eingehalten. Reguläre Updates insgesamt8000; Update-Walltime639.225s, gesamte Trainingsprozesszeit einschließlich Setup/Validierung/Ausgabe652.157s. Finaler Vergleich4.987s für768 kurze Trajektorien. Der Testtimer schließt die einmalige Erzeugung der gemeinsamen Kohorte nicht ein. Alles seriell auf physischer GPU1; keine reinen Kernelzeiten behauptet.

| Lauf | Updates | Update-Walltime s | σ0°/5°/10° tatsächlich | Poseanzahlen |
|---|---|---|---|---|
| R1 | 4000 | 317.311 | [8007, 15964, 8029] | [8000, 8000, 8000, 8000] |
| R2 | 4000 | 321.914 | [7934, 16068, 7998] | [8000, 8000, 8000, 8000] |

LR0,001, Batch8 und Clip1 bleiben fest. Kein Warmstart aus Task18, kein Zeitsupervisions-Curriculum oder zusätzlicher Loss. R1:Gewichte205700, Trainingsdaten205720; R2:206700/206720. Pose jeweils+2000000,z+2,Mischung+3. Gemeinsame Validierung205730, einmaliger Test205740, getrennt von allen Trainingsstreams und Task18/19-Kohorten. Alle verwendeten Generatorzustände und globalen CPU-/CUDA-/Python-/portablen NumPy-Zustände sind gespeichert.

Checkpoint-/Initialisierungs-/Inputhashes, Adam-Schritte0…Ende, LR, Nullmomente zu Beginn, unveränderte eigene Winkelausgangszeile, gemeinsame Validierungsdaten, finale Paarung und Einzelzählungen wurden CPU-seitig kontrolliert. `verification.json` und `manifest.sha256` dokumentieren die Prüfung; keine weiteren Simulationen dafür.

## Antworten und Grenzen

- **R1:** gewählter Update2500, Validierungs-Zieltauglichkeit=ja. Bis256 bei0°/5°/10°/15°:64/64, 64/64, 59/64, 37/64.10°-Nettoänderung gegenüber derselben Task18-Testkohorte:+41 Starts.
- **R2:** gewählter Update3000, Validierungs-Zieltauglichkeit=ja. Bis256 bei0°/5°/10°/15°:64/64, 58/64, 45/64, 32/64.10°-Nettoänderung gegenüber derselben Task18-Testkohorte:+27 Starts.

**Neutraining findet eine nutzbare Lösung?** Mindestens ein Lauf erfüllt die formale0°-Validierungs-Zieltauglichkeit. Die eigentliche Robustheit bei5°/10° ist anhand der unabhängigen Quoten oben zu beurteilen; eine reine Frühbildung oder hohe Soft-IoU genügt nicht.

**Besser als Task18 ohne0°-/5°-Rückgang bis256?** R1, R2 zeigt dies beobachtet auf den gepaarten Starts. Das sind Vergleichszahlen für ein festes Testset, keine allgemeine Erfolgswahrscheinlichkeit.

**Verluste nach128?** Die separate Tabelle und `late_losses.tsv` weisen jeden solchen Verlust aus. Gute128er-Werte werden nicht als256er-Erfolg ausgegeben.

**Unterschied zwischen den Initialisierungen?** Konvergenzverläufe, gewählte Updates und alle Erhaltungsquoten werden separat ausgewiesen. Unterschiede zeigen empirische Abhängigkeit von Initialisierung und Datenstrom; ein grundsätzlicher mechanistischer Unterschied der Lösungen ist ohne weitere Analyse nicht belegt. Insbesondere ist die Güte eines gespeicherten Bestcheckpoints nicht identisch mit der Güte aller späteren Endzustände.

Es sind genau zwei unabhängige Trainingsinitialisierungen, aber dieselben gepaarten Teststarts. Die Replikate und Rauschstufen werden nicht zu einer großen unabhängigen Stichprobe zusammengelegt. Der Vergleich zu Task18 umfasst auch unterschiedliche Trainingsgeschichte und das lange Fenster von Anfang an; er isoliert nicht separat jeden kausalen Faktor. Keine Aussage über Regeneration, dynamische Winkel oder Stabilität über256 hinaus.

**Nach beiden vorgeschriebenen Läufen und genau einem unabhängigen Vergleich wurde vollständig gestoppt.** Keine dritte Initialisierung, Wiederholung, LR-/Architektursuche oder Fortsetzung über4000, keine512er-/4096er-Tests und keine automatische Anschlussaufgabe.

![Validierung und gepaarter Vergleich](from_scratch_comparison.png)
