# Task17: längere Supervision verbessert die beobachtete Formerhaltung

**Der kurze Pilot erreicht einen beobachteten Robustheitsgewinn bei geringem Winkelrauschen.** Nach100 Updates mit vollständigem Gradientenpfad bis128 steigt im einmaligen unabhängigen gepaarten Test die durchgehende5°-Erhaltung von41/64 auf52/64; bei0° bleiben beide Modelle in64/64 Starts exakt.10° steigt von3/64 auf17/64. Das ist eine Verbesserung der geforderten pixelgenauen Erhaltung, nicht allein der Soft-IoU. Die verbleibenden Fehlschläge schließen eine vollständig robuste Lösung weiterhin aus.

## Festgelegter Eingriff und Auswahl

Ausgangspunkt war ausschließlich das originale Task11-B-Modell aus Task14/16. Der400er-Zustand von Task16 und dessen200er-Kandidat wurden nicht zum Training verwendet. Ein Nachtrainingsarm, frischer Adam, LR0,0001, Batch8, Clip1. Architektur, h-Anfangszustand, vorgegebene vier F-Posen und die Winkelrauschmischung25%0°/50%5°/25%10° bleiben wie in Task16. Alle576 Winkel einschließlich Seed bleiben unverändert.

Einzige Änderung des Morphologieziels:0,5×Mittel der Losses bei32,36,40,44,48 plus0,5×Mittel bei64,80,96,112,128. Jede Gruppe ist separat gemittelt. Verwendet wurden alle fünf späten Zeiten und volles BPTT über alle128 Schritte, ohne Detach, No-Grad-Zwischenstück, Snapshot-Unterauswahl oder Batchreduktion. Keine zusätzlichen Winkel-/h-Verluste.

Die Quelle beiUpdate0 ist verpflichtender Kandidat. Vorab festgelegt: Kandidaten ohne0°-Regression der durchgehenden Validierungserhaltung, dann5°-Erhaltung maximieren, dann10°-Erhaltung, dann frühe5°-/10°-Formation, dann frühere Updates. Die festen32er-Validierungskohorten sind von Training und finalem Test getrennt.

| Update | Mean Gesamt-Loss letzte50 | Früh-Loss letzter Batch | Spät-Loss letzter Batch | 0° Bildung / erhalten | 5° Bildung / erhalten | 10° Bildung / erhalten | 0°-Gate |
|---|---|---|---|---|---|---|---|
| 0 | — | — | — | 32 / 32 | 30 / 21 | 9 / 2 | zulässig |
| 50 | 0.0277435 | 0.00168205 | 0.00187991 | 32 / 32 | 29 / 25 | 13 / 3 | zulässig |
| 100 | 0.0146272 | 0.00193714 | 0.00192548 | 32 / 32 | 29 / 27 | 16 / 8 | zulässig |

Jeweils32 Starts, acht jeφ. Die Regel wählt Update100; keine0°-Regression und deutliche Verbesserung gegenüber Quelle0 bei5° und10°. Die Auswahl und der Trainingsstopp wurden vor dem unabhängigen Test in `pilot_decision.json` festgehalten. Der geplante100er-Pilot wurde nicht automatisch auf200 erweitert. Der vorab gesetzte Sicherheitsstopp bei50 (mehr als8/32 Verlust bei0°) trat nicht ein.

## Neuer gepaarter Kurztest bis128

Einmal64 neue Starts,16 jeφ, mit denselben h-Feldern, Seedorten, φ und standardnormalen Winkelstörfeldern für Original und gewählten Kandidaten sowie alleσ. Die Testdaten aus Task15/16 wurden nicht verwendet. Alle Erfolgsnenner der folgenden Tabelle sind64.

| σ (SD) | Formation ≤48: Original → neu | Durchgehend bis128: Original → neu | Exakt128: Original → neu | Endfehler Mittel: Original → neu | Endfehler Max: Original → neu | End-Soft-IoU: Original → neu |
|---|---|---|---|---|---|---|
| 0° | 64 → 64 | 64 → 64 | 64 → 64 | 0 → 0 | 0 → 0 | 0.999843 → 0.999776 |
| 5° | 58 → 56 | 41 → 52 | 41 → 53 | 1.1719 → 0.21875 | 12 → 3 | 0.951034 → 0.989561 |
| 10° | 15 → 27 | 3 → 17 | 6 → 19 | 6.1094 → 1.8125 | 23 → 7 | 0.770400 → 0.918322 |
| 15° | 5 → 5 | 0 → 2 | 1 → 4 | 8.8906 → 5.6406 | 19 → 19 | 0.668520 → 0.768274 |

Bei5° ist die frühe Formation mit56 statt58 Starts etwas schwächer. Nach erster Bildung fallen aber nur4 statt17 Starts aus. Die bedingte Erhaltung der früh gebildeten F steigt damit von41/58 auf52/56, während der primäre unbedingte Erfolg von41/64 auf52/64 steigt (+17,2Prozentpunkte). Das zeigt die wichtige Trennung zwischen bloßer Bildung und anschließender Erhaltung. Es bleiben bei5° zwölf von64 Starts ohne durchgehend korrekte frühe Form; der Fehler wurde somit nicht vollständig behoben.

| σ | Beide erhalten | Nur Original erhalten | Nur Kandidat erhalten | Keines erhalten | Nettoänderung |
|---|---|---|---|---|---|
| 0 | 64 | 0 | 0 | 0 | 0 |
| 5 | 39 | 2 | 13 | 10 | 11 |
| 10 | 3 | 0 | 14 | 47 | 14 |
| 15 | 0 | 0 | 2 | 62 | 2 |

Die Gewinne und Verluste sind pro Start gepaart, nicht aus zwei verschiedenen Rauschkohorten abgeleitet.15° war nicht trainierte Extrapolation und bleibt mit2/64 Erhaltung schwach. Höhere Soft-IoU oder Endexaktheit werden nicht als durchgehender Erfolg umgedeutet.

### Ausfälle und Erholung

| Modell | σ | Früh gebildet | Nach Bildung ausgefallen | Erholt | Median erste Bildung | Median erster Fehler | Falsche exakte Pose irgendwann |
|---|---|---|---|---|---|---|---|
| original | 0 | 64 | 0 | 0 | 28.0 | — | 0 |
| original | 5 | 58 | 17 | 0 | 29.0 | 66.0 | 0 |
| original | 10 | 15 | 12 | 3 | 30.0 | 53.0 | 0 |
| original | 15 | 5 | 6 | 2 | 34.5 | 53.0 | 0 |
| finetuned | 0 | 64 | 0 | 0 | 27.0 | — | 0 |
| finetuned | 5 | 56 | 4 | 1 | 28.0 | 47.0 | 0 |
| finetuned | 10 | 27 | 10 | 2 | 30.0 | 42.5 | 0 |
| finetuned | 15 | 5 | 3 | 0 | 30.0 | 36.0 | 0 |

Bildungsmediane beziehen sich auf alle bis128 irgendwann exakt gebildeten Starts, frühe Formation separat auf≤48. Erster Verlust wird ab der allerersten Exaktheit gezählt. Eine spätere Erholung löscht diesen Fehler nicht. Endfehler und Soft-IoU werden bei128 gemessen. Nicht beobachtete Ereignisse stehen als—bzw. in den individuellen Daten als−1.

### Ergebnisse je vorgeschriebener Pose

| σ | φ | Original: Bildung / erhalten / Endexakt | Langes Fenster: Bildung / erhalten / Endexakt |
|---|---|---|---|
| 0 | 0 | 16 / 16 / 16 | 16 / 16 / 16 |
| 0 | 90 | 16 / 16 / 16 | 16 / 16 / 16 |
| 0 | 180 | 16 / 16 / 16 | 16 / 16 / 16 |
| 0 | 270 | 16 / 16 / 16 | 16 / 16 / 16 |
| 5 | 0 | 14 / 10 / 10 | 15 / 14 / 14 |
| 5 | 90 | 16 / 9 / 9 | 14 / 13 / 14 |
| 5 | 180 | 14 / 11 / 11 | 13 / 12 / 12 |
| 5 | 270 | 14 / 11 / 11 | 14 / 13 / 13 |
| 10 | 0 | 1 / 0 / 1 | 4 / 3 / 3 |
| 10 | 90 | 6 / 1 / 2 | 8 / 3 / 4 |
| 10 | 180 | 3 / 1 / 1 | 6 / 4 / 5 |
| 10 | 270 | 5 / 1 / 2 | 9 / 7 / 7 |
| 15 | 0 | 1 / 0 / 0 | 1 / 0 / 0 |
| 15 | 90 | 2 / 0 / 0 | 2 / 1 / 2 |
| 15 | 180 | 1 / 0 / 1 | 1 / 1 / 2 |
| 15 | 270 | 1 / 0 / 0 | 1 / 0 / 0 |

Jeweils16 Starts pro Gruppe. Es wird strikt die durchφ vorgegebene seed-relative Pose geprüft, niemals die beste nachträglich gewählte Orientierung. Die kleinen Posegruppen sind keine unabhängigen Trainingsreplikate und erlauben keine belastbare allgemeine Aussage über Orientierungsasymmetrie.

## Audit und tatsächlicher Aufwand

Quellhash, striktes B-Laden, bitgleiche verrauschte Winkel über128 Schritte, gemeinsamer C4-Schritt und Torusmaskenrotation bestanden. Beiσ0 stimmt der48er-Rollout bitgenau mit dem Archivmodell überein. Der Loss bei t=128 allein ist an das anfängliche h angeschlossen (Gradientennorm 9.81506e-07); die h-Ausgangszeilen erhalten Gradienten der Norm 9.2609e-05, die unbenutzte Winkelausgangszeile exakt keine. Der späte Loss besitzt `requires_grad=True`. Das prüft den tatsächlich durchgängigen langen Gradientenpfad.

Drei verworfene Dry-Updates: 0.231s, 0.07711s/Update, CUDA-Peak 397.5MiB. Die Freigabegrenzen lagen vorab bei0,5s/Update und9000MiB. Batch8 und alle späten Snapshots konnten unverändert bleiben. Graph-Warmup/Capture setzen Quellgewichte, Adam-Momente und Schrittzähler vollständig zurück; sie zählen nicht als reguläre Updates.

Audit einschließlich Dry-Run und Setup: 2.414s. Reguläre100 Updates: 7.724s gemessene Update-Walltime. Gesamter Trainingsprozess inklusive Initialisierung, Capture, Validierungen und Ausgabe: etwa12s, aus serverseitiger Log-Erstellung bis Abschlussdatei rekonstruiert (ca.1s-Auflösung). Finaler Test: 1.907s für512 kurze Trajektorien. Validierung: 288 Trajektorien, im Trainingsprozess enthalten. Dies sind Walltimes serieller GPU-Nutzung, keine profilerbasierten reinen Kernelzeiten.

Training: 800 Beispiele, σ0°/5°/10° tatsächlich[185, 403, 212]; Posen jeweils[200, 200, 200, 200]. Smoke175710, Training175720, Validierung175730, Test175740; separate Posestreams jeweils+2000000, Winkelstandardnormalfelder+2, Mischungsstream+3. Alle vier für das Training verwendeten RNG-Zustände sowie Adam und Historie liegen im Fortsetzungszustand. Es wurde keine Fortsetzung ausgeführt.

Quelle SHA-256 `afa6ca847aa3172accb286702cf064fb65705a44d59ebc550216ce28eea81fcf`. Gewählter Checkpoint `best.pt`, Update100, SHA-256 `40a9062d3285f9185dd3f5dd14fb090dd493eba7a13d90efb67a94ff40564554`. Die CPU-Konsistenzprüfung kontrolliert Quell-/Checkpointhashes, Auswahl, tatsächliche Optimizerupdates, unveränderte unbenutzte Winkelzeile, gepaarte Testeingaben und die individuellen Erfolgszahlen. `manifest.sha256` sichert alle gelieferten Ein-/Ausgabedateien einschließlich Code und Aufgabenhash. Es werden dabei keine zusätzlichen Trajektorien simuliert.

## Interpretation und Grenzen

Die Hypothese längerer zeitlicher Beaufsichtigung wird in diesem kurzen Fine-Tuning-Pilot durch bessere durchgehende Erhaltung bei5° unterstützt. Die saubere0°-Leistung bleibt erhalten. Der Effekt ist jedoch unvollständig und für15° nur gering; weder eine vollständig winkelrobuste Lösung noch eine neue Langzeit-Stabilitätsgarantie wurde erreicht.

Es wurde ein einziges Ausgangsnetz nachtrainiert. Gegenüber Task16 unterscheiden sich neben dem Supervisionsfenster auch Pilotbudget und Zufallsstreams; es gibt keinen neuen, gleichzeitig gepaarten Trainingsarm mit kurzem Fenster. Der Original-vs-Kandidat-Test belegt deshalb den beobachteten Nutzen dieser Intervention, isoliert aber nicht abschließend deren Ursache. Insbesondere ist eine Attraktoränderung eine mögliche Erklärung, kein gemessener oder bewiesener Mechanismus.

t=128 ist zugleich das späteste beaufsichtigte Zeitfenster und der Testhorizont. Generalisierung über neue Rauschfelder wurde geprüft, zeitliche Extrapolation über128 dagegen nicht. Keine Aussage über512/4096, Regeneration, dynamische Winkel oder allgemeine Erfolgswahrscheinlichkeit unabhängig trainierter Netze.

**Nach100 Updates und genau einem unabhängigen gepaarten Kurztest wurde vollständig gestoppt.** Kein Neutraining, keine zweite Replikation, Hyperparametersuche, weitere Checkpointauswahl oder16D-/Spektralanalyse. Der optionale gespeicherte Task16-Kandidat wurde zur Kostenbegrenzung nicht zusätzlich evaluiert.

![Validierung und gepaarter Kurztest](paired_robustness.png)
