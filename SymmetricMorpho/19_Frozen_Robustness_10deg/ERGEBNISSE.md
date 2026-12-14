# Task19: gezieltes10°-Nachtraining erreicht das primäre Ziel nicht

**Kein beobachteter Zugewinn der durchgehenden10°-Erhaltung bis256:** Die Task18-Quelle erreicht auf den neuen gepaarten Starts22/64, der vorab gewählte Task19-Kandidat21/64. Bis128 verbessert sich die Erhaltung zwar23→26/64; danach verliert der Kandidat fünf zuvor erhaltene Formen, die Quelle eine. Höhere Soft-IoU und bessere frühe Formation sind daher kein Erfolg im primären Stabilitätskriterium.

Bei0° bleiben beide Modelle64/64 durchgehend exakt. Bei5° verbessert sich die Gesamterhaltung bis256 von53/64 auf57/64; zwei zuvor erfolgreiche Starts der Quelle scheitern jedoch beim Kandidaten. Die geschützte Leistung ist somit auf diesem Test insgesamt erhalten, aber nicht für jedes individuelle5°-Beispiel.

## Neuer Vorher/Nachher-Test auf denselben Starts

Je64 neue Starts,16 jeφ, gekoppelte h-Felder, Seedorte,φ und standardnormale z-Felder über beide Modelle und alleσ. Quelle ist unverändertes Task18 best.pt. Die älteren Task18-Zahlen16/64 bei10° und60/64 bei5° gehören zu einer anderen Testkohorte; der gültige Vergleich hier lautet22→21 bzw.53→57. Alle Nenner sind64, sofern nicht ausdrücklich die frühe Formation als bedingter Nenner genannt wird.

| σ (SD) | Formation≤48: Quelle → neu | Erhaltung128: Quelle → neu | Erhaltung256: Quelle → neu | Bedingte Erhaltung256 |
|---|---|---|---|---|
| 0° | 64 → 64 | 64 → 64 | 64 → 64 | 64/64 → 64/64 |
| 5° | 63 → 63 | 53 → 58 | 53 → 57 | 53/63 → 57/63 |
| 10° | 34 → 37 | 23 → 26 | 22 → 21 | 22/34 → 21/37 |
| 15° | 10 → 13 | 4 → 10 | 4 → 6 | 4/10 → 6/13 |

Erhaltung verlangt: allererste exakte vorgegebene Pose≤48 und danach null Fehlerpixel in jedem Schritt bis zum jeweiligen Horizont. Eine Erholung löscht den ersten Fehler nicht. Die128er-Ergebnisse sind Präfixe derselben einmaligen256er-Trajektorien.15° ist nicht trainierte Extrapolation und beeinflusste keine Auswahl.

| σ | bis t | Beide erhalten | Nur Quelle | Nur Kandidat | Keines | Netto |
|---|---|---|---|---|---|---|
| 0 | 128 | 64 | 0 | 0 | 0 | 0 |
| 0 | 256 | 64 | 0 | 0 | 0 | 0 |
| 5 | 128 | 52 | 1 | 6 | 5 | 5 |
| 5 | 256 | 51 | 2 | 6 | 5 | 4 |
| 10 | 128 | 22 | 1 | 4 | 37 | 3 |
| 10 | 256 | 18 | 4 | 3 | 39 | -1 |
| 15 | 128 | 3 | 1 | 7 | 53 | 6 |
| 15 | 256 | 1 | 3 | 5 | 55 | 2 |

Bei10° bis256 gewinnt der Kandidat drei zuvor erfolglose Starts und verliert vier zuvor erfolgreiche. Die Nettoänderung−1/64 ist klein und beweist keine allgemeine Verschlechterung über andere Trainingsläufe, erfüllt aber ausdrücklich nicht das Verbesserungsziel dieses Experiments.

## Extrapolation jenseits des Lossfensters

| Modell | σ | Bis128 erhalten | Erster Verlust nach128 | Bis256 erhalten |
|---|---|---|---|---|
| source | 0 | 64 | 0 | 64 |
| source | 5 | 53 | 0 | 53 |
| source | 10 | 23 | 1 | 22 |
| source | 15 | 4 | 0 | 4 |
| continued | 0 | 64 | 0 | 64 |
| continued | 5 | 58 | 1 | 57 |
| continued | 10 | 26 | 5 | 21 |
| continued | 15 | 10 | 4 | 6 |

Der Kandidat verliert nach128 bei5° eine, bei10° fünf und bei15° vier zuvor durchgehend exakte Formen. Bei10° sind das5/26 zuvor erhaltene Starts; die Quelle verliert1/23. Späte Verluste tragen damit wesentlich zum Scheitern des primären10°-Ziels bei. Dies ist begrenzte zeitliche Extrapolation trotz besserer Passung im beaufsichtigten Fenster, kein Nachweis robuster Langzeitstabilität. Alle ersten Verluste dieser Klasse stehen in `late_losses.tsv`.

| Modell | σ | t | Endexakt /64 | Mittlere Fehlpixel | Maximale Fehlpixel | Mittlere Soft-IoU | Minimale Soft-IoU |
|---|---|---|---|---|---|---|---|
| source | 0 | 128 | 64 | 0 | 0 | 0.999288 | 0.999287 |
| source | 0 | 256 | 64 | 0 | 0 | 0.999272 | 0.999272 |
| source | 5 | 128 | 57 | 0.109375 | 1 | 0.993729 | 0.950113 |
| source | 5 | 256 | 57 | 0.109375 | 1 | 0.993689 | 0.949695 |
| source | 10 | 128 | 26 | 1.48438 | 8 | 0.933060 | 0.679703 |
| source | 10 | 256 | 25 | 1.875 | 11 | 0.916185 | 0.566294 |
| source | 15 | 128 | 7 | 4.98438 | 17 | 0.798141 | 0.429523 |
| source | 15 | 256 | 7 | 6.10938 | 22 | 0.759015 | 0.312194 |
| continued | 0 | 128 | 64 | 0 | 0 | 0.998259 | 0.998248 |
| continued | 0 | 256 | 64 | 0 | 0 | 0.998221 | 0.998218 |
| continued | 5 | 128 | 61 | 0.046875 | 1 | 0.994668 | 0.940797 |
| continued | 5 | 256 | 60 | 0.078125 | 2 | 0.993035 | 0.890351 |
| continued | 10 | 128 | 34 | 0.8125 | 4 | 0.957636 | 0.818164 |
| continued | 10 | 256 | 27 | 1.26562 | 8 | 0.937908 | 0.691671 |
| continued | 15 | 128 | 12 | 3.40625 | 15 | 0.855527 | 0.439586 |
| continued | 15 | 256 | 9 | 3.90625 | 23 | 0.834426 | 0.333511 |

Besonders bei10° bis256: mittlere Soft-IoU0,916185→0,937908 und mittlere Endfehler1,875→1,265625 verbessern sich, die strenge Erhaltung22→21/64 aber nicht. Endexaktheit25→27/64 ist ebenfalls kein Ersatz für ununterbrochene Exaktheit.

## Schutz von0° und5° und einzelne Regressionsfälle

Auf der festen Validierung wurde jeder neue Kandidat mit0°≠32/32 oder5° unter der Quellzahl30/32 ausgeschlossen. Im unabhängigen Test hat0° keinerlei diskordante Verluste. Bei5° stehen bis256 sechs individuellen Gewinnen zwei Verlusten gegenüber. Die zwei Verluste sind trotz netto besserer Quote ausdrücklich zu nennen.

| σ | Horizont | Organismus | φ | Quelle: erste Form | Kandidat: erste Form | Kandidat: erster Fehler |
|---|---|---|---|---|---|---|
| 5 | 128 | 29 | 0 | 29 | 29 | 119 |
| 5 | 256 | 29 | 0 | 29 | 29 | 119 |
| 5 | 256 | 49 | 0 | 29 | 30 | 198 |

Mehrfach gelistete Organismen beziehen sich auf unterschiedliche Horizonte. Vollständige Paardaten und Ereignisse: `protected_regressions.tsv`, `paired_outcomes.tsv`, `test_organisms.tsv`.

## Auswahl und Laufentscheidung vor dem Test

Quelle0 ist obligatorischer Kandidat. Rangfolge unter zulässigen neuen Kandidaten:10° durchgehend bis128, dann5° durchgehend, dann10°-Formation≤48, dann früherer Trainingsupdate. Regeln und Seeds wurden vor der Optimierung in `criteria.json` gespeichert.

| Neue Updates | Mean Loss letzte100 | 0° Formation / erhalten128 | 5° Formation / erhalten128 | 10° Formation / erhalten128 | Zulässig |
|---|---|---|---|---|---|
| 0 | — | 32 / 32 | 31 / 30 | 16 / 7 | ja |
| 100 | 0.0114977 | 32 / 32 | 31 / 26 | 19 / 9 | nein |
| 200 | 0.00812611 | 32 / 32 | 32 / 30 | 18 / 12 | ja |
| 300 | 0.00847049 | 32 / 32 | 32 / 29 | 20 / 11 | nein |
| 400 | 0.00730584 | 32 / 32 | 32 / 30 | 24 / 12 | ja |

Die neue feste Validierung ergibt bei Quelle0 zehn Grad7/32 und fünf Grad30/32. Die historische Task18-Validierung13/32 bei10° nutzte andere Starts. Der absolute, vorab festgelegte Fortsetzungsgrenzwert16/32 wurde nicht nachträglich an die neue Ausgangsquote angepasst.

Das200er-Sicherheitsgate ist bestanden (0°32/32≥28). Nach400 besteht der letzte Zustand auch die ersten PhaseII-Bedingungen (0°32/32≥31 und5°30/32≥29). Die zusätzliche erforderliche Bedingung eines zulässigen neuen Checkpoints mit10°≥16/32 scheitert: Maximum12/32. Daher kein PhaseII-Training und insgesamt400 neue Updates. `pilot_decision.json` dokumentiert dies vor dem finalen Test.

Update200 und400 sind zulässig und erreichen beide10°12/32 sowie5°30/32. Das vorab definierte dritte Kriterium wählt Update400:24 statt18 frühe10°-Formationen. Update100 und300 verletzen den5°-Schutz. Auswahl und Checkpointhash wurden vor der einmaligen Testkohorte in `selection.json` festgeschrieben. Nach dem negativen256er-Ergebnis wurde kein Checkpoint ausgetauscht.

### Trend oder Sättigung?

Die10°-Validierungserhaltung steigt von7/32 der Quelle auf9/32 bei100 und12/32 bei200. Danach12→11→12/32: kein klarer weiterer Aufwärtstrend der strengen Zielgröße. Gleichzeitig steigt die10°-Soft-IoU von0,9418 bei200 auf0,9522 bei300, während die Erhaltung12→11 sinkt. Bei400 beträgt die Soft-IoU0,9621, ohne Überschreiten des Erhaltungsplateaus12/32. Der sinkende Trainingsloss allein rechtfertigt daher keine Fortsetzung.

Das spricht für eine Sättigung dieses kurzen Fine-Tuning-Protokolls und weiterhin begrenzte zeitliche Robustheit. Es beweist nicht, dass Neutraining von Grund auf erforderlich oder überlegen wäre; das wurde nicht verglichen. Eine solche Aussage wäre aus einem einzigen Fortsetzungslauf nicht ableitbar. Es wurde kein neues Experiment angeschlossen.

## Ereignisse und vier vorgegebene Posen

| Modell | σ | Median erste Form | Ausfälle≤128 / ≤256 | Erholt≤128 / ≤256 | Median erster Fehler≤128 / ≤256 | Falsche exakte Pose irgendwann |
|---|---|---|---|---|---|---|
| source | 0 | 28.0 | 0 / 0 | 0 / 0 | None / None | 0 |
| source | 5 | 29.0 | 10 / 10 | 3 / 3 | 40.5 / 40.5 | 0 |
| source | 10 | 32.0 | 12 / 14 | 3 / 4 | 37.0 / 46.0 | 0 |
| source | 15 | 42.0 | 8 / 9 | 2 / 2 | 64.5 / 71.0 | 0 |
| continued | 0 | 29.0 | 0 / 0 | 0 / 0 | None / None | 0 |
| continued | 5 | 29.0 | 5 / 6 | 3 / 3 | 39.0 / 40.5 | 0 |
| continued | 10 | 32.0 | 11 / 18 | 5 / 7 | 42.0 / 93.5 | 0 |
| continued | 15 | 38.0 | 5 / 9 | 1 / 3 | 97.0 / 126.0 | 0 |

Bildungsmediane umfassen alle irgendwann bis256 exakten Formen, die frühe Erfolgsquote separat nur≤48. Ausfälle/Erholungen zählen auch spät gebildete Formen und lassen sich deshalb nicht einfach von der frühen Formation abziehen. Nicht beobachtet ist None/—bzw.−1 in den Einzelereignissen. Fehlermediane gelten nur unter den tatsächlich ausgefallenen Starts.

| σ | φ | Frühbildung: Quelle → neu | Erhaltung128: Quelle → neu | Erhaltung256: Quelle → neu |
|---|---|---|---|---|
| 0 | 0 | 16 → 16 | 16 → 16 | 16 → 16 |
| 0 | 90 | 16 → 16 | 16 → 16 | 16 → 16 |
| 0 | 180 | 16 → 16 | 16 → 16 | 16 → 16 |
| 0 | 270 | 16 → 16 | 16 → 16 | 16 → 16 |
| 5 | 0 | 16 → 16 | 14 → 15 | 14 → 14 |
| 5 | 90 | 16 → 16 | 14 → 15 | 14 → 15 |
| 5 | 180 | 16 → 16 | 13 → 15 | 13 → 15 |
| 5 | 270 | 15 → 15 | 12 → 13 | 12 → 13 |
| 10 | 0 | 7 → 10 | 3 → 4 | 3 → 4 |
| 10 | 90 | 10 → 11 | 8 → 10 | 7 → 8 |
| 10 | 180 | 9 → 10 | 6 → 7 | 6 → 5 |
| 10 | 270 | 8 → 6 | 6 → 5 | 6 → 4 |
| 15 | 0 | 2 → 4 | 0 → 1 | 0 → 1 |
| 15 | 90 | 4 → 6 | 1 → 6 | 1 → 3 |
| 15 | 180 | 3 → 2 | 3 → 2 | 3 → 1 |
| 15 | 270 | 1 → 1 | 0 → 1 | 0 → 1 |

Je16 Starts pro Posegruppe. Andere Orientierungen zählen niemals als Erfolg. Alle Endfehler-/IoU-/Ereignismaße jeσ undφ stehen in `final_summary.tsv`. Die kleinen Gruppen erlauben keine allgemeine Aussage über Orientierungsasymmetrie oder Erfolgsraten unabhängig trainierter Netze.

## Audit, Herkunft und tatsächlicher Aufwand

Quellhash `abafe5c199996f5a7d5566732eb3d957cfc3d49827c76a34e13808df8722acb7` vor Verwendung geprüft. B-Variante, striktes Laden, statische verrauschte Winkel über128 Schritte, C4-/Torusmasken, bitgleicher Regelabgleich und voller128er-Gradientenpfad bestanden. Gradient zum anfänglichen h:0.000116127; h-Ausgangszeilen:0.00372028; unbenutzte Winkelzeile exakt null. Im Test blieben alle576 Winkel nach jedem Schritt bis256 bitgenau unverändert. Modell, Masken und Loss sind unveränderte Task18-Implementierungen.

Drei verworfene Dry-Updates:0.231s, 0.07713s/Update, CUDA-Peak397.5MiB. Vorab gesetzte Schutzgrenzen0,2s/Update und1024MiB eingehalten. Audit samt Dry/Setup:2.381s. Reguläre400 Update-Walltime:30.990s; gesamter Trainingsprozess inklusive Setup/Validierung/Ausgabe:34.875s. Finaler Test:3.543s für512 kurze Trajektorien. Validierung:480 Trajektorien bis128. Serielle zugewiesene GPU1; keine reinen Kernelzeiten behauptet.

Tatsächliche3200 Trainingsbeispiele nachσ0°/5°/10°:[603, 991, 1606], Posen jeweils800. Feste Mischung20%/30%/50% und LR0,0001 wurden nicht geändert. Frischer Adam zu Beginn, tatsächlich Schritt0/100/200/300/400 geprüft; keine Übernahme der Task18-Momente. Graph-Warmups/Capture werden vollständig zurückgesetzt. Alle vier verwendeten RNG-Streams und Adam-Momente liegen in den hashgeprüften Zuständen abUpdate0. Es wurde kein Resume oder zweiter Arm ausgeführt.

Getrennte Streams: Audit195710, Training195720, Validierung195730, Test195740; Pose jeweils+2000000, z+2, Mischung+3. Kein Task18-Validierungs-/Testset wurde zur Auswahl benutzt. Gleiche neue Finalinputs über Modelle undσ wurden mit SHA-256 dokumentiert und CPU-seitig gepaart geprüft.

Gewähltes `best.pt` nach400 neuen Task19-Updates SHA-256 `9caa00247483ac85ccccabd31d72b868a271e82e89c04cc996c4938c9f4d78c3`. `state_hashes.json` und `hashes.json` sichern Zwischen-/Quell-/Bestzustände; `manifest.sha256` die gelieferten Ein-/Ausgaben. Die CPU-Prüfung kontrolliert Quellen, Optimizerzähler/LR, Quelle0-Nullmomente, Auswahlregel, eingefrorene unbenutzte Ausgangszeile und individuelle Erfolgszahlen. Ergebnis:`verification.json`. Alte Task11–18-Dateien bleiben unangetastet.

## Antworten auf die Abschlussfragen

1. **10° bis256 verbessert?** Nein:22→21/64 auf genau denselben Starts, trotz23→26/64 bis128 und besserer mittlerer Endqualität.
2. **0°/5° bewahrt?**0° ja,64/64.5° insgesamt verbessert53→57/64, aber zwei individuell erfolgreiche Quellenstarts regressieren.
3. **Verluste nach128?** Ja: Kandidat bei10° fünf von26 zuvor erhaltenen Starts, Quelle einer von23; bei5° ein neuer später Verlust, bei15° vier.
4. **Weiterer Trend?** Strenge10°-Validierung nach200 weitgehend auf12/32 gesättigt. Kein Grund für automatische Fortsetzung und kein Beweis, dass Neutraining notwendig wäre.

**Nach400 neuen Updates, fester Checkpointwahl und einem gepaarten256er-Test vollständig gestoppt.** Keine zweite Stufe, Nachtests, Reparatur, Hyperparametersuche, neue Forschungsaufgabe oder512er-/4096er-Simulation. Die Schlussfolgerung gilt für dieses eine bereits gelernte Netz und diese Verteilungen/Horizonte.

![10°-Validierung und zeitliche Erhaltung](paired_10deg.png)
