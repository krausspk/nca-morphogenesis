# Task16: kurzes Nachtraining auf statische Winkelunordnung

**Das Hauptziel wurde nicht erreicht.** Der nach vorab festgelegter Validierungsregel gewählte200er-Kandidat erhält bei0° die Zuverlässigkeit, verschlechtert im neuen gepaarten Test aber die durchgehende5°-Erhaltung von42/64 auf35/64. Frühe Formation und mittlere Endfehlpixel verbessern sich dort gleichzeitig. Ein günstigerer früher Morphologie-Loss belegt somit keine bessere Formerhaltung.

Ein Fine-Tuning-Lauf aus dem unveränderten Task11-B-Netz,400 neue Adam-Updates. Keine dynamischen Winkel, Architekturänderungen oder Zusatzverluste. Die optionale800er-Stufe wurde wegen deutlicher0°-Regressionsprobleme im400er-Zustand verworfen. Der finale Test wurde einmalig nach Auswahl durchgeführt; es folgte keine weitere Checkpointsuche.

## Vorher/Nachher auf denselben neuen Starts

Je64 neue Starts,16 je φ; exakt dieselben h-Felder, Seedorte, φ und Standardnormalfelder über beide Modelle und σ-Stufen. Primärer Vergleich ist das hier ebenfalls ausgewertete Originalmodell. Die älteren Task15-Zahlen43/64 bei5° gehören zu einem anderen Seed und werden nicht mit dem Kandidaten vermischt.

| σ (SD) | Formation ≤48: Original → neu | Durchgehend bis128: Original → neu | Exakt128: Original → neu | Endfehler Mittel: Original → neu | Endfehler max: Original → neu | Soft-IoU: Original → neu |
|---|---|---|---|---|---|---|
| 0° | 64 → 64 | 64 → 64 | 64 → 64 | 0 → 0 | 0 → 0 | 0.999843 → 0.998803 |
| 5° | 60 → 63 | 42 → 35 | 43 → 35 | 1.812 → 0.9688 | 14 → 9 | 0.927809 → 0.956162 |
| 10° | 24 → 42 | 8 → 11 | 11 → 13 | 5.938 → 3.891 | 18 → 17 | 0.771891 → 0.840719 |
| 15° | 6 → 15 | 0 → 1 | 0 → 1 | 10.8 → 9.188 | 32 → 28 | 0.609389 → 0.662411 |

Die Erfolgsnenner sind jeweils64. Durchgehend bedeutet: erste exakte vorgeschriebene Pose spätestens48, danach kein einziger Fehlerpixel bis128. Endexaktheit oder spätere Erholung allein genügt nicht.15° war nicht Bestandteil der Trainingsmischung;30° und alle längeren Horizonte wurden ausgelassen.

| σ | Beide erhalten | Nur Original erhalten | Nur Kandidat erhalten | Keines erhalten | Nettoänderung |
|---|---|---|---|---|---|
| 0 | 64 | 0 | 0 | 0 | 0 |
| 5 | 26 | 16 | 9 | 13 | -7 |
| 10 | 5 | 3 | 6 | 50 | 3 |
| 15 | 0 | 0 | 1 | 63 | 1 |

## Frühe Auswahl und Pilotentscheidung

Striktes0°-Gate: mindestens die32/32 frühen und32/32 durchgehend korrekten Quellmodell-Validierungsstarts. Danach lexikographisch:5° durchgehend,5° früh gebildet,10° durchgehend,10° früh gebildet, frühere Updates. Diese Regel wurde in `criteria.json` und Code vor dem GPU-Lauf fixiert. Quelle0 war verpflichtender Kandidat. Alle Zahlen der folgenden Tabelle beziehen sich auf dieselben32 festen Validierungsstarts jeσ bis128.

| Update | Mean Trainingsloss letzte100 | 0° Formation / Erhaltung | 5° Formation / Erhaltung | 10° Formation / Erhaltung | 0°-Gate zulässig |
|---|---|---|---|---|---|
| 0 | — | 32 / 32 | 27 / 19 | 13 / 5 | ja |
| 100 | 0.007584 | 32 / 27 | 32 / 12 | 16 / 4 | nein |
| 200 | 0.005462 | 32 / 32 | 31 / 20 | 18 / 5 | ja |
| 300 | 0.004227 | 32 / 32 | 31 / 13 | 21 / 5 | ja |
| 400 | 0.003663 | 32 / 0 | 31 / 4 | 22 / 3 | nein |

Der aktuelle400er-Zustand formt bei0° zunächst32/32 exakte F, erhält danach aber0/32 durchgehend und ist bei128 in0/32 exakt (jeweils ein falsches Endpixel). Median des ersten Fehlerschritts: 108.0. Die Voraussetzung für eine regressionsfreie Fortsetzung ist damit nicht erfüllt. Trotz sinkenden frühen Trainingsverlusts wird bei400 gestoppt. `last_400.pt` und vollständige Adam-/RNG-Zustände bleiben erhalten.

Das Gate und der geringfügige5°-Validierungsgewinn19→20 wählen Update200; Update300 erfüllt zwar0°, hat bei5° aber nur13/32 Erhaltung. Der geringe, auf32 Validierungsstarts ausgewählte Gewinn überträgt sich nicht auf den unabhängigen64er-Test. Das negative Testergebnis führte zu keinem Ausweichen auf andere Checkpoints.

## Ausfälle, Erholung und vier Orientierungen

| Modell | σ | Früh gebildet /64 | Nach erster Bildung ausgefallen | Erholt | Median erste Bildung | Median erster Fehler | Falsche exakte Pose irgendwann |
|---|---|---|---|---|---|---|---|
| original | 0 | 64 | 0 | 0 | 28.0 | — | 0 |
| original | 5 | 60 | 18 | 1 | 29.0 | 55.5 | 0 |
| original | 10 | 24 | 16 | 0 | 30.0 | 67.5 | 0 |
| original | 15 | 6 | 6 | 1 | 32.0 | 54.0 | 0 |
| finetuned | 0 | 64 | 0 | 0 | 28.0 | — | 0 |
| finetuned | 5 | 63 | 28 | 0 | 28.0 | 107.0 | 0 |
| finetuned | 10 | 42 | 32 | 3 | 30.0 | 59.5 | 0 |
| finetuned | 15 | 15 | 15 | 0 | 31.5 | 55.0 | 0 |

Bildungsmediane beziehen sich auf alle bis128 irgendwann exakt gebildeten Starts; die separate frühe Formation verlangt≤48. Fehlermediane berücksichtigen nur Starts mit einem Fehler nach erster Exaktheit. Bei5° fallen im Original18 zunächst exakte Starts aus, im Kandidaten28. Dessen kleinere mittlere Endfehlerzahl bedeutet hier häufiger kleine Abweichungen statt zuverlässiger pixelgenauer Erhaltung.

| σ | φ | Original: Formation / erhalten / Endexakt | Kandidat: Formation / erhalten / Endexakt |
|---|---|---|---|
| 0 | 0 | 16 / 16 / 16 | 16 / 16 / 16 |
| 0 | 90 | 16 / 16 / 16 | 16 / 16 / 16 |
| 0 | 180 | 16 / 16 / 16 | 16 / 16 / 16 |
| 0 | 270 | 16 / 16 / 16 | 16 / 16 / 16 |
| 5 | 0 | 15 / 9 / 9 | 16 / 11 / 11 |
| 5 | 90 | 14 / 11 / 12 | 16 / 9 / 9 |
| 5 | 180 | 15 / 12 / 12 | 15 / 8 / 8 |
| 5 | 270 | 16 / 10 / 10 | 16 / 7 / 7 |
| 10 | 0 | 8 / 3 / 4 | 11 / 4 / 5 |
| 10 | 90 | 5 / 4 / 5 | 12 / 5 / 6 |
| 10 | 180 | 6 / 0 / 0 | 8 / 0 / 0 |
| 10 | 270 | 5 / 1 / 2 | 11 / 2 / 2 |
| 15 | 0 | 2 / 0 / 0 | 5 / 0 / 0 |
| 15 | 90 | 1 / 0 / 0 | 3 / 1 / 1 |
| 15 | 180 | 2 / 0 / 0 | 1 / 0 / 0 |
| 15 | 270 | 1 / 0 / 0 | 6 / 0 / 0 |

Alle Gruppen haben16 Starts. Die Posen sind strikt durch φ vorgegeben; es gibt keine Best-of-four-Wertung. Die kleinen Gruppen erlauben keine belastbare Aussage über generelle Unterschiede zwischen Orientierungen. `final_summary.tsv` enthält alle Kennzahlen auch jeφ, `test_organisms.tsv` die512 einzelnen Verläufe als kompakte Ereignis-/Endwerte.

## Audit, Aufwand und Reproduktion

Quellhash, B-Variante, verrauschte48-Schritt-Winkelkonstanz, Zielrotation, h-Autograd und bitgleicher0°-Rollout zum Archiv bestanden. Norm des h-Ausgangszeilen-Gradienten im Audit: 0.421911; Winkel-Ausgangszeile exakt null. Auch nach400 Updates ist diese unbenutzte Zeile bytegleich zum Quellmodell. Graph-Capture setzt Gewichte und Adam-Momente auf den Quellzustand zurück. Der frische reguläre Adam startet beiSchritt0. Die vier verwendeten Datenstreams und Adam-Momente sind vollständig gespeichert.

20 verworfene Smoke-Updates: 0.611s (0.03053s/Update), im Auditgesamtaufwand von 2.113s enthalten.400 reguläre Updates: 12.069s gemessene Update-Walltime. Gesamter Trainingsprozess einschließlich Initialisierung, Capture, fünf dreistufigen Validierungen und Ausgabe: ca.17s (serverseitige Log-/Abschlussdateizeiten, etwa1s-Auflösung). Finaler gepaarter Test: 1.932s für512 kurze Trajektorien. Die480 Validierungstrajektorien sind im Trainingsprozess enthalten. Alle GPU-Jobs liefen seriell auf physischer GPU1. Keine profilerbasierte reine Kernelzeit behauptet.

Tatsächliche Trainingshäufigkeiten σ0°/5°/10°: [785, 1644, 771] von3200 Beispielen; Posen exakt[800, 800, 800, 800]. Generatorschema und sämtliche Seeds stehen in README: Training165720, Validierung165730, finaler Test165740, Pose jeweils+2000000, z jeweils+2, Trainingsmischung+3. Task15-Daten wurden nicht zur Auswahl benutzt.

Quelle SHA-256 `afa6ca847aa3172accb286702cf064fb65705a44d59ebc550216ce28eea81fcf`. Gewählter Checkpoint `best.pt`, Update200, SHA-256 `d174d10a6923a9c7ef86500893b517e013cf0edcbbf3742f38380890c4edc3fa`. `hashes.json` sichert außerdem End- und Fortsetzungszustände. Das CPU-Berichtsprogramm hat Dateihashes, Auswahlregel, tatsächliche400 Optimizerupdates, Paarung der Testeingaben und Einzelereigniszahlen nachgerechnet; Ergebnis `verification.json`.

Der erste Start stoppte bereits beim Python-Import an einer unbenutzten, aus der alten Trainingsdatei übernommenen Validierungsabhängigkeit. Diese wurde entfernt, bevor Audit, Smoke oder Training begannen; `setup_import_failure.log` bleibt dokumentiert. Es gab dadurch keinen zweiten regulären Lauf und keine Änderung der Daten-/Auswahlregel.

## Schlussfolgerung und Grenzen

Der kurze Versuch verbessert die frühe Bildung und einige Endqualitätsmaße unter statischem Winkelrauschen. Für das zentrale Ziel einer zuverlässig **durchgehend** korrekten5°-Morphogenese ist er jedoch negativ:42→35/64. Bei0° erhält der ausgewählte Kandidat64/64, während andere Zwischenzustände trotz perfekter früher Formation schwere Erhaltungsregressionen zeigen.10° steigt von8→11/64 und15° von0→1/64; das sind kleine beobachtete Gewinne, kein Nachweis breit robuster Stabilität.

Es wurde ein bereits trainiertes Netz nachtrainiert, keine Serie unabhängiger Netze. Die Ergebnisse erlauben keine allgemeine Erfolgswahrscheinlichkeit, keine Aussage über Vorteile dynamischer Winkel und keine Langzeitgarantie bis4096. Es erfolgten keine weiteren Trainingsupdates, Versuchsarme, Dosen oder Langzeitsimulationen. Die wenigen optionalen Beispielsnapshots wurden zur Kostenbegrenzung weggelassen.

![Validierung und gepaarter Kurztest](paired_robustness.png)
