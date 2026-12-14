# Task18: kontrollierte Fortsetzung und Extrapolation bis256

**Bei5° verbessert die kontrollierte Fortsetzung die durchgehende Formerhaltung auch jenseits des Trainingshorizonts.** Im neuen gepaarten Test bleiben60/64 Starts bis256 exakt, gegenüber50/64 der unveränderten Task17-Quelle. Bei0° erreichen beide64/64. Bei10° und15° ist die Robustheit weiterhin begrenzt; insbesondere gehen beim Kandidaten nach128 noch Formen verloren.

Ein Fine-Tuning-Lauf aus Task17 best.pt (dessen Update100), frischer Adam zu Beginn von Task18.200 neue Updates in PhaseI; nach positivem vorab definiertem Gate weitere200 mit höherem10°-Anteil. Gewählt wird Update400 ausschließlich anhand der festen Validierung bis128. Kein256er-Wert führte zur Nachauswahl.

## Frühe Bildung, Erhaltung128 und echte Extrapolation256

Alle Quoten beziehen sich auf dieselben64 neuen Starts proσ,16 jeφ; h, Seedorte,φ und Standardnormalfelder sind über Modelle undσ gepaart. Quelle bezeichnet hier Task17 best.pt, nicht das ursprüngliche Task11-B-Netz. Die128er-Zahlen sind Präfixe der einmaligen256er-Simulationen.

| σ (SD) | Bildung≤48: Quelle → neu | Erhaltung128: Quelle → neu | Erhaltung256: Quelle → neu | Bedingt256: Quelle → neu |
|---|---|---|---|---|
| 0° | 64 → 64 | 64 → 64 | 64 → 64 | 64/64 → 64/64 |
| 5° | 58 → 63 | 56 → 60 | 50 → 60 | 50/58 → 60/63 |
| 10° | 31 → 41 | 14 → 21 | 12 → 16 | 12/31 → 16/41 |
| 15° | 9 → 12 | 2 → 5 | 0 → 4 | 0/9 → 4/12 |

Durchgehende Erhaltung verlangt erste Exaktheit spätestens48 und danach in jedem Schritt null Fehlerpixel seit dieser allerersten Bildung. Erholung ist kein durchgehender Erfolg. Der bedingte Nenner wird separat ausgewiesen und ersetzt nicht die primäre Quote über alle64 Starts.

Bei5° bleiben alle60 bis128 durchgehend korrekten Kandidatenstarts auch bis256 erhalten. Die Quelle verliert im unbeaufsichtigten Intervall sechs ihrer56 zuvor erhaltenen Starts und endet bei50. Der Zugewinn des Kandidaten beträgt bis256 zehn Starts (+15,6Prozentpunkte). Vier von64 Kandidatenstarts bestehen das strenge Gesamtkriterium weiterhin nicht: einer bildet erst nach48, drei verlieren nach anfänglicher Exaktheit Pixel.

Bei10° fällt die Kandidatenerhaltung zwischen128 und256 von21 auf16/64; die Quelle fällt von14 auf12/64. Bei15° fällt der Kandidat von5 auf4/64, die Quelle von2 auf0/64. Das ist eine begrenzte zeitliche Robustheit, keine umfassend stabile Lösung bei stärkeren Störungen.

| Modell | σ | Horizont | Endexakt /64 | Endfehler Mittel | Endfehler Max | End-Soft-IoU | Minimum Soft-IoU |
|---|---|---|---|---|---|---|---|
| source | 0 | 128 | 64 | 0 | 0 | 0.999776 | 0.999775 |
| source | 0 | 256 | 64 | 0 | 0 | 0.999762 | 0.999762 |
| source | 5 | 128 | 56 | 0.296875 | 5 | 0.986353 | 0.782163 |
| source | 5 | 256 | 50 | 0.390625 | 5 | 0.981787 | 0.782194 |
| source | 10 | 128 | 18 | 2.4375 | 11 | 0.894469 | 0.562387 |
| source | 10 | 256 | 16 | 2.84375 | 15 | 0.879618 | 0.442974 |
| source | 15 | 128 | 3 | 6 | 20 | 0.757259 | 0.347657 |
| source | 15 | 256 | 1 | 7.25 | 33 | 0.716768 | 0.060995 |
| continued | 0 | 128 | 64 | 0 | 0 | 0.999287 | 0.999287 |
| continued | 0 | 256 | 64 | 0 | 0 | 0.999272 | 0.999272 |
| continued | 5 | 128 | 61 | 0.046875 | 1 | 0.996437 | 0.949420 |
| continued | 5 | 256 | 61 | 0.078125 | 3 | 0.995182 | 0.866467 |
| continued | 10 | 128 | 28 | 1.70312 | 14 | 0.924635 | 0.497294 |
| continued | 10 | 256 | 25 | 2.46875 | 22 | 0.898150 | 0.241362 |
| continued | 15 | 128 | 7 | 5.07812 | 20 | 0.791155 | 0.372177 |
| continued | 15 | 256 | 5 | 6.34375 | 24 | 0.748845 | 0.248645 |

Endexaktheit kann wegen später Bildung oder Erholung höher sein als die strenge Erhaltung. Trotz höherer mittlerer Soft-IoU bleiben viele10°-/15°-Starts fehlerhaft. Bei0° ist die mittlere Soft-IoU des Kandidaten etwas niedriger, beide bleiben pixelgenau64/64; dies ist getrennt von der strengen Exaktheit zu beurteilen.

## Gepaarte Gewinne und Verluste

| σ | bis t | Beide erhalten | Nur Quelle | Nur Kandidat | Keines | Netto |
|---|---|---|---|---|---|---|
| 0 | 128 | 64 | 0 | 0 | 0 | 0 |
| 0 | 256 | 64 | 0 | 0 | 0 | 0 |
| 5 | 128 | 55 | 1 | 5 | 3 | 4 |
| 5 | 256 | 49 | 1 | 11 | 3 | 10 |
| 10 | 128 | 11 | 3 | 10 | 40 | 7 |
| 10 | 256 | 6 | 6 | 10 | 42 | 4 |
| 15 | 128 | 2 | 0 | 3 | 59 | 3 |
| 15 | 256 | 0 | 0 | 4 | 60 | 4 |

### Verluste erst nach128

| Modell | σ | Bei128 erhalten | Davon nach128 verloren | Bis256 erhalten |
|---|---|---|---|---|
| source | 0 | 64 | 0 | 64 |
| source | 5 | 56 | 6 | 50 |
| source | 10 | 14 | 2 | 12 |
| source | 15 | 2 | 2 | 0 |
| continued | 0 | 64 | 0 | 64 |
| continued | 5 | 60 | 0 | 60 |
| continued | 10 | 21 | 5 | 16 |
| continued | 15 | 5 | 1 | 4 |

`late_losses.tsv` enthält die16 individuell identifizierten Starts, die bis128 erhalten waren und danach erstmals ausfielen. Ein Austausch des Checkpoints nach Beobachtung dieser Verluste fand nicht statt.

## PhaseI-Gate, Curriculum und Checkpointwahl

| Neue Updates | Mean Loss letzte100 | 0° Bildung / erhalten128 | 5° Bildung / erhalten128 | 10° Bildung / erhalten128 | Zulässig |
|---|---|---|---|---|---|
| 0 | — | 32 / 32 | 30 / 28 | 16 / 9 | ja |
| 100 | 0.012127 | 32 / 32 | 32 / 28 | 18 / 10 | ja |
| 200 | 0.00803632 | 32 / 32 | 32 / 30 | 19 / 11 | ja |
| 300 | 0.0110017 | 32 / 32 | 32 / 30 | 21 / 11 | ja |
| 400 | 0.0114805 | 32 / 32 | 32 / 32 | 20 / 13 | ja |

Validierung jeweils32 feste Starts, acht jeφ, bis128. Quelle0 ist gespeichert. Neue Kandidaten benötigen32/32 frühe und durchgehend erhaltene0°-Formen. Rangfolge vorab:5°-Erhaltung,10°-Erhaltung,5°-Formation,10°-Formation, frühere Updates. Soft-IoU wird nicht zur Auswahl verwendet.

PhaseI-Gate: Quelle5°28/32; Update200 erreicht30/32, also die geforderte Verbesserung um mindestens2/32. Der letzte200er-Zustand erhält0°32/32 und besteht damit auch die Mindestschwelle28/32. Update100 qualifiziert nicht für die Fortsetzung; Update200 qualifiziert. `pilot_decision.json` wurde vor PhaseII geschrieben.

PhaseII verwendet20%0°/40%5°/40%10° statt25%/50%/25%. Sie lädt explizit die200er-Endgewichte, Adam-Momente/Zähler und alle vier RNG-Zustände. Bitgleiche Wiederherstellung wurde vor dem ersten neuen Update geprüft und in `resume_audit.json` protokolliert. Es gab keinen Rücksprung auf einen retrospektiven Bestzustand und keinen zweiten Trainingslauf. Die Historie und100er-/200er-/300er-/400er-Zustände bleiben erhalten.

Nach400 Updates wählt die unveränderte Regel Update400 mit0°32/32,5°32/32 und10°13/32. Diese Entscheidung samt Checkpointhash steht vor dem Test in `selection.json`. Wegen der geänderten Störmischung sind die Trainingslossmittel zwischen PhaseI undII nicht unmittelbar vergleichbar. In den validierten Kontrollpunkten wurde kein Anstieg der Soft-IoU bei gleichzeitig fallender strenger Erhaltungszahl als Erfolg verwendet; maßgeblich bleibt stets das exakte Kriterium.

## Ausfälle, Erholung und Posen

| Modell | σ | Median erste Bildung | Ausfälle≤128 / ≤256 | Erholt≤128 / ≤256 | Median erster Fehler≤128 / ≤256 | Falsche exakte Pose irgendwann |
|---|---|---|---|---|---|---|
| source | 0 | 27.0 | 0 / 0 | 0 / 0 | None / None | 0 |
| source | 5 | 28.0 | 2 / 8 | 0 / 0 | 46.5 / 172.5 | 0 |
| source | 10 | 30.0 | 17 / 19 | 4 / 5 | 49.0 / 51.0 | 0 |
| source | 15 | 30.0 | 7 / 9 | 1 / 1 | 39.0 / 52.0 | 0 |
| continued | 0 | 28.0 | 0 / 0 | 0 / 0 | None / None | 0 |
| continued | 5 | 29.0 | 3 / 3 | 0 / 0 | 45.0 / 45.0 | 0 |
| continued | 10 | 31.0 | 21 / 26 | 7 / 9 | 52.0 / 55.0 | 0 |
| continued | 15 | 33.5 | 8 / 10 | 1 / 1 | 50.5 / 58.0 | 0 |

Bildungsmediane umfassen alle bis256 irgendwann exakten Formen; die frühe Quote verlangt≤48. Fehlermediane sind nur unter den jeweils ausgefallenen Starts definiert und sind kein Erfolgsranking. None/—bedeutet kein beobachtetes Ereignis. `test_organisms.tsv` speichert erste Bildung, ersten Verlust und erste Erholung als absolute Schritte; nicht beobachtet ist−1.

| σ | φ | Bildung: Quelle → neu | Erhaltung128: Quelle → neu | Erhaltung256: Quelle → neu |
|---|---|---|---|---|
| 0 | 0 | 16 → 16 | 16 → 16 | 16 → 16 |
| 0 | 90 | 16 → 16 | 16 → 16 | 16 → 16 |
| 0 | 180 | 16 → 16 | 16 → 16 | 16 → 16 |
| 0 | 270 | 16 → 16 | 16 → 16 | 16 → 16 |
| 5 | 0 | 14 → 16 | 14 → 16 | 11 → 16 |
| 5 | 90 | 14 → 16 | 14 → 15 | 14 → 15 |
| 5 | 180 | 15 → 16 | 14 → 15 | 12 → 15 |
| 5 | 270 | 15 → 15 | 14 → 14 | 13 → 14 |
| 10 | 0 | 7 → 10 | 4 → 5 | 3 → 3 |
| 10 | 90 | 8 → 11 | 3 → 7 | 3 → 5 |
| 10 | 180 | 8 → 11 | 3 → 3 | 3 → 2 |
| 10 | 270 | 8 → 9 | 4 → 6 | 3 → 6 |
| 15 | 0 | 2 → 1 | 0 → 0 | 0 → 0 |
| 15 | 90 | 2 → 4 | 1 → 1 | 0 → 1 |
| 15 | 180 | 2 → 3 | 0 → 1 | 0 → 0 |
| 15 | 270 | 3 → 4 | 1 → 3 | 0 → 3 |

Jede Posegruppe hat16 Starts. Alle Zahlen gelten nur für die durchφ vorgeschriebene seed-relative F-Pose; andere exakte Orientierungen wären Fehlschläge. Sämtliche übrigen Kennzahlen jeσ undφ stehen in `final_summary.tsv` und `Validierung.tsv`. Kleine Posegruppen und ein einzelner Trainingslauf erlauben keine allgemeine Replikationsrate oder Aussage über Orientierungsasymmetrien.

## Audit, Aufwand und Grenzen

Quellhash und unveränderte B-Regel bestanden. Alle Winkel waren im Audit über128 und im finalen Test über256 Schritte bitgenau konstant. Der Loss bei128 hat einen ununterbrochenen Pfad zum anfänglichen h (Gradientennorm1.16533e-05); h-Ausgangszeilen-Gradient0.00531198, Winkelausgangszeile exakt null. Keine Zielwinkel im F, Winkelregularisierung oder zusätzliche Kopplung. C4-/Torusmaskenprüfung und Warmup-Reset bestanden.

Drei verworfene Dry-Updates: 0.231s, 0.07715s/Update, Peak397.5MiB. Aktive Grenzen0,5s/Update und9216MiB wurden eingehalten. Audit einschließlich Dry/Setup:2.406s.400 reguläre Update-Walltime:30.938s. Beide Trainingsprozesse einschließlich Setup/Validierung/Ausgabe zusammen:36.624s. Finaler einmaliger Test:3.532s für512 Trajektorien bis256. Validierung:480 Trajektorien bis128, in den Prozesszeiten enthalten. Alles seriell auf zugewiesener GPU1; Walltime, keine reinen CUDA-Kernelzeiten.

Trainingsmischung PhaseI σ0°/5°/10°: [397, 827, 376] von1600. PhaseII: [319, 630, 651] von1600. Insgesamt400 neue Updates mit frischem Adam zu Beginn, Endzähler400 (keine Übernahme des100er-Task17-Adamzählers). Alle Posen pro Phase exakt400 Beispiele, insgesamt800 jeφ. Separate Seeds und vollständige Wiederaufnahmezustände stehen in README und Checkpoints.

Quelle Task17 Update100 SHA-256 `40a9062d3285f9185dd3f5dd14fb090dd493eba7a13d90efb67a94ff40564554`. Gewähltes `best.pt` nach400 neuen Task18-Updates SHA-256 `abafe5c199996f5a7d5566732eb3d957cfc3d49827c76a34e13808df8722acb7`. Checkpoint-/Provenienzhashes, Optimizerzähler und Lernrate, eingefrorene unbenutzte Ausgangszeile, Auswahlregel und individuelle gepaarte Erfolgszahlen wurden CPU-seitig nachgerechnet. Ergebnis:`verification.json`; sämtliche Ein-/Ausgabedateien werden zusätzlich durch `manifest.sha256` gesichert. Ältere Aufgabenordner bleiben unverändert.

Die Fortsetzung verbessert bei5° die beobachtete strenge Erhaltung und trägt hier bis zum unbeaufsichtigten256er-Horizont. Das ist ein begrenzter positiver Befund für diese Startverteilung. Bei10°/15° gehen nach128 weiterhin Formen verloren; dort ist die Lösung trotz besserer Mittelwerte nur eingeschränkt robust. Ein einzelner gelernter Ausgangspunkt, ein Fine-Tuning-Lauf und64 gepaarte Starts jeσ belegen keine allgemeine Erfolgswahrscheinlichkeit. Es wurde kein separater Trainingsarm ohne Curriculum ergänzt; ein isolierter kausaler Beitrag des Curriculumwechsels ist daher nicht bestimmt.

**Nach400 Updates und genau einem gepaarten256er-Test wurde vollständig gestoppt.** Kein Neutraining, keine weiteren Replikate/Parameterreihen, keine Nachauswahl oder Optimierung auf256, keine512er-/4096er-Tests. Das ursprüngliche Task11-B-Modell wurde nur archiviert und als optionale dritte Testvariante ausgelassen. Keine vollständigen16D-/Spektralanalysen oder Vollgittertrajektorien.

![Validierung,128er-Erhaltung und256er-Extrapolation](paired_continuation.png)
