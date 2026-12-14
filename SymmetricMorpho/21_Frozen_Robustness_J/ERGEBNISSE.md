# Task21: Frozen-Polarity-Morphogenese des J

**Ja: In diesen zwei kontrollierten Neutrainings gelingt J mindestens ähnlich stabil wie F.** Bei 0° und 5° bleiben in beiden Läufen jeweils 64/64 Starts nach früher Formation ohne einen einzigen Fehler bis t=256 erhalten. Bei 10° sind es jeweils 63/64 (98,4%); F erreichte unter denselben Testfeldern 59/64 und 45/64. Bei 15° sinkt die J-Erhaltung auf 40/64 und 48/64 (F: 37/64 und 32/64). Dies ist ein Befund für zwei gepaarte Initialisierungen, keine allgemeine Überlegenheit des J.

Zwei vollständige Neutrainingsläufe auf der ursprünglichen21-Zellen-J-Maske, analog zum F-Versuch Task20. Modell, eingefrorene Winkel, Initialisierung, Datenstreams, Loss, Optimizer, Budget und Auswahlregel bleiben gleich. Ausschließlich die Zielglyphe wechselt. Die folgenden Zahlen stammen aus genau einem, erst nach Checkpointwahl ausgeführten J-Test bis256.

| J-Lauf | Gewählte neue Updates | Reguläre Updates insgesamt | 0°-Validierung zieltauglich | Bevorzugt nach Validierung |
|---|---|---|---|---|
| R1 | 2000 | 4000 | ja | ja |
| R2 | 3000 | 4000 | ja | nein |

## J auf neuen, im J-Training nicht verwendeten Starts

Je64 Starts proσ und Modell,16 je vorgegebenerφ-Pose. Erhaltung verlangt erste pixelgenaue J-Formation≤48 und danach in jedem Schritt null Fehlerpixel. Endexaktheit oder spätere Erholung ersetzen dieses Kriterium nicht. Die128er-Kennzahlen sind Präfixe derselben256er-Trajektorien.

| J-Lauf | σ (SD) | Formation≤48 /64 | Durchgehend128 /64 | Durchgehend256 /64 | Bedingt256 |
|---|---|---|---|---|---|
| R1 | 0° | 64 | 64 | 64 | 64/64 |
| R1 | 5° | 64 | 64 | 64 | 64/64 |
| R1 | 10° | 64 | 64 | 63 | 63/64 |
| R1 | 15° | 49 | 45 | 40 | 40/49 |
| R2 | 0° | 64 | 64 | 64 | 64/64 |
| R2 | 5° | 64 | 64 | 64 | 64/64 |
| R2 | 10° | 64 | 64 | 63 | 63/64 |
| R2 | 15° | 54 | 52 | 48 | 48/54 |

Die Primärquoten haben immer Nenner64. Der bedingte Nenner ist separat die Zahl früh gebildeter J.15° war keine Trainingsstufe; alleσ sind Standardabweichungen, keine maximalen Abweichungen.

### Jede der vier vorgegebenen Orientierungen

| J-Lauf | σ | φ0°:128→256 | φ90°:128→256 | φ180°:128→256 | φ270°:128→256 |
|---|---|---|---|---|---|
| R1 | 0 | 16→16 | 16→16 | 16→16 | 16→16 |
| R1 | 5 | 16→16 | 16→16 | 16→16 | 16→16 |
| R1 | 10 | 16→16 | 16→16 | 16→15 | 16→16 |
| R1 | 15 | 11→11 | 11→8 | 9→8 | 14→13 |
| R2 | 0 | 16→16 | 16→16 | 16→16 | 16→16 |
| R2 | 5 | 16→16 | 16→16 | 16→16 | 16→16 |
| R2 | 10 | 16→16 | 16→15 | 16→16 | 16→16 |
| R2 | 15 | 14→13 | 14→12 | 10→10 | 14→13 |

Jede Zahl in einer Posezelle hat Nenner16. Es wird ausschließlich die durchφ vorgegebene seedrelative Orientierung bewertet. Keine Best-of-four-Auswahl und keine nachträgliche Posekorrektur. Sämtliche Bildungs-, Endfehler-/IoU- und Ereigniskennzahlen jeφ stehen in `final_summary.tsv`.

## Kontrollierter Vergleich mit F aus Task20

F/J sind nach Initialisierung und Zufallsfeldern gepaart: Die J-Netze wurden vollständig neu mit denselben Konstruktor-Seeds wie F erzeugt; keine gelernten F-Gewichte geladen. R1 und R2 sind innerhalb jedes Buchstabenversuchs unabhängige Initialisierungen/Datenstreams. Zwischen F und J ändern sich ausschließlich die Zielmasken; ihre jeweiligen Checkpoints werden nach derselben Validierungsregel gewählt und können unterschiedliche Updates haben.

Die archivierten F-Ergebnisse beziehen sich auf exakt dieselben h-/Seed-/φ-/z-Testfelder. Deren Hashgleichheit wurde überprüft. Es wird kein F-Netz gegen eine J-Zielmaske getestet oder als J-Kontrolle ausgegeben. F-Erfolg bedeutet korrektes F, J-Erfolg korrektes J im jeweils vorgeschriebenen Ziel.

| Paar | σ | F bis128 /64 | J bis128 /64 | F bis256 /64 | J bis256 /64 | J−F bis256 |
|---|---|---|---|---|---|---|
| R1 | 0 | 64 | 64 | 64 | 64 | 0 |
| R1 | 5 | 64 | 64 | 64 | 64 | 0 |
| R1 | 10 | 61 | 64 | 59 | 63 | 4 |
| R1 | 15 | 39 | 45 | 37 | 40 | 3 |
| R2 | 0 | 64 | 64 | 64 | 64 | 0 |
| R2 | 5 | 64 | 64 | 58 | 64 | 6 |
| R2 | 10 | 63 | 64 | 45 | 63 | 18 |
| R2 | 15 | 48 | 52 | 32 | 48 | 16 |

| Paar | σ | bis t | Beide korrekt | Nur F | Nur J | Keines | J−F |
|---|---|---|---|---|---|---|---|
| R1 | 0 | 128 | 64 | 0 | 0 | 0 | 0 |
| R1 | 0 | 256 | 64 | 0 | 0 | 0 | 0 |
| R1 | 5 | 128 | 64 | 0 | 0 | 0 | 0 |
| R1 | 5 | 256 | 64 | 0 | 0 | 0 | 0 |
| R1 | 10 | 128 | 61 | 0 | 3 | 0 | 3 |
| R1 | 10 | 256 | 58 | 1 | 5 | 0 | 4 |
| R1 | 15 | 128 | 28 | 11 | 17 | 8 | 6 |
| R1 | 15 | 256 | 24 | 13 | 16 | 11 | 3 |
| R2 | 0 | 128 | 64 | 0 | 0 | 0 | 0 |
| R2 | 0 | 256 | 64 | 0 | 0 | 0 | 0 |
| R2 | 5 | 128 | 64 | 0 | 0 | 0 | 0 |
| R2 | 5 | 256 | 58 | 0 | 6 | 0 | 6 |
| R2 | 10 | 128 | 63 | 0 | 1 | 0 | 1 |
| R2 | 10 | 256 | 45 | 0 | 18 | 1 | 18 |
| R2 | 15 | 128 | 41 | 7 | 11 | 5 | 4 |
| R2 | 15 | 256 | 25 | 7 | 23 | 9 | 16 |

Die beiden Buchstaben haben20 bzw.21 Zielzellen. Foregroundgewicht4 und globale Lossnormalisierung bleiben unverändert. Dieser kontrollierte Vergleich beschreibt diese zwei Initialisierungen; er beweist keine allgemeine Rangfolge der Schwierigkeit von F und J.

## Verluste nach dem beaufsichtigten Horizont128

| J-Lauf | σ | Bis128 erhalten | Erstverlust129–256 | Bis256 erhalten |
|---|---|---|---|---|
| R1 | 0 | 64 | 0 | 64 |
| R1 | 5 | 64 | 0 | 64 |
| R1 | 10 | 64 | 1 | 63 |
| R1 | 15 | 45 | 5 | 40 |
| R2 | 0 | 64 | 0 | 64 |
| R2 | 5 | 64 | 0 | 64 |
| R2 | 10 | 64 | 1 | 63 |
| R2 | 15 | 52 | 4 | 48 |

`late_losses.tsv` enthält die11 solchen individuellen Verluste. Wenn ein J erst nach128 ausfällt, ist das begrenzte zeitliche Extrapolation und wird nicht als stabiler256er-Erfolg umgedeutet. Gute Soft-IoU allein ist kein Robustheitsnachweis.

| J-Lauf | σ | t | Endexakt /64 | Fehlpixel Mittel / Max | Soft-IoU Mittel | Ausfälle seit erster Bildung | Erholt |
|---|---|---|---|---|---|---|---|
| R1 | 0 | 128 | 64 | 0 / 0 | 0.998930 | 0 | 0 |
| R1 | 0 | 256 | 64 | 0 / 0 | 0.998919 | 0 | 0 |
| R1 | 5 | 128 | 64 | 0 / 0 | 0.998911 | 0 | 0 |
| R1 | 5 | 256 | 64 | 0 / 0 | 0.998873 | 0 | 0 |
| R1 | 10 | 128 | 64 | 0 / 0 | 0.998826 | 0 | 0 |
| R1 | 10 | 256 | 63 | 0.015625 / 1 | 0.998095 | 1 | 0 |
| R1 | 15 | 128 | 53 | 0.34375 / 5 | 0.983069 | 4 | 2 |
| R1 | 15 | 256 | 47 | 0.640625 / 6 | 0.970851 | 9 | 2 |
| R2 | 0 | 128 | 64 | 0 / 0 | 0.999332 | 0 | 0 |
| R2 | 0 | 256 | 64 | 0 / 0 | 0.999290 | 0 | 0 |
| R2 | 5 | 128 | 64 | 0 / 0 | 0.999307 | 0 | 0 |
| R2 | 5 | 256 | 64 | 0 / 0 | 0.999219 | 0 | 0 |
| R2 | 10 | 128 | 64 | 0 / 0 | 0.999099 | 0 | 0 |
| R2 | 10 | 256 | 63 | 0.0625 / 4 | 0.996312 | 1 | 0 |
| R2 | 15 | 128 | 58 | 0.140625 / 2 | 0.992004 | 3 | 0 |
| R2 | 15 | 256 | 54 | 0.28125 / 6 | 0.985420 | 7 | 1 |

Erste exakte Formation, erste Abweichung und erste Erholung je Start stehen in `test_organisms.tsv`, Mediane und alleσ-/φ-Aggregate in `final_summary.tsv`. Nicht beobachtete Einzelereignisse sind−1. Ausfälle/Erholung können auch erst nach48 gebildete Formen betreffen und lassen sich deshalb nicht einfach von der frühen Bildung abziehen.

## Training, Gates und Auswahl ohne Testdaten

| J-Lauf | Ressourcen-Gate erfüllt bei Updates≤2000 | Ende | Gewählt bei |
|---|---|---|---|
| R1 | 500, 1000, 1500, 2000 | 4000 | 2000 |
| R2 | 500, 1000, 1500, 2000 | 4000 | 3000 |

Das Task20-Gate verlangt beim selben Checkpoint≥8/32 frühe0°-J und≥1/32 frühe5°-J. Es ist eine Ressourcenschwelle, kein wissenschaftlicher Erfolg. Die einmalige Fortsetzung lädt die jeweiligen2000er-Endgewichte mit Adam/RNG, niemals retrospektive Bestgewichte.

| J-Lauf | Update | Mean Loss letzte500 | 0° Bildung / erhalten | 5° Bildung / erhalten | 10° Bildung / erhalten | Zieltauglich |
|---|---|---|---|---|---|---|
| R1 | 0 | — | 0 / 0 | 0 / 0 | 0 / 0 | nein |
| R1 | 500 | 0.0998132 | 32 / 31 | 32 / 29 | 28 / 19 | nein |
| R1 | 1000 | 0.00205989 | 32 / 32 | 32 / 31 | 28 / 24 | ja |
| R1 | 1500 | 0.00109108 | 32 / 32 | 32 / 32 | 31 / 30 | ja |
| R1 | 2000 | 0.00069697 | 32 / 32 | 32 / 32 | 32 / 32 | ja |
| R1 | 2500 | 0.000657286 | 32 / 32 | 32 / 32 | 32 / 32 | ja |
| R1 | 3000 | 0.000349089 | 32 / 27 | 32 / 26 | 28 / 20 | nein |
| R1 | 3500 | 0.000592871 | 32 / 32 | 32 / 32 | 32 / 32 | ja |
| R1 | 4000 | 0.000844866 | 32 / 32 | 32 / 32 | 32 / 32 | ja |
| R2 | 0 | — | 0 / 0 | 0 / 0 | 0 / 0 | nein |
| R2 | 500 | 0.0861402 | 32 / 32 | 32 / 32 | 28 / 27 | ja |
| R2 | 1000 | 0.00126266 | 32 / 32 | 32 / 32 | 32 / 31 | ja |
| R2 | 1500 | 0.00106435 | 32 / 32 | 32 / 32 | 31 / 30 | ja |
| R2 | 2000 | 0.000797774 | 32 / 32 | 32 / 31 | 31 / 27 | ja |
| R2 | 2500 | 0.00129446 | 32 / 32 | 32 / 32 | 31 / 17 | ja |
| R2 | 3000 | 0.000266522 | 32 / 32 | 32 / 32 | 32 / 32 | ja |
| R2 | 3500 | 3.58275e-05 | 32 / 32 | 32 / 32 | 32 / 32 | ja |
| R2 | 4000 | 1.67784e-05 | 32 / 32 | 32 / 32 | 32 / 32 | ja |

Jeσ32 feste, für beide J-Läufe identische Validierungsstarts, acht jeφ, bis128. Zieltauglich ist ein Checkpoint nur mit0°32/32 durchgehender Erhaltung. Rangfolge darunter:10°-Erhaltung,5°-Erhaltung,10°-Frühbildung,5°-Frühbildung, frühere Updates, R1 vor R2. Falls kein solcher Punkt vorliegt, deklarierter Fallback nach0°-Erhaltung,0°-Frühbildung,10°-/5°-Erhaltung und früheren Updates.

Auswahl und Hashes beider J-Bestcheckpoints stehen vor dem Test in `selection.json`; bevorzugter Lauf laut Validierung:R1. Diese Präferenz wird nach den Testwerten nicht verändert. Die gemeinsame32er-Kohorte wird nicht als128 unabhängige Validierungsstarts ausgegeben.

## Audit, Herkunft und Aufwand

Die ursprüngliche J-Maske umfasst21 Zellen, davon acht im oberen Balken. Alle576 Seedorte, vier Posen und gemeinsame Vierteldrehungen einschließlich Torusrand geprüft. Modell, h-Zustand, eingefrorene Winkel und Loss sind unverändert. Die einzigen neuen Zielstrings stehen in `targets.py`; die ursprüngliche Maske aus Task10 und die alten Aufgabenordner bleiben unangetastet.

Zwei neue Konstruktorinitialisierungen mit Gewichtsseeds205700 und206700; Hashes stimmen wie beabsichtigt mit den ungeübten Task20-Initialisierungen überein und unterscheiden sich zwischen R1/R2. Keine gelernten F-Gewichte. Der128er-Loss ist bis zum initialen h verbunden (Gradientennorm0.0121677); h-Ausgangszeilen-Gradient1.33196, unbenutzte Winkelzeile exakt null. Alle576 Winkel blieben im finalen Test nach jedem Schritt bitgenau konstant.

Drei verworfene Dry-Updates:0.233s, 0.07754s/Update, allocated Peak402.5MiB. Grenzen0,25s/Update und2048MiB eingehalten. Audit samt Setup:2.498s. Reguläre Updates insgesamt8000, Update-Walltime637.919s; gesamte Trainingsprozesse einschließlich Setup/Validierung/Ausgabe650.779s. Einmaliger finaler Test:3.323s für512 Trajektorien. Alles seriell auf zugewiesener GPU1; keine reinen Kernelzeiten behauptet.

| J-Lauf | Reguläre Updates | Update-Walltime s | σ0°/5°/10° tatsächlich | Poseanzahlen |
|---|---|---|---|---|
| R1 | 4000 | 318.423 | [8007, 15964, 8029] | [8000, 8000, 8000, 8000] |
| R2 | 4000 | 319.496 | [7934, 16068, 7998] | [8000, 8000, 8000, 8000] |

LR0,001, Batch8, Clip1, Mischung25%/50%/25%, Vordergrundgewicht4 und volles BPTT bis128 bleiben während sämtlicher Updates unverändert. Frühzeiten32,36,40,44,48 und Spätzeiten64,80,96,112,128 jeweils separat mit0,5 gewichtet. Keine Detaches, Winkel-Losses, Zielorientierungen im J, Koordinateneingänge oder Best-of-four-Auswahl.

R1-Trainingsdaten205720, R2-Daten206720; Pose jeweils+2000000,z+2,Mischung+3. Gemeinsame Validierung205730, Test205740, von J-Training und J-Validierung getrennt. Alle funktionell verwendeten Streams sowie globale CPU-/CUDA-/Python-/portable NumPy-Zustände sind gespeichert. Vollständige Resume-/Checkpointhashes und initiale Hashes liegen in den Laufordnern. CPU-Konsistenzprüfung prüft Adam-Schritte/LR, Initialisierung, Winkelausgangszeile, gepaarte F/J-Eingaben und die individuellen Erfolgszahlen. `verification.json` und `manifest.sha256` sichern den Befund ohne zusätzliche Simulationen.

## Einordnung

- **R1:** J-Erhaltung bis256 bei0°/5°/10°/15°:64/64,64/64,63/64,40/64. Gewählt bei Update2000; Validierungs-Zieltauglichkeit=ja.
- **R2:** J-Erhaltung bis256 bei0°/5°/10°/15°:64/64,64/64,63/64,48/64. Gewählt bei Update3000; Validierungs-Zieltauglichkeit=ja.

Bei 10° sind alle 64 Starts beider J-Läufe bis t=128 durchgehend korrekt. R1 verliert einen davon bei t=255 (am Ende ein Fehlerpixel), R2 einen bei t=192 (am Ende vier Fehlerpixel). Bei 0° und 5° sind alle vier Orientierungen jeweils mit 16/16 Starts erfolgreich. Bei 10° betrifft der einzelne Ausfall jeweils nur eine der vier Posegruppen; die anderen Gruppen bleiben vollständig erfolgreich. Frühe Formbildung allein und ein perfekter 32er-Validierungssatz sind keine Garantie für unabhängige Starts oder spätere Zeitpunkte. Die kleinen 16er-Gruppen erlauben keine belastbare allgemeine Orientierungsrangfolge.

Es handelt sich um zwei unabhängige J-Initialisierungen, die für den Buchstabenvergleich mit den entsprechenden F-Initialisierungen gekoppelt sind. Die beiden J-Modelle teilen dieselben Testfelder; ihre Quoten werden nicht zu128 unabhängigen Starts zusammengelegt. Unterschiedliche Trainingsverläufe oder Endquoten belegen ohne weitere Analyse keinen speziellen Mechanismus oder prinzipielle Unmöglichkeit statischer J-Polarität. Zeitliche Extrapolation wurde nur bis256 geprüft, nicht bis4096 oder bei Regeneration.

**Nach beiden festgelegten Budgets und einem J-Finaltest vollständig gestoppt.** Keine dritte Initialisierung, Wiederholung, Hyperparametersuche oder automatische Zusatzaufgabe. Es wurde kein weiterer F-Test gerechnet; die archivierten F-Ergebnisse bleiben unverändert.

![J-Validierung und Erhaltung](J_robustness.png)
