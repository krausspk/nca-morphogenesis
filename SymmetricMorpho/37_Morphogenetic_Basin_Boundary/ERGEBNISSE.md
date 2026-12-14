# Task37 — Schnitt durch morphogenetische Einzugsbereiche

**Kein direkt benachbartes W/F₀-Paar im groben Scan.** Zwischen den bekannten Fixpunkt-Rückkehrern liegt ein Bereich anderer stationärer Kandidaten. Der nächste bestätigte W/F₀-Vergleich hat deshalb einen endlichen Abstand; diese Rechnung liefert **keinen Nachweis zweier beliebig naher Starts mit W- und F₀-Endzustand**.

## 1. Beobachtung und unverändertes System

**epistemic_status: observation**

Unverändertes Task20 F-R1, SteerableNCA B, Update2500, Checkpoint SHA-256 `09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`. Exakt gespeicherte Task35-W-/F₀-Roots, θ=0, 24×24-Torus, 16 Komponenten, float64. Keine Seeds, kein Rauschen, kein Clipping, keine neuen Gewichte. Alle Berechnungen mit der originalen deterministischen Schrittregel; NumPy ausschließlich unabhängiger Gegencheck des ausgewählten Vergleichs. Koordinaten und Zielmaske sind unverändert.

H(α)=(1−α)W+αF₀. 101 gleichmäßig verteilte Starts; Abbruch ausschließlich nach32 aufeinanderfolgenden Updates mit RMS≤10⁻¹⁰ UND maximaler Komponentenabweichung≤10⁻⁸ zu einem ursprünglichen Root. Nicht erfüllte Fälle laufen über4096 bis10000; stationäre Zwischenmuster werden nicht vorzeitig abgebrochen. Jeder Skalar und jede vollständige gepackte576-Pixelmaske ist zu jedem tatsächlichen Zeitpunkt archiviert.

| Grobe Klassifikation | Anzahl |
|---|---:|
| W | 40 |
| F0 | 36 |
| shifted_F_candidate | 0 |
| other_stationary_candidate | 25 |
| unresolved | 0 |

Alle insgesamt **115** Starts einschließlich begrenzter Verfeinerung: `{'W': 41, 'other_stationary_candidate': 35, 'F0': 39}`. Die vollständigen Klassifikationen und individuellen Horizonte stehen unten und in `alpha_scan.tsv`, `refinement.tsv` sowie `all_runs.json`. Der Interpolations-Gegencheck ergibt maximalen Fehler 0. Beide Endpunkte sind exakt die gespeicherten Arrays und bleiben nahe ihren jeweiligen Roots; Messwerte in `summary.json` und `verification.json`.

Die Kategorie „other_stationary_candidate“ verlangt für die letzten32 Zustände RMS-Schrittweite≤10⁻¹⁰ UND maximale Schrittkomponente≤10⁻⁸. Alle576 Verschiebungen des F₀ werden für stationäre Nicht-Rückkehrer explizit mikroskopisch gegen die gespeicherten letzten32 Zustände geprüft. Ein anderes stationäres Muster ist damit weder ein verschobenes F₀ noch ein nachgewiesen stabiler zusätzlicher Attraktor. Es wurden keine Stabilitätstests dieser Kandidaten gestartet.

Die 25 groben Zwischenfälle besitzen 9 verschiedene endgültige Binärmasken. Die Maske ist somit selbst innerhalb dieser Sammelkategorie heterogen. `stationary_candidates.tsv` dokumentiert Rest, Rootabstände und vollständige Maskenfehler; Arrays enthalten sämtliche tatsächlichen Endzustände und letzten32 Zustände. Konstante Masken erzeugen bei der Periodensuche alle passenden Perioden; dies ist kein Nachweis einer Zustandsoszillation.

![Alle groben Zwischenmuster](paper_figures/Supplement_stationary_candidates.png)

## 2. Übergänge und ausgewählter Vergleich

**epistemic_status: observation**

- secondary: α=0.390078125 (W, t=659) bis α=0.39015624999999998 (other_stationary_candidate, t=10000); Breite 7.8125e-05; Stopp `target_width`. Dies ist eine Grenze numerischer Ergebniskategorien, keine vollständig rekonstruierte Basin-Grenze.
- secondary: α=0.64335937500000007 (other_stationary_candidate, t=10000) bis α=0.64343750000000011 (F0, t=1722); Breite 7.8125e-05; Stopp `target_width`. Dies ist eine Grenze numerischer Ergebniskategorien, keine vollständig rekonstruierte Basin-Grenze.

Das vorgeschriebene primäre W/F₀-Intervall existiert nicht unter direkt benachbarten groben Starts. Deshalb wurde das nächstgelegene aufgelöste W/F₀-Paar gewählt; dazwischen liegen andere Ergebnisse. Es wurde keine W/F₀-Bisektion durch diesen Zwischenbereich erzwungen.

Für beide Abbildungsvarianten exakt dasselbe Paar: **α₁=0.390078125 (W)**, **α₂=0.64343750000000011 (F0)**. Δα=0.25335937500000011; tatsächliche initiale Komponenten-RMS-Separation **0.245048446241**, gegenüber RMS(F₀−W)=0.967197074279. Die Erwartung Δα·RMS(F₀−W)=0.245048446241 stimmt bis 0 absolut überein.

Initiale Masken: **19 von576 Pixeln verschieden**. Maximale initiale Logitdifferenz 7.24276705988. Erste unterschiedliche Masken t=0; erstes Überschreiten von max(10×Anfangs-RMS,10⁻⁸): None. `None` bedeutet im tatsächlichen Fenster nicht beobachtet; kein fehlender Messwert wird als Übergang ergänzt. Die einzelnen Anfangsabstände und Anfangsmargen stehen in `all_runs.json`.

Gemeinsamer Figurhorizont **1722** Updates; beide exakten Starts werden ohne frühen Stopp bis dorthin fortgeschrieben. Momentbilder t=0, 1, 2, 6, 179, 861, 1722. Die ursprünglich vorab geplante gleichmäßige Bildauswahl wird unverändert in `figure_data_original_spacing.npz` erhalten. Für die Manuskriptkandidaten wurde ausschließlich die Darstellung nachträglich um deterministische Maskenereignisse verbessert: erste beliebige Maskenänderung, erster Zeitpunkt maximaler Schwarzpixelzahl der W-Trajektorie, erste persistente korrekte Masken beider Trajektorien, t0, halber und gemeinsamer Endhorizont, jeweils dedupliziert. `figure_selection_revision.json` dokumentiert diese posthoc-Darstellungsentscheidung. Keine wissenschaftliche Auswahl, Klassifikation oder Trajektorie wurde verändert. Ursprüngliche Auswahl: t0, letztes Bild vor erster Maskendivergenz soweit vorhanden, erste Divergenz, Zwischenzeit zum gemeinsamen Ende und gemeinsames Ende; bis zu sieben eindeutige Zeiten mit gleichmäßig verteilten Zeiten ergänzt. Wenn die Masken schon bei t0 verschieden sind, gibt es kein vorgetäuschtes gemeinsames Anfangsbild oder langes gemeinsames Phänotypstadium. Keine Kurve wird über tatsächlich simulierte Zeiten verlängert.

## 3. Numerische Robustheit und Sensitivität

**epistemic_status: observation**

Unabhängige Wiederholung aus gespeicherten exakten Starts: Original-Torch-float64 und die unabhängig geprüfte NumPy-Regel aus Task35. 1 Paarversuch(e); ursprüngliche, wiederholte und NumPy-Endklassifikationen: ['W', 'F0'], ['W', 'F0'], ['W', 'F0']. Maximaler NumPy-/Torch-Checkpoint-RMS-Unterschied 1.12663e-13; maximaler skalarer Unterschied 1.722e-11; vollständige Masken bitgleich=True. Ein präzisionsempfindliches enges Paar wurde nicht versteckt: alle Versuche werden in `robustness_attempts.json` und NPZ erhalten. Float32 wurde nicht benötigt.

Lockerere Kriterien10⁻⁹/10⁻⁷ und strengere10⁻¹¹/10⁻⁹ werden am gleichen32er-Endfenster ausgewertet. 78 frühe Root-Rückkehrer erfüllen dort die strengere Bedingung noch nicht. Das ist eine Sensitivität des Abbruchzeitpunkts, kein umetikettiertes Basin-Ergebnis. Vollständige Listen pro Fall in JSON; es werden für diese Sensitivität keine zusätzlichen Läufe erzeugt.

## 4. Kandidatenabbildungen und Empfehlung

Beide Layouts verwenden **identische Daten**, identische Zeitpunkte, Koordinaten, Binärfarbskala und den gemeinsamen realen Horizont. 180mm Breite; PDF/SVG mit Vektortext und -linien, PNG360dpi. Binärmasken ausschließlich schwarz/weiß. Blau kennzeichnet W, Orange F₀, zusätzliche Kandidaten und offene Ergebnisse erhalten separate Symbole/Farben. Nur tatsächlich gemessene α-Punkte werden gezeigt, keine erfundene gefüllte Basinlandschaft. Logarithmische RMS-Kurven werden bei10⁻¹³ für die Darstellung abgeschnitten und entsprechend beschriftet.

- **A — Storyboard zuerst:** Die zwei Maskenreihen stehen im Mittelpunkt, darunter beide Rootabstände. [PDF](paper_figures/Fig_basin_boundary_A.pdf), [SVG](paper_figures/Fig_basin_boundary_A.svg), [PNG](paper_figures/Fig_basin_boundary_A.png).
- **B — Quantitativer Vergleich zuerst:** Scan und Rootabstände dominieren die obere Hälfte; darunter stehen die gleichen Maskenreihen. [PDF](paper_figures/Fig_basin_boundary_B.pdf), [SVG](paper_figures/Fig_basin_boundary_B.svg), [PNG](paper_figures/Fig_basin_boundary_B.png).

**Empfehlung: B quantitative-first; intermediate stationary outcomes prevent a tiny W/F0 boundary claim**. Der tatsächlich beobachtete Zwischenbereich muss sichtbar bleiben. Die Daten rechtfertigen keine dramatische Abbildung einer winzigen W/F₀-Anfangsdifferenz; die transparentere quantitative Version ist für dieses Ergebnis informativer. Englische druckfertige Bildunterschriften: `paper_figures/captions.md`.

## 5. Audit, technische Ereignisse und Grenzen

**epistemic_status: observation**

Unabhängiger Audit: bestanden=True; 1053 unveränderte frühere Manifest-Dateieinträge. Geprüft werden Originalcheckpoint/Rootresiduen, jeder Start und Interpolationsendpunkt, alle tatsächlichen Horizonte, sämtliche Maskenfehler/Maskenwechsel, die ersten erfüllten32er-Fenster, strengere/lockerere Kriterien, erste Original-/NumPy-Schritte, exakte Wiederholungsstarts und die Verbindung der Figurarrays mit Replay-Checkpoints. Abschließende Lieferprüfung und SHA-256-Manifest ergänzen diese Kontrollen.

Beim ersten Vorbereitungslauf führte die Auflösung des Projekt-Symlinks zum privaten Daten-Elternordner. Weil dort auch Task35 liegt, wurde dieser fälschlich als vollständiger Projektroot erkannt; der Checkpointpfad fehlte und die Vorprüfung brach ab, bevor Plan oder Simulation erstellt wurden. Die Root-Erkennung prüft nun das Vorhandensein von Task20. Danach wurden Plan und Provenienz vor allen neuen Ergebnissen eingefroren. Kein wissenschaftlicher Lauf wurde verworfen oder ersetzt. Dokumentation: `technical_events.json`.

Die gesamte Serveraufgabe liegt auf `/data/claus/private/SymmetricMorpho/37_Morphogenetic_Basin_Boundary`; im Projekt liegt ausschließlich der Verzeichnislink. Speicher-/Inodereserve wird vor Archivschreibvorgängen geprüft. Dateien alter Aufgaben sowie das Manuskript und dessen Abbildungen bleiben unverändert.

**epistemic_status: inference**

Der untersuchte eindimensionale Schnitt ist auf der gemessenen Skala nicht durch eine einzige direkt benachbarte W/F₀-Trennung beschrieben. Die Zwischenkandidaten unterscheiden sich phänotypisch von beiden ursprünglichen Roots. Diese Beobachtung erfordert eine vorsichtigere Darstellung der Koexistenz als ein einfaches Zwei-Basin-Bild.

**epistemic_status: uncertainty / speculation**

Stationarität entlang dieser Trajektorien beweist keine lokale Stabilität oder Robustheit dieser zusätzlichen Kandidaten. Unaufgelöste feinere Übergänge können zwischen Stichproben liegen. Die begrenzten Kategorienschwellen liefern keine globale Basin-Geometrie, kein Volumen, keine eindeutige glatte Separatrix, keinen instabilen Sattel und keinen kritischen Exponenten. Eine spätere Untersuchung zusätzlicher Fixpunkte wäre eine gesonderte Fragestellung und wird nicht automatisch begonnen.

## 6. English Results paragraph

Along the interpolation H(α)=(1−α)W+αF₀, 40 of 101 uniformly sampled starts returned to W and 36 returned to the original F₀ root under a 32-update microscopic criterion (component RMS≤10⁻¹⁰ and maximum component deviation≤10⁻⁸). The remaining 25 coarse starts produced other stationary candidates after 10,000 updates, with 9 distinct binary masks. Thus, no directly adjacent sampled W/F₀ bracket was available. The nearest confirmed W/F₀ comparison used α=0.390078125 and 0.6434375, separated by component RMS 0.245048; their initial masks differed at 19 pixels. Independent float64 Torch and NumPy replays reproduced both outcomes. These observations characterize a finite one-dimensional slice and do not establish a unique separatrix or stability of the additional stationary states.

## 7. Vollständige Laufübersicht

| ID | α (volle Präzision) | Kategorie | tatsächliches Ende t | Maskenfehler W/F₀ am Ende | RMS W/F₀ am Ende |
|---|---:|---|---:|---:|---:|
| c000 | 0 | W | 31 | 0/20 | 1.09605e-14/0.967197 |
| c001 | 0.01 | W | 374 | 0/20 | 2.29504e-11/0.967197 |
| c002 | 0.02 | W | 388 | 0/20 | 2.26903e-11/0.967197 |
| c003 | 0.029999999999999999 | W | 396 | 0/20 | 2.24642e-11/0.967197 |
| c004 | 0.040000000000000001 | W | 401 | 0/20 | 2.2954e-11/0.967197 |
| c005 | 0.050000000000000003 | W | 406 | 0/20 | 2.22951e-11/0.967197 |
| c006 | 0.059999999999999998 | W | 409 | 0/20 | 2.29519e-11/0.967197 |
| c007 | 0.070000000000000007 | W | 413 | 0/20 | 2.19728e-11/0.967197 |
| c008 | 0.080000000000000002 | W | 415 | 0/20 | 2.26958e-11/0.967197 |
| c009 | 0.089999999999999997 | W | 418 | 0/20 | 2.20448e-11/0.967197 |
| c010 | 0.10000000000000001 | W | 420 | 0/20 | 2.22201e-11/0.967197 |
| c011 | 0.11 | W | 422 | 0/20 | 2.21941e-11/0.967197 |
| c012 | 0.12 | W | 424 | 0/20 | 2.20155e-11/0.967197 |
| c013 | 0.13 | W | 425 | 0/20 | 2.27892e-11/0.967197 |
| c014 | 0.14000000000000001 | W | 427 | 0/20 | 2.23786e-11/0.967197 |
| c015 | 0.14999999999999999 | W | 429 | 0/20 | 2.18706e-11/0.967197 |
| c016 | 0.16 | W | 430 | 0/20 | 2.23347e-11/0.967197 |
| c017 | 0.17000000000000001 | W | 431 | 0/20 | 2.27671e-11/0.967197 |
| c018 | 0.17999999999999999 | W | 433 | 0/20 | 2.20833e-11/0.967197 |
| c019 | 0.19 | W | 434 | 0/20 | 2.24725e-11/0.967197 |
| c020 | 0.20000000000000001 | W | 436 | 0/20 | 2.18119e-11/0.967197 |
| c021 | 0.20999999999999999 | W | 437 | 0/20 | 2.22427e-11/0.967197 |
| c022 | 0.22 | W | 438 | 0/20 | 2.27478e-11/0.967197 |
| c023 | 0.23000000000000001 | W | 440 | 0/20 | 2.22837e-11/0.967197 |
| c024 | 0.23999999999999999 | W | 442 | 0/20 | 2.19131e-11/0.967197 |
| c025 | 0.25 | W | 443 | 0/20 | 2.27371e-11/0.967197 |
| c026 | 0.26000000000000001 | W | 445 | 0/20 | 2.26632e-11/0.967197 |
| c027 | 0.27000000000000002 | W | 447 | 0/20 | 2.27926e-11/0.967197 |
| c028 | 0.28000000000000003 | W | 449 | 0/20 | 2.31451e-11/0.967197 |
| c029 | 0.28999999999999998 | W | 452 | 0/20 | 2.25857e-11/0.967197 |
| c030 | 0.29999999999999999 | W | 454 | 0/20 | 2.32199e-11/0.967197 |
| c031 | 0.31 | W | 457 | 0/20 | 2.28996e-11/0.967197 |
| c032 | 0.32000000000000001 | W | 460 | 0/20 | 2.26747e-11/0.967197 |
| c033 | 0.33000000000000002 | W | 463 | 0/20 | 2.25673e-11/0.967197 |
| c034 | 0.34000000000000002 | W | 466 | 0/20 | 2.29018e-11/0.967197 |
| c035 | 0.35000000000000003 | W | 470 | 0/20 | 2.30091e-11/0.967197 |
| c036 | 0.35999999999999999 | W | 475 | 0/20 | 2.32792e-11/0.967197 |
| c037 | 0.37 | W | 483 | 0/20 | 2.26085e-11/0.967197 |
| c038 | 0.38 | W | 504 | 0/20 | 2.22289e-11/0.967197 |
| c039 | 0.39000000000000001 | W | 630 | 0/20 | 2.25536e-11/0.967197 |
| c040 | 0.40000000000000002 | other_stationary_candidate | 10000 | 7/17 | 0.544908/0.814343 |
| c041 | 0.41000000000000003 | other_stationary_candidate | 10000 | 8/16 | 0.596147/0.773997 |
| c042 | 0.41999999999999998 | other_stationary_candidate | 10000 | 8/16 | 0.596147/0.773997 |
| c043 | 0.42999999999999999 | other_stationary_candidate | 10000 | 8/16 | 0.596147/0.773997 |
| c044 | 0.44 | other_stationary_candidate | 10000 | 9/15 | 0.646016/0.736461 |
| c045 | 0.45000000000000001 | other_stationary_candidate | 10000 | 9/15 | 0.646016/0.736461 |
| c046 | 0.46000000000000002 | other_stationary_candidate | 10000 | 11/9 | 0.712516/0.609805 |
| c047 | 0.47000000000000003 | other_stationary_candidate | 10000 | 11/9 | 0.712516/0.609805 |
| c048 | 0.47999999999999998 | other_stationary_candidate | 10000 | 12/8 | 0.734063/0.58943 |
| c049 | 0.48999999999999999 | other_stationary_candidate | 10000 | 15/5 | 0.81308/0.465119 |
| c050 | 0.5 | other_stationary_candidate | 10000 | 16/4 | 0.85098/0.393223 |
| c051 | 0.51000000000000001 | other_stationary_candidate | 10000 | 16/4 | 0.85098/0.393223 |
| c052 | 0.52000000000000002 | other_stationary_candidate | 10000 | 16/4 | 0.85098/0.393223 |
| c053 | 0.53000000000000003 | other_stationary_candidate | 10000 | 16/4 | 0.85098/0.393223 |
| c054 | 0.54000000000000004 | other_stationary_candidate | 10000 | 16/4 | 0.85098/0.393223 |
| c055 | 0.55000000000000004 | other_stationary_candidate | 10000 | 16/4 | 0.85098/0.393223 |
| c056 | 0.56000000000000005 | other_stationary_candidate | 10000 | 16/4 | 0.85098/0.393223 |
| c057 | 0.57000000000000006 | other_stationary_candidate | 10000 | 16/4 | 0.851359/0.392993 |
| c058 | 0.57999999999999996 | other_stationary_candidate | 10000 | 18/2 | 0.919226/0.243432 |
| c059 | 0.58999999999999997 | other_stationary_candidate | 10000 | 18/2 | 0.919226/0.243432 |
| c060 | 0.59999999999999998 | other_stationary_candidate | 10000 | 19/1 | 0.934518/0.203493 |
| c061 | 0.60999999999999999 | other_stationary_candidate | 10000 | 19/1 | 0.934518/0.203493 |
| c062 | 0.62 | other_stationary_candidate | 10000 | 19/1 | 0.934518/0.203493 |
| c063 | 0.63 | other_stationary_candidate | 10000 | 19/1 | 0.934518/0.203493 |
| c064 | 0.64000000000000001 | other_stationary_candidate | 10000 | 19/1 | 0.934518/0.203493 |
| c065 | 0.65000000000000002 | F0 | 1672 | 20/0 | 0.967197/6.8566e-11 |
| c066 | 0.66000000000000003 | F0 | 1667 | 20/0 | 0.967197/6.85556e-11 |
| c067 | 0.67000000000000004 | F0 | 1659 | 20/0 | 0.967197/6.88941e-11 |
| c068 | 0.68000000000000005 | F0 | 1651 | 20/0 | 0.967197/6.89072e-11 |
| c069 | 0.69000000000000006 | F0 | 1644 | 20/0 | 0.967197/6.85218e-11 |
| c070 | 0.70000000000000007 | F0 | 1638 | 20/0 | 0.967197/6.81479e-11 |
| c071 | 0.70999999999999996 | F0 | 1631 | 20/0 | 0.967197/6.83519e-11 |
| c072 | 0.71999999999999997 | F0 | 1625 | 20/0 | 0.967197/6.77298e-11 |
| c073 | 0.72999999999999998 | F0 | 1619 | 20/0 | 0.967197/6.75808e-11 |
| c074 | 0.73999999999999999 | F0 | 1615 | 20/0 | 0.967197/6.66007e-11 |
| c075 | 0.75 | F0 | 1611 | 20/0 | 0.967197/6.69236e-11 |
| c076 | 0.76000000000000001 | F0 | 1609 | 20/0 | 0.967197/6.71956e-11 |
| c077 | 0.77000000000000002 | F0 | 1610 | 20/0 | 0.967197/6.66199e-11 |
| c078 | 0.78000000000000003 | F0 | 1611 | 20/0 | 0.967197/6.7569e-11 |
| c079 | 0.79000000000000004 | F0 | 1614 | 20/0 | 0.967197/6.7905e-11 |
| c080 | 0.80000000000000004 | F0 | 1618 | 20/0 | 0.967197/6.79511e-11 |
| c081 | 0.81000000000000005 | F0 | 1621 | 20/0 | 0.967197/6.8779e-11 |
| c082 | 0.82000000000000006 | F0 | 1625 | 20/0 | 0.967197/6.82963e-11 |
| c083 | 0.83000000000000007 | F0 | 1628 | 20/0 | 0.967197/6.86106e-11 |
| c084 | 0.83999999999999997 | F0 | 1631 | 20/0 | 0.967197/6.88409e-11 |
| c085 | 0.84999999999999998 | F0 | 1633 | 20/0 | 0.967197/6.96872e-11 |
| c086 | 0.85999999999999999 | F0 | 1636 | 20/0 | 0.967197/6.94194e-11 |
| c087 | 0.87 | F0 | 1638 | 20/0 | 0.967197/6.94514e-11 |
| c088 | 0.88 | F0 | 1639 | 20/0 | 0.967197/6.96343e-11 |
| c089 | 0.89000000000000001 | F0 | 1639 | 20/0 | 0.967197/6.98928e-11 |
| c090 | 0.90000000000000002 | F0 | 1638 | 20/0 | 0.967197/7.0114e-11 |
| c091 | 0.91000000000000003 | F0 | 1636 | 20/0 | 0.967197/7.01225e-11 |
| c092 | 0.92000000000000004 | F0 | 1632 | 20/0 | 0.967197/7.06065e-11 |
| c093 | 0.93000000000000005 | F0 | 1627 | 20/0 | 0.967197/7.05531e-11 |
| c094 | 0.94000000000000006 | F0 | 1620 | 20/0 | 0.967197/7.04014e-11 |
| c095 | 0.95000000000000007 | F0 | 1610 | 20/0 | 0.967197/7.04065e-11 |
| c096 | 0.95999999999999996 | F0 | 1596 | 20/0 | 0.967197/7.0629e-11 |
| c097 | 0.96999999999999997 | F0 | 1577 | 20/0 | 0.967197/7.01686e-11 |
| c098 | 0.97999999999999998 | F0 | 1547 | 20/0 | 0.967197/7.0473e-11 |
| c099 | 0.98999999999999999 | F0 | 1492 | 20/0 | 0.967197/7.06939e-11 |
| c100 | 1 | F0 | 31 | 20/0 | 0.967197/1.29349e-18 |
| x0_00 | 0.39500000000000002 | other_stationary_candidate | 10000 | 7/17 | 0.544908/0.814343 |
| x0_01 | 0.39250000000000002 | other_stationary_candidate | 10000 | 5/19 | 0.453266/0.87027 |
| x0_02 | 0.39124999999999999 | other_stationary_candidate | 10000 | 5/19 | 0.453266/0.87027 |
| x0_03 | 0.390625 | other_stationary_candidate | 10000 | 6/18 | 0.482243/0.871639 |
| x0_04 | 0.39031250000000001 | other_stationary_candidate | 10000 | 6/18 | 0.482243/0.871639 |
| x0_05 | 0.39015624999999998 | other_stationary_candidate | 10000 | 6/18 | 0.482243/0.871639 |
| x0_06 | 0.390078125 | W | 659 | 0/20 | 2.23517e-11/0.967197 |
| x1_00 | 0.64500000000000002 | F0 | 1675 | 20/0 | 0.967197/6.78349e-11 |
| x1_01 | 0.64250000000000007 | other_stationary_candidate | 10000 | 19/1 | 0.934518/0.203493 |
| x1_02 | 0.64375000000000004 | F0 | 1687 | 20/0 | 0.967197/6.83977e-11 |
| x1_03 | 0.64312500000000006 | other_stationary_candidate | 10000 | 19/1 | 0.934518/0.203493 |
| x1_04 | 0.64343750000000011 | F0 | 1722 | 20/0 | 0.967197/7.0365e-11 |
| x1_05 | 0.64328125000000003 | other_stationary_candidate | 10000 | 19/1 | 0.934518/0.203493 |
| x1_06 | 0.64335937500000007 | other_stationary_candidate | 10000 | 19/1 | 0.934518/0.203493 |

## 8. Visuelle Prüfung und Bereitstellung

Beide PNG-Renderings wurden in voller Auflösung und bei einer typischen Manuskriptansicht (661 Pixel Breite, entsprechend175mm bei96dpi) geprüft. Achsenbeschriftung, Paarüberschrift und der Titel der Zusatzabbildung wurden räumlich getrennt; die Scanpunkte haben sichtbare Abstände. Ergebnis und Bildprüfsummen: `visual_verification.json`. `delivery_verification.json` prüft zusätzlich alle verfeinerten Intervallhistorien, die Auswahl des nächsten gemessenen W/F₀-Paars, Links, eingefrorene Codes/Arrays und die lokale Bereitstellung. Beide Server-/Dropbox-Kopien erhalten dasselbe vollständige SHA-256-Manifest. Die Ausgabe bleibt unter256MiB.

Stopp nach Task37. Keine Manuskriptänderung, kein Training, keine automatische Folgeaufgabe.
