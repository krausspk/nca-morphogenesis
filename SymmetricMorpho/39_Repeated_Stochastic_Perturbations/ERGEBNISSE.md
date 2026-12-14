# Task39 — Morphologische Homöostase bei wiederholten stochastischen Störungen

## Beobachtungen

Die vorab festgelegte Kohorte ist vollständig: **672 Primärläufe plus 8 Kontrollen**, 42 Parameterkombinationen mit jeweils 16 unabhängigen Replikat-Seeds. Jeder Primärlauf begann am unveränderten exakten F0 aus Task35. Es wurde nicht trainiert. Architektur, Gewichte, Update-Regel, Orientierung θ=0 und Readout sind unverändert.

Nach exakt 4096 ungestörten Erholungsschritten: **{'F0': 570, 'other_stationary_candidate': 97, 'unresolved': 5}**. Nach der bedingten Verlängerung auf höchstens 10000 Erholungsschritte: **{'F0': 570, 'other_stationary_candidate': 102}**. 5/672 Läufe benötigten die verlängerte Beobachtung. Die Erfolgswahrscheinlichkeit der Parameterkarte verwendet ausschließlich den gleichen Erholungszeitraum von 4096 Schritten.

Während der Störphase zeigten 138/672 Läufe mindestens einen sichtbaren Fehler in den gewöhnlichen Zuständen H₁…H₄₀₉₆. Unmittelbar nach Pulsen H⁺ trat bei 131/672 Läufen ein Fehler auf. 528/672 blieben in beiden Messarten vollständig phänotypisch korrekt. 44/672 zeigten mindestens eine abgeschlossene Schadensepisode während der Störphase und bestätigte F0-Rückkehr bei gleicher Erholungsdauer. Insgesamt wurden 804 Schadensepisoden beobachtet, davon 713 noch während der Störphase beendet; die übrigen sind am Phasenende rechtszensiert.

Alle 8 Kontrollen blieben phänotypisch korrekt und kehrten zu F0 zurück. Die deterministisch identischen Kontrollen sind technische Identitätsprüfungen, keine acht unabhängigen statistischen Replikate. Realisierte Pulsgesamtzahlen pro Primärlauf: 2–4096. Läufe ohne Pulse: keine; sie bleiben immer im Nenner.

Am individuellen Beobachtungsende hatten 581/672 Läufe exakt die ursprüngliche F-Maske. Davon waren 11 mikroskopisch nicht als F0 bestätigt; ihre Endkategorien: {'other_stationary_candidate': 11}. Die terminalen 32er-Fenster erfüllen die gelockerte/primäre/strengere F0-Toleranz in {'loose': 570, 'primary': 570, 'strict': 570} Läufen (individuelle Endhorizonte, keine feste-Horizont-Erfolgsquote).

## Parameterübersicht

Dargestellt sind Replikatmittel des exakten Zeitanteils und Median der laufweisen mittleren RMS-Abstände. F0: bestätigte mikroskopische Rückkehr nach 4096 Erholungsschritten. Jede Zeile hat n=16. Die vollständigen Wilson- und gepaarten Bootstrap-Intervalle stehen in conditions.json.

| P | σ | Exakter Zeitanteil | Median mittl. RMS | F0 / 16 | Wilson 95% | Finale Kategorien | Pulse |
|---:|---:|---:|---:|---:|:---|:---|---:|
| 0.001 | 0.1 | 1.000000 | 2.91173e-05 | 16 | [0.806, 1.000] | {'F0': 16} | 65 |
| 0.001 | 0.3 | 1.000000 | 8.68551e-05 | 16 | [0.806, 1.000] | {'F0': 16} | 65 |
| 0.001 | 0.6 | 1.000000 | 0.000175136 | 16 | [0.806, 1.000] | {'F0': 16} | 65 |
| 0.001 | 1 | 1.000000 | 0.000294984 | 16 | [0.806, 1.000] | {'F0': 16} | 65 |
| 0.001 | 2 | 0.999893 | 0.000602182 | 16 | [0.806, 1.000] | {'F0': 16} | 65 |
| 0.001 | 4 | 0.999634 | 0.00133389 | 16 | [0.806, 1.000] | {'F0': 16} | 65 |
| 0.003 | 0.1 | 1.000000 | 6.859e-05 | 16 | [0.806, 1.000] | {'F0': 16} | 183 |
| 0.003 | 0.3 | 1.000000 | 0.000210366 | 16 | [0.806, 1.000] | {'F0': 16} | 183 |
| 0.003 | 0.6 | 1.000000 | 0.000445534 | 16 | [0.806, 1.000] | {'F0': 16} | 183 |
| 0.003 | 1 | 1.000000 | 0.000820426 | 16 | [0.806, 1.000] | {'F0': 16} | 183 |
| 0.003 | 2 | 0.999893 | 0.00180581 | 16 | [0.806, 1.000] | {'F0': 16} | 183 |
| 0.003 | 4 | 0.999466 | 0.00345745 | 16 | [0.806, 1.000] | {'F0': 16} | 183 |
| 0.01 | 0.1 | 1.000000 | 0.00021985 | 16 | [0.806, 1.000] | {'F0': 16} | 609 |
| 0.01 | 0.3 | 1.000000 | 0.000672251 | 16 | [0.806, 1.000] | {'F0': 16} | 609 |
| 0.01 | 0.6 | 1.000000 | 0.00145932 | 16 | [0.806, 1.000] | {'F0': 16} | 609 |
| 0.01 | 1 | 1.000000 | 0.00258993 | 16 | [0.806, 1.000] | {'F0': 16} | 609 |
| 0.01 | 2 | 0.999832 | 0.00612238 | 15 | [0.717, 0.989] | {'F0': 15, 'other_stationary_candidate': 1} | 609 |
| 0.01 | 4 | 0.866165 | 0.0127384 | 11 | [0.444, 0.858] | {'F0': 11, 'other_stationary_candidate': 5} | 609 |
| 0.03 | 0.1 | 1.000000 | 0.000576832 | 16 | [0.806, 1.000] | {'F0': 16} | 1900 |
| 0.03 | 0.3 | 1.000000 | 0.00177573 | 16 | [0.806, 1.000] | {'F0': 16} | 1900 |
| 0.03 | 0.6 | 1.000000 | 0.00381545 | 15 | [0.717, 0.989] | {'F0': 15, 'other_stationary_candidate': 1} | 1900 |
| 0.03 | 1 | 1.000000 | 0.00695065 | 15 | [0.717, 0.989] | {'F0': 15, 'other_stationary_candidate': 1} | 1900 |
| 0.03 | 2 | 0.905548 | 0.0156286 | 13 | [0.570, 0.934] | {'F0': 13, 'other_stationary_candidate': 3} | 1900 |
| 0.03 | 4 | 0.628815 | 0.098182 | 6 | [0.185, 0.614] | {'F0': 6, 'other_stationary_candidate': 10} | 1900 |
| 0.1 | 0.1 | 1.000000 | 0.0014122 | 16 | [0.806, 1.000] | {'F0': 16} | 6577 |
| 0.1 | 0.3 | 1.000000 | 0.00436419 | 16 | [0.806, 1.000] | {'F0': 16} | 6577 |
| 0.1 | 0.6 | 1.000000 | 0.00924241 | 16 | [0.806, 1.000] | {'F0': 16} | 6577 |
| 0.1 | 1 | 1.000000 | 0.0165106 | 16 | [0.806, 1.000] | {'F0': 16} | 6577 |
| 0.1 | 2 | 0.879288 | 0.036401 | 11 | [0.444, 0.858] | {'F0': 11, 'other_stationary_candidate': 5} | 6577 |
| 0.1 | 4 | 0.509171 | 0.145117 | 4 | [0.102, 0.495] | {'other_stationary_candidate': 12, 'F0': 4} | 6577 |
| 0.3 | 0.1 | 1.000000 | 0.00276174 | 16 | [0.806, 1.000] | {'F0': 16} | 19623 |
| 0.3 | 0.3 | 1.000000 | 0.00850635 | 16 | [0.806, 1.000] | {'F0': 16} | 19623 |
| 0.3 | 0.6 | 1.000000 | 0.0179937 | 16 | [0.806, 1.000] | {'F0': 16} | 19623 |
| 0.3 | 1 | 0.999985 | 0.0318712 | 15 | [0.717, 0.989] | {'F0': 15, 'other_stationary_candidate': 1} | 19623 |
| 0.3 | 2 | 0.610062 | 0.126893 | 6 | [0.185, 0.614] | {'other_stationary_candidate': 10, 'F0': 6} | 19623 |
| 0.3 | 4 | 0.222275 | 0.490362 | 0 | [0.000, 0.194] | {'other_stationary_candidate': 16} | 19623 |
| 1 | 0.1 | 1.000000 | 0.00528539 | 16 | [0.806, 1.000] | {'F0': 16} | 65536 |
| 1 | 0.3 | 1.000000 | 0.0162274 | 16 | [0.806, 1.000] | {'F0': 16} | 65536 |
| 1 | 0.6 | 1.000000 | 0.0343771 | 14 | [0.640, 0.965] | {'F0': 14, 'other_stationary_candidate': 2} | 65536 |
| 1 | 1 | 0.961273 | 0.06076 | 12 | [0.505, 0.898] | {'F0': 12, 'other_stationary_candidate': 4} | 65536 |
| 1 | 2 | 0.341187 | 0.246269 | 1 | [0.011, 0.283] | {'other_stationary_candidate': 15, 'F0': 1} | 65536 |
| 1 | 4 | 0.060715 | 0.941101 | 0 | [0.000, 0.194] | {'other_stationary_candidate': 16} | 65536 |

## Protokoll und Zeitkonvention

Pulse erfolgen nur zu t=0…4095: ein Bernoulli-Ereignis pro globalem Update, höchstens eine gleichverteilt gewählte Zelle, Ziehen mit Zurücklegen. Der 16D-Vektor hat unabhängige Komponenten N(0,σ²). Hₜ → Hₜ⁺ → G(Hₜ⁺)=Hₜ₊₁. Keine Begrenzung des Pulses, keine Störung der Winkel oder des Readouts. H₄₀₉₆ ist der Zustand am Ausschalten; t≥4096 ist vollständig ungestört. Erwartete quadratische Vektornorm pro globalem Schritt: 16Pσ². RMS-Vektornorm: 4σ. Der typische Abstand 1/P zwischen Pulsen ist mit der linearen Relaxationszeit ≈91,5 Updates vergleichbar, garantiert aber keine vollständige Relaxation.

Jeder der 16 Seeds erzeugt eine vollständige Folge aus Ereignisuniformen, Zellindizes und Gaußvektoren. Dieselbe Folge gilt innerhalb eines Replikats für alle Parameterbedingungen. Bedingungen sind somit gepaart; die 16 Seeds sind unabhängig. PCG64-Seeds 390000…390015 mit Anfangs-/Endzuständen und gespeicherten Folgen erlauben exakte Rekonstruktion. Ereignisvektor = σ × gaussian[replicate,t]; diese faktorisierte Speicherung vermeidet redundante Vektoren. Pulse auch bei σ=0 sind protokolliert. Bei P=1 gibt es in der Störphase kein pulsfreies Update.

Die seltenste Bedingung P=0,001 hat P(kein Puls)=(1−P)^4096≈1,66%. Alle realisierten Ereigniszahlen und exakten Nullereigniswahrscheinlichkeiten sind laufweise archiviert. Stichproben mit null Ereignissen werden nicht ausgeschlossen.

Readout: strikt logit>0 ist schwarz, Gleichheit 0 ist weiß. RMS umfasst alle 576×16 Komponenten. Hamming, falsch positive und falsch negative Pixel beziehen sich auf das ursprüngliche absolute F0, ohne Translationsabgleich. Der gespeicherte Schritt ist Hₜ₊₁−Hₜ und enthält in der Störphase den Pulseffekt; er ist dort kein Stationaritätskriterium. Am letzten Zustand wurde ein zusätzliches ungestörtes ausgehendes Update ausschließlich als Diagnose berechnet.

Getrennte Statistiken umfassen H₁…H₄₀₉₆ und H₂₀₄₉…H₄₀₉₆. Quantile: 5%, 50%, 95%, 99%. Schadensepisoden werden an Phasengrenzen zensiert; die Erholung beginnt bei H₄₀₉₆. Die Felder first_raw_entry, entry, confirmation und final_persistent_entry unterscheiden den ersten einzelnen Eintritt, Beginn des ersten 32er-Fensters, dessen Bestätigung und den Beginn des bis zum Beobachtungsende korrekten Endabschnitts. Erholungszeiten sind relativ zum Ausschalten; Bestätigung = Fensterbeginn+31. persists besagt, ob bereits das erste bestätigte Fenster dauerhaft korrekt blieb.

Mikroskopische Rückkehr erfordert für 32 aufeinanderfolgende Zustände RMS≤10⁻¹⁰ und maximalen Komponentenfehler≤10⁻⁸ gegen den benannten F0- oder W-Fixpunkt. Übersetzte F0-Zustände werden nur bei passender 20-Pixel-Maske gegen alle 576 periodischen Verschiebungen und die letzten 32 vollständigen Felder geprüft. Sonstige Stationarität ist ein numerischer Kandidat anhand von 32 kleinen ausgehenden Schritten. Bloße korrekte Maske ist keine mikroskopische Rückkehr.

Wilson-95%-Intervalle behandeln Rückkehr als laufweises Binomialereignis. 10000 Bootstrap-Ziehungen auf Replikatebene (Seed3999) verwenden dieselben Replikatindizes über alle gepaarten Bedingungen. Zeitpunkte werden nicht als unabhängige Stichproben behandelt. conditions.json enthält getrennte Ergebnisse für festen und verlängerten Horizont sowie die zweite Halbphase. runs.json enthält toleranzsensitivere/strengere Rückkehrprüfungen.

## Abbildungen und illustrative Auswahl

Layout A verbindet globale gemeinsame PCA, RMS-/Hamming-Verläufe und tatsächliche Schnappschüsse. Eine zusätzliche gemeinsame lokale PCA wird ausschließlich an ausgewählten F0-Rückkehrläufen plus F0 angepasst; W ist aus diesem Fit ausgeschlossen. Layout B zeigt die 42 gemessenen Parameterzellen, ausgewählte Wilson-Intervalle und den Zusammenhang von mikroskopischer Fluktuation und Phänotyp. PDF/SVG/360-dpi-PNG liegen in paper_figures/. Englische Captions stehen dort in captions.md. Keine Manuskriptdatei wurde geändert.

Die globale PCA erklärt mit PC1/PC2 89.84%/3.26%, die lokale 9.07%/8.95%. Rohfelder haben keine Kanalstandardisierung oder Translationsausrichtung. Gleiche Gesamtgewichte je ausgewähltem Lauf; F0/W im globalen Fit je Gewicht1/88. Plotkoordinaten ziehen die projizierten F0-Koordinaten ab. W wird nur mit wahrheitsgetreuen Koordinaten gezeigt. Alle Snapshots verwenden denselben festen periodischen Bildschnitt bei ursprünglicher Zeile12/Spalte12, damit das F zusammenhängend sichtbar bleibt. Die Ticklabels zeigen die absoluten Originalindizes. Es gibt keine zustandsabhängige Ausrichtung; Rohfelder, Messungen und PCA bleiben in der ursprünglichen Position. Die PCA-Hauptansichten sind beschriftete Zooms derselben festen Basis; Insets zeigen F0/W mit korrekten Koordinaten.

- robust: r0625, P=1, σ=1, gewöhnliches Maximal-D=0, finales Ergebnis F0. Auswahl: largest eligible conditionmedian microscopicexcursion, nearestmedian run; noordinary orinstantaneous damage.
- regenerative: r0368, P=0.03, σ=4, gewöhnliches Maximal-D=1, finales Ergebnis F0. Auswahl: lower median maxordinary damage among completedepisode plusfixedF0return runs.
- nonreturn: r0563, P=0.3, σ=4, gewöhnliches Maximal-D=16, finales Ergebnis other_stationary_candidate. Auswahl: knownalternative root priority, highestcondition nonreturn fraction, nearestmedian damage.

Die Auswahlregeln wurden vor Abschluss des Sweeps festgelegt; vollständige Alternativen stehen in selection.json. Die Beispiele sind illustrativ, nicht ohne Beleg typisch. Ausgewählte Originalbatches wurden mit identischer Batchgröße und denselben Zufallsfolgen zweimal rekonstruiert; sämtliche skalaren Zeitreihen, Hamming-Messungen und vollständigen Endfelder wurden gegen die Primärdaten geprüft. Fitfelder, ausgewählte Pre-/Post-Puls-Felder, Masken aller ausgewählten Zeitpunkte, feste Basen und Koordinaten bleiben archiviert. Die Plots benötigen keine neue Simulation.

## Einordnung

**Beobachtung:** Die oben berichteten Häufigkeiten, Abstände, Schadens-/Erholungszeiten und Endkategorien gelten genau für die vorab festgelegte endliche Stör- und Beobachtungsdauer.

**Interpretation:** Exakte Phänotyp-Erhaltung trotz nichtverschwindender mikroskopischer Abweichungen ist morphologische Robustheit. Sichtbarer Schaden mit späterer korrekter Maske ist Regeneration; bestätigte F0-Rückkehr ist die strengere mikroskopische Aussage. Bestätigte andere bekannte stabile W-/F-Wurzeln wären starke Hinweise auf Verlassen des ursprünglichen F0-Einzugsgebiets nach dem letzten Puls. Endliche Nicht-Rückkehr allein beweist das nicht.

**Nicht belegt / Spekulation:** Unendliche Stabilität, Attraktor-Einzugsgebietsgrenzen, neue stabile Attraktoren oder Chaos werden nicht behauptet. PCA ist eine verlustbehaftete lineare Projektion, keine Potentiallandschaft. Räumliche Mechanismen und lineare Rauschkovarianz wurden hier nicht kausal geprüft. Es gibt keine zusätzliche adaptive Stichprobe, keine 20000-Schritt-Kohorte, keine neuen Einzelpuls-Kohorten, keinen neuen Jacobian und kein MDS.

## Technische Prüfung und Ressourcen

Unabhängige Prüfung bestanden: 1440 frühere Manifest-Einträge unverändert; Checkpoint-SHA256 09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc. Die Seeds erzeugen bitidentische Zufallsfolgen. Alle 583342 Ereignisse wurden auf Bernoulli-Semantik, Zeitpunkt, Ort, Norm und linearen Readout-Effekt geprüft. Endfelder aller 680 Läufe wurden mit unabhängiger NumPy-Dynamik und Readout nachgerechnet; ausgewählte Pulse zusätzlich auf Lokalität, tatsächlichen Folgezustand und feste Projektion. Details: verification.json.

Rechenort: privater Datenbereich auf research-gpu, Projektverzeichnis als Link. Die vorgesehene GPU1 war durch andere Jobs belegt; deshalb float64-CPU-Batching mit vier Threads, ohne fremde Jobs zu verändern. Persistente tmux-Sitzungen und atomare Batch-/Fortsetzungsarchive sichern die Arbeit. Keine Systempartitions-Datenablage.

Ein technischer I/O-Engpass wurde nach den ersten zwei abgeschlossenen Batches behoben: NPZ-Zufallsfolgen werden einmal in RAM geladen, statt pro Zugriff entpackt. Der wissenschaftliche one_step-Code und die Arrays blieben unverändert; beide Originalbatch-Archive blieben erhalten. Nur die laufende dritte Gruppe wurde am letzten atomaren Checkpoint fortgesetzt. Es gab keine neue Kohorte oder neue Zufallsziehung. Originalcode, Originallog und IO_CACHE_RECOVERY.json dokumentieren den Wechsel.

Primärberechnung einschließlich ursprünglichem I/O-Aufwand: 50.8 Minuten. Bis Berichtserstellung: 62.0 Minuten. Aktueller Server-Archivumfang: 273.8 MiB (Grenze512MiB); freier Datenbereich 1459.3GiB. CPU-Umgebung/Benchmark: environment.json; Ressourcenprüfung: resource_audit.json. Manifest und lokale Übertragung werden als letzter Lieferschritt geprüft.

## English paper-ready results

Across 672 float64 trajectories (42 conditions, 16 independent replicate seeds paired across conditions), repeated single-cell Gaussian perturbations were applied for 4,096 updates to the exact F fixed point, followed by 4,096 undriven recovery updates. The original microscopic F0 was confirmed in 570/672 runs at the fixed recovery horizon. Visible errors in ordinary driven states occurred in 138/672 runs; 528/672 retained the exact phenotype in both ordinary and instantaneous post-pulse states. Completed driven damage episodes followed by fixed-horizon F0 return occurred in 44/672 runs. After extending only unresolved cases to at most 10,000 recovery updates, final outcomes were 570 confirmed F0 returns, 102 other numerically stationary candidates. Return required 32 consecutive states satisfying component RMS ≤10^−10 and maximum component error ≤10^−8 relative to the stored root. An explicitly illustrative robust run at P=1, sigma=1 retained the exact phenotype in every ordinary and post-pulse state despite a mean driven RMS distance of 0.0608. These results distinguish finite-exposure phenotypic retention, regeneration, and microscopic return, without implying infinite-time stability or proving basin escape from finite-horizon nonreturn.
