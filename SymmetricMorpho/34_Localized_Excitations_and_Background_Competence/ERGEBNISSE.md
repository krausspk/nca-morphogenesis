# Task34 — Lokalisierte morphogenetische Anregung und Kompetenz des Hintergrunds

## Kernergebnis

**epistemic_status: observation**

Der homogene weiße Task33-Hintergrund besitzt in der uniformen 16D-Abbildung eine erfolgreich verfeinerte float64-Nullstelle: Restnorm **8.25755e-15**, Abstand vom empirischen h* **5.13759e-07**. Das reife F wird als endliche räumliche Differenz gegenüber demselben ungesäten Gewebe beschrieben, einschließlich weiß bleibender Zellen. Karten, geometrische Schalen und Präzisionskontrollen bestimmen, wie stark diese Differenz mit dem Abstand vom F abnimmt.

Der Standardmarker erzeugt bei T=0 **64/64**, bei T=1 **64/64** vollständige F-Masken. Bei T=10.000 sind es **0/64**; der Ersatz aller 16 Seedkomponenten erreicht dort **0/64**. Alle tatsächlichen Horizonte und die bedingt ausgelösten Kontrollen stehen unten. Nichtbildner haben keinen künstlichen Bildungszeitpunkt.

**epistemic_status: inference**

Eine räumlich konzentrierte, spät praktisch stationäre Zustandsdifferenz ist eine sinnvolle numerische Beschreibung. Ein mathematisch lokalisierter Attraktor, globale Eindeutigkeit, ein Alterungsmechanismus oder eine Phasen-/kritische Transition folgen daraus nicht. Auch ein Protokollversagen beweist keine absolute Inkompetenz des Gewebes.

## 1. Originalmodell, Paarung und vorab festgelegter Ablauf

**epistemic_status: observation**

Unverändertes Task20-F-R1, Update 2500, `SteerableNCA('B')`; SHA-256 `09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`. 24×24 periodisch, 16 Zustandskomponenten, vier kardinale Nachbarn, θ=0°, ursprüngliches `model.step`, Readout Logit>0, kein Training und keine Gewichts-/Regeländerung. `model.py`, `protocol.py` und `targets.py` sind bytegleich zu Task20/33. Alle 20 schwarzen und 556 weißen Zielpixel werden geprüft; die Seedzelle ist weiß.

Verwendet werden sämtliche 64 archivierten Task33-Anfangspaare (Datenseeds 330000…330063), ohne neue Ziehung und ohne Auswahl nach Erfolg. Seedkoordinaten: row=−v mod24, col=u mod24, Seed bei (0,0). Die Folgerechnungen laufen in derselben Serverumgebung wie Task33: CPU, zwei Threads, deterministische Algorithmen, float32; der erste acht IDs umfassende Präzisionsarm beginnt bei denselben gespeicherten float32-Arrays, die **vor dem ersten Update** nach float64 konvertiert werden. Keine spät neu gestartete float64-Relaxation wird als vollständige Rekonstruktion bezeichnet. GPU-Belegung wurde geprüft; GPU1 war frei, die CPU wurde zur direkten Task33-Reproduktion gewählt. Die bestehende Serverumgebung enthält kein SciPy; Root und Simulation benötigen es nicht. Die lokale Fit-/Grafikauswertung nutzt die separat protokollierte SciPy-Umgebung.

`plan.json` wurde vor Interventionen eingefroren. Zehn Alterswerte: [0, 1, 4, 16, 32, 64, 128, 256, 512, 10000]. Standard = einmalig +2 auf Kanäle 0…3, τ=0 unmittelbar danach. Ersatz = ausschließlich die Seedzelle mit ihrem originalen gesäten t=0-Vektor überschreiben. Keine Begrenzung/Clipping des Pulses. Bei T=512 und 10.000 werden alle bis τ=1024 erfolgreichen Zweige bis 10.000 fortgesetzt; falls kein Erfolg vorliegt, die vorab bestimmten IDs 0…7. Genau homogene additive Kontrollen haben n=1: Wiederholungen wären deterministische Duplikate. Ersatzkontrollen verwenden acht unterschiedliche Originalvektoren, keine acht unabhängigen Gewebehintergründe.

## 2. Experiment A: homogener Referenzzustand

**epistemic_status: observation**

h* ist das gemeinsame Raum-/Ensemblemittel der 64 ungesäten float32-Felder bei t=10.000. Norm **9.16731**, Logit **-11.9037**. Räumliche Komponentenvarianz pro Lauf: **1.8707e-14…2.22071e-14**. RMS-Streuung der Laufmittel um h*: **4.97258e-09**.

| Komponente | empirisches h* | verfeinerte float64-Nullstelle |
|---|---|---|
| 0 | -0.850375508799 | -0.850375705875 |
| 1 | 2.72246327875 | 2.7224634351 |
| 2 | -2.52661109297 | -2.52661107865 |
| 3 | 2.52341986034 | 2.52341999992 |
| 4 | 2.30768765106 | 2.30768761156 |
| 5 | 2.49001720913 | 2.49001730699 |
| 6 | -2.24279059761 | -2.24279067037 |
| 7 | -2.6676495179 | -2.66764975015 |
| 8 | 2.49308419332 | 2.49308411305 |
| 9 | 2.08398304885 | 2.08398311952 |
| 10 | -2.03780674934 | -2.03780659108 |
| 11 | -2.73287463247 | -2.73287473373 |
| 12 | 2.56620907784 | 2.5662092231 |
| 13 | -1.69293545861 | -1.69293560881 |
| 14 | -2.45831408994 | -2.45831408514 |
| 15 | -1.34412553859 | -1.34412568066 |

Der float32-Ein-Schritt-Komponenten-RMS der ungesäten Endzustände liegt bei 0…0; nach Promotion derselben Felder und einem float64-Schritt bei **5.78058e-08…5.9444e-08**. Der uniforme float64-Rest an h* ist 1.61587e-07 (16D-L2, kein Komponenten-RMS). Gedämpftes Newtonverfahren, maximal 50 Schritte, L2-Ziel <10⁻¹²; erreicht nach 1 Schritten. Unabhängige NumPy-Restnorm an der Nullstelle: 8.50463e-15.

Die Kontrolle belegt eine nahe uniforme Nullstelle. Sie testet keine globale Stabilität, keine Einzigartigkeit und nicht das Spektrum aller räumlichen Moden.

![Referenz und Restfehler](01_homogeneous_reference.png)

## 3. Experiment B: räumliche Lokalisierung des reifen F

**epistemic_status: observation**

Primär Δh=hᶠ−hⁿ desselben Paars bei t=10.000, D=||Δh||₂ je Zelle. Sekundär hᶠ−h*; zum Beantworten der Fixpunktnähe zusätzlich Abstand zur verfeinerten Nullstelle. Die normalisierte Readout-Richtung ist û=w/||w||₂, die orthogonale Norm ||Δh−(Δh·û)û||₂. Die signierte Logitänderung ist w·Δh. Die Quadratsummenzerlegung ist unabhängig geprüft.

Primärer Abstand: minimale **toroidale Manhattan-Distanz zu irgendeiner der 20 festen schwarzen Zielzellen**. d=0 umfasst die F-Zellen. Sekundär: minimale periodische euklidische Distanz zum F; Manhattan-Distanz zum ursprünglichen Seed ist eine andere Größe. Alle Karten zeigen einen seedzentrierten Torus, rote F-Kontur und grünen Seed. Bei (u,v)=±12 treffen periodische Richtungen; Profile über alle Schalen sind keine unendliche Ebene und implizieren keine Radialsymmetrie. Kardinale Richtungsprofile verwenden den Seed und 0…11 Gitterabstände; die F-Geometrie ist ausdrücklich asymmetrisch.

![Reife Karten, Streuung und Präzision](02_mature_localization_maps.png)

**Frage 1: Wie nah sind entfernte weiße Zellen am ungesäten Fixpunkt?** „Entfernt“ wird transparent als F-Manhattan-Abstand ≥4 und ≥8 angegeben; benachbart heißt d=1. Die Werte sind Zell-L2-Normen, nicht Komponenten-RMS. min/max umfassen alle entsprechenden Zellen aller Läufe; die Median-Spalte ist das Mittel der Laufmediane.

| Präzision | Referenz | Region | Mittel der Zellmediane [L2] | global min…max [L2] |
|---|---|---|---|---|
| float32 | paired | remote_dge4 (449 Zellen) | 0.0025646 | 4.05881e-06…2.7392 |
| float32 | paired | remote_dge8 (273 Zellen) | 0.000541929 | 4.05881e-06…0.0677089 |
| float32 | hstar | remote_dge4 (449 Zellen) | 0.00256461 | 4.13793e-06…2.7392 |
| float32 | hstar | remote_dge8 (273 Zellen) | 0.000541928 | 4.13793e-06…0.0677088 |
| float32 | root | remote_dge4 (449 Zellen) | 0.00256479 | 4.24703e-06…2.7392 |
| float32 | root | remote_dge8 (273 Zellen) | 0.000542178 | 4.24703e-06…0.0677088 |
| float64 | paired | remote_dge4 (449 Zellen) | 0.00256471 | 4.42432e-06…2.7392 |
| float64 | paired | remote_dge8 (273 Zellen) | 0.000541643 | 4.42432e-06…0.0677087 |
| float64 | hstar | remote_dge4 (449 Zellen) | 0.00256454 | 4.45807e-06…2.7392 |
| float64 | hstar | remote_dge8 (273 Zellen) | 0.000541393 | 4.45807e-06…0.0677086 |
| float64 | root | remote_dge4 (449 Zellen) | 0.00256471 | 4.42432e-06…2.7392 |
| float64 | root | remote_dge8 (273 Zellen) | 0.000541643 | 4.42432e-06…0.0677087 |

Die vollständigen Paare und die gemeinsame Nullstelle werden getrennt ausgewertet. Auflösungsgrenzen: Basis float32 1.67379e-06, primärer Boden **1.67379e-05**. Basis = Maximum aus Kontroll-Zellabstand der Seedless-Felder von ihrem gemeinsamen Mittel und einem float64-Ein-Schritt-Kontrollrest; primär zehnmal Basis, Sensitivität einmal/hundertmal. Beim vollständig rekonstruierten float64-Hintergrund lautet der eigene primäre Boden **6.02445e-12**. Das ist eine empirische konservative Kontrollschwelle und keine universelle Maschinengenauigkeitsgrenze. Der gemeinsame h*-Vergleich nutzt absichtlich denselben empirischen float32-Referenzvektor.

| Maximaler F-Abstand | enthaltene Zellen | Anteil der gesamten ΣD² |
|---|---|---|
| 0 | 20 | 69.5385955% |
| 1 | 59 | 95.7876018% |
| 2 | 92 | 98.6747457% |
| 3 | 127 | 99.610194% |
| 4 | 165 | 99.8937709% |
| 6 | 253 | 99.9974376% |
| 8 | 357 | 99.9999196% |
| 10 | 451 | 99.9999979% |
| 12 | 509 | 100% |

| Weißregion | Zellzahl je Lauf | D-Schwelle [L2] | Anteil darüber, Mittel über Läufe |
|---|---|---|---|
| all_white | 556 | 0.1 | 27.88% |
| all_white | 556 | 0.01 | 46.58% |
| all_white | 556 | 0.001 | 67.45% |
| all_white | 556 | 1e-06 | 100% |
| adjacent_white | 39 | 0.1 | 100% |
| adjacent_white | 39 | 0.01 | 100% |
| adjacent_white | 39 | 0.001 | 100% |
| adjacent_white | 39 | 1e-06 | 100% |
| remote_white_dge4 | 449 | 0.1 | 12.92% |
| remote_white_dge4 | 449 | 0.01 | 33.85% |
| remote_white_dge4 | 449 | 0.001 | 59.69% |
| remote_white_dge4 | 449 | 1e-06 | 100% |
| remote_white_dge8 | 273 | 0.1 | 0% |
| remote_white_dge8 | 273 | 0.01 | 12.82% |
| remote_white_dge8 | 273 | 0.001 | 39.19% |
| remote_white_dge8 | 273 | 1e-06 | 100% |

`spatial_profiles.tsv` enthält Zellzahl und Mittel/Median/10–90%-Quantile jeder Schale pro Lauf. 2.000 Lauf-Bootstraps (Seed 340100) liefern 95%-Perzentilintervalle. Alle Zellen eines Laufs werden zusammen resampelt; ihre geringe mikroskopische Variation wird nicht als große physikalische Population ausgegeben. Karten der zwischenläufigen SD und Präzisionsdifferenzen ergänzen die praktisch deckungsgleichen Konfidenzbänder.

![Schalen, Energie und Richtung](03_profiles_energy_and_direction.png)

### Abklingmodelle und Frage 2

**epistemic_status: observation / begrenzte Modellbeschreibung**

Verglichen werden A exp(−d/ξ), A(1+d)⁻ᵖ und A exp(−d/ξ)+c mit c≥0. Alle drei nutzen **dieselben** positiven D-Schalen oberhalb des jeweiligen Kontrollbodens, gleiche Schalenwichte und kleinste Quadrate in ln D; d=0 ist ausgeschlossen. Mindestens fünf verschiedene Abstände sind erforderlich. y ist primär das Ensemblemittel der **je Lauf gebildeten Zellmediane**, keine Mischung unabhängiger Zellen. ξ wird in Gitterabständen angegeben.

| Referenz | Metrik | Modell | Schalen | Bereich | ξ | p | c | RMSE in ln D | R² in ln D |
|---|---|---|---|---|---|---|---|---|---|
| paired_f32 | F_manhattan | exponential | 16 | 1.0…16.0 | 1.27241 | — | — | 0.603514 | 0.972999 |
| paired_f32 | F_manhattan | power | 16 | 1.0…16.0 | — | 5.93648 | — | 0.513682 | 0.980439 |
| paired_f32 | F_manhattan | exponential_offset | 16 | 1.0…16.0 | 1.13481 | — | 3.64906e-05 | 0.490098 | 0.982194 |
| paired_f32 | F_euclidean | exponential | 56 | 1.0…12.083045973594572 | 0.92192 | — | — | 0.567413 | 0.969712 |
| paired_f32 | F_euclidean | power | 56 | 1.0…12.083045973594572 | — | 7.27464 | — | 0.607187 | 0.965317 |
| paired_f32 | F_euclidean | exponential_offset | 56 | 1.0…12.083045973594572 | 0.838516 | — | 3.25116e-05 | 0.494917 | 0.976957 |
| paired_f64 | F_manhattan | exponential | 17 | 1.0…17.0 | 1.30236 | — | — | 0.617545 | 0.973756 |
| paired_f64 | F_manhattan | power | 17 | 1.0…17.0 | — | 6.05333 | — | 0.549781 | 0.979199 |
| paired_f64 | F_manhattan | exponential_offset | 17 | 1.0…17.0 | 1.16919 | — | 2.09241e-05 | 0.504123 | 0.982511 |
| paired_f64 | F_euclidean | exponential | 58 | 1.0…12.529964086141668 | 0.925459 | — | — | 0.559817 | 0.971862 |
| paired_f64 | F_euclidean | power | 58 | 1.0…12.529964086141668 | — | 7.3822 | — | 0.633238 | 0.963997 |
| paired_f64 | F_euclidean | exponential_offset | 58 | 1.0…12.529964086141668 | 0.864335 | — | 1.70213e-05 | 0.516549 | 0.976043 |

Laufstreuung und Bootstrap der primären exponentiellen Fits:

- paired_f32, F_manhattan: ξ-Laufmittel 1.2724, SD 0.00037458, Bereich 1.27162…1.27319; Bootstrap-95% 1.27231…1.2725.
- paired_f32, F_euclidean: ξ-Laufmittel 0.921918, SD 0.000209624, Bereich 0.921491…0.92245; Bootstrap-95% 0.921868…0.921973.
- common_f32, F_manhattan: ξ-Laufmittel 1.27235, SD 0.000333994, Bereich 1.27147…1.27302; Bootstrap-95% 1.27227…1.27244.
- common_f32, F_euclidean: ξ-Laufmittel 0.921906, SD 0.000185698, Bereich 0.921476…0.922355; Bootstrap-95% 0.921861…0.921953.
- paired_f64, F_manhattan: ξ-Laufmittel 1.30236, SD 8.25297e-13, Bereich 1.30236…1.30236; Bootstrap-95% 1.30236…1.30236.
- paired_f64, F_euclidean: ξ-Laufmittel 0.925459, SD 7.04811e-13, Bereich 0.925459…0.925459; Bootstrap-95% 0.925459…0.925459.
- common_f64, F_manhattan: ξ-Laufmittel 1.30134, SD 8.50717e-13, Bereich 1.30134…1.30134; Bootstrap-95% 1.30134…1.30134.
- common_f64, F_euclidean: ξ-Laufmittel 0.924636, SD 7.89735e-13, Bereich 0.924636…0.924636; Bootstrap-95% 0.924636…0.924636.

Sensitivität der einfachen Exponentiallänge bei Manhattan-Distanz zum F gegenüber d≥1/2/3, Median/Mittel und Bodenfaktoren 1/10/100: **paired_f32: ξ=1.13802…1.41821; paired_f64: ξ=1.22444…1.41994**. Alle 432 Fits, ausgeschlossenen Schalen und Gründe fehlender Fits stehen in `decay_fits.tsv`; punktweise Residuen und Vorhersagen der primären Vergleiche in `decay_primary.json`. Die Zahl gültiger Fits kann kleiner sein. Kleine Lauf-Bootstrapintervalle beschreiben die fast identischen numerischen Realisierungen; Bereichs-, Modell- und Metriksensitivität bleibt davon unabhängig.

**epistemic_status: inference**

Der einfache Exponentialfit ergibt deskriptiv ξ=1.27241 Gitterabstände, aber RMSE(ln D)=0.603514 mit strukturierten Residuen. Potenzgesetz und Exponentialfunktion mit Offset erreichen 0.513682 bzw. 0.490098. Damit ist der reine Exponentialabfall nicht eindeutig bevorzugt; eine einzige belastbare asymptotische Abklinglänge lässt sich hier nicht festlegen. Die starke räumliche Konzentration und Abnahme ist damit wesentlich besser belegt als eine bestimmte funktionale Fernschwanzform. Ein einzelnes ξ als geometrieunabhängige Materialkonstante wäre nicht gerechtfertigt: wenige korrelierte Schalen, nahe F-Ausläufer, anisotrope Richtungen und überlappende periodische Fernfelder auf 24×24 begrenzen die Interpretation. Die Modellfehler werden direkt verglichen, keine asymptotische Modellselektion und kein erzwungener unendlicher Exponentialschwanz.

![Modelle und Residuen](04_decay_model_comparison.png)

### Präzision und Stationarität

Die ersten acht Paare wurden in float64 von t=0 bis 10.000 vollständig mit der Originalregel rekonstruiert; komplette ausgewählte 16D-Zustände sind gespeichert. Abstand gewöhnlicher reifer F-Felder float32↔float64, Komponenten-RMS je Lauf: 3.19034e-07…3.30168e-07; maximale Differenz der Zell-D-Normen 4.68099e-06.

Später float32-F-Ein-Schritt-RMS in der ursprünglichen Serverumgebung: 0…1.41043e-09, aus dem vorhandenen Task33-Archiv `late_precision.npz`, dessen Ausgangsfelder bitweise übereinstimmen. Ein zusätzlicher lokaler Portabilitätscheck mit Torch2.8 statt Server-Torch2.5.1 ergibt dagegen 3.29127e-08…3.56522e-08. Diese winzige versionsabhängige Differenz wird ausdrücklich nicht mit der ursprünglichen Restaktivität verwechselt. Vollständig rekonstruierter float64-F-Ein-Schritt-RMS: 5.76155e-19; tatsächliche Änderung 9999→10000: 6.15178e-19. `late_checkpoint_drift.tsv` vergleicht 512,1024,4096,8192,9999 mit 10.000 für alle 64 beiden Zweige. Diese numerische Stationarität ist kein Attraktorbeweis.

## 4. Experiment C: verzögertes Seeden und Fragen 3–4

**epistemic_status: observation**

Erfolg ist eine exakte vollständige 576-Zell-Maske. „Bestätigung“ bezeichnet den Abschluss von 16 aufeinanderfolgenden korrekten Masken; der erste dieser 16 Schritte liegt 15 Updates davor. Ununterbrochene Persistenz wird ab Bestätigung bis zum individuellen tatsächlichen Horizont geprüft. Keine Bildung = rechtszensiert. Wilson-95%-Intervalle gelten für unabhängige verrauschte Anfangshintergründe; homogene deterministische Kontrollen erhalten kein solches Intervall. Ein Wilson-Intervall ist keine Garantie für beliebige Gewebe-/Markerzustände.

| Kohorte | Erfolg bis 1024 | Wilson 95% | erste richtige Maske (beobachtet) | bestätigt | am eigenen Ende richtig | tatsächliche τ-Horizonte |
|---|---|---|---|---|---|---|
| age0_add_f32 | 64/64 | 94.3%…100.0% | 26…29 | 64 | 64/64 | 1024 |
| age1_add_f32 | 64/64 | 94.3%…100.0% | 28…36 | 64 | 64/64 | 1024 |
| age4_add_f32 | 0/64 | 0.0%…5.7% | zensiert | 0 | 0/64 | 1024 |
| age16_add_f32 | 0/64 | 0.0%…5.7% | zensiert | 0 | 0/64 | 1024 |
| age32_add_f32 | 0/64 | 0.0%…5.7% | zensiert | 0 | 0/64 | 1024 |
| age64_add_f32 | 0/64 | 0.0%…5.7% | zensiert | 0 | 0/64 | 1024 |
| age128_add_f32 | 0/64 | 0.0%…5.7% | zensiert | 0 | 0/64 | 1024 |
| age256_add_f32 | 0/64 | 0.0%…5.7% | zensiert | 0 | 0/64 | 1024 |
| age512_add_f32 | 0/64 | 0.0%…5.7% | zensiert | 0 | 0/64 | 1024,10000 |
| age512_replace_f32 | 0/64 | 0.0%…5.7% | zensiert | 0 | 0/64 | 1024,10000 |
| age10000_add_f32 | 0/64 | 0.0%…5.7% | zensiert | 0 | 0/64 | 1024,10000 |
| age10000_replace_f32 | 0/64 | 0.0%…5.7% | zensiert | 0 | 0/64 | 1024,10000 |
| age512_add_f64 | 0/8 | 0.0%…32.4% | zensiert | 0 | 0/8 | 10000 |
| age512_replace_f64 | 0/8 | 0.0%…32.4% | zensiert | 0 | 0/8 | 10000 |
| age10000_add_f64 | 0/8 | 0.0%…32.4% | zensiert | 0 | 0/8 | 10000 |
| age10000_replace_f64 | 0/8 | 0.0%…32.4% | zensiert | 0 | 0/8 | 10000 |
| uniform_empirical_add_f32 | 0/1 | — (deterministische Kontrolle) | zensiert | 0 | 0/1 | 1024 |
| uniform_empirical_replace_f32 | 0/8 | — (deterministische Kontrolle) | zensiert | 0 | 0/8 | 1024 |
| uniform_empirical_add_f64 | 0/1 | — (deterministische Kontrolle) | zensiert | 0 | 0/1 | 1024 |
| uniform_empirical_replace_f64 | 0/8 | — (deterministische Kontrolle) | zensiert | 0 | 0/8 | 1024 |
| uniform_root_add_f64 | 0/1 | — (deterministische Kontrolle) | zensiert | 0 | 0/1 | 1024 |
| uniform_root_replace_f64 | 0/8 | — (deterministische Kontrolle) | zensiert | 0 | 0/8 | 1024 |
| dose0.5_age10000_f32 | 0/8 | 0.0%…32.4% | zensiert | 0 | 0/8 | 1024 |
| dose1_age10000_f32 | 0/8 | 0.0%…32.4% | zensiert | 0 | 0/8 | 1024 |
| dose3_age10000_f32 | 0/8 | 0.0%…32.4% | zensiert | 0 | 0/8 | 1024 |
| dose4_age10000_f32 | 0/8 | 0.0%…32.4% | zensiert | 0 | 0/8 | 1024 |
| noise0.01_age10000_f32 | 0/8 | 0.0%…32.4% | zensiert | 0 | 0/8 | 1024 |
| noise0.05_age10000_f32 | 0/8 | 0.0%…32.4% | zensiert | 0 | 0/8 | 1024 |

Die Tabellen mischen lange Erfolge nicht in die Spalte „bis 1024“. Erste spätere Bildungen werden in den tatsächlichen Ergebnissen ausgewiesen. Bei Mischhorizonten sind die n=64 Ergebnisse bis 1024 vollständig; nur der vorab bestimmte Teil hat danach Beobachtungen. Alle späteren Erfolgszähler und IDs stehen in NPZ/JSON/TSV, kein nachträglicher Ersatz von Nichtbildnern.

**Frage 3:** Standardseed im späten Gewebe T=512: 0/64, T=10.000: 0/64. Genau uniformes empirisches h*, additiv: float32 0/1, float64 0/1; verfeinerte Root-Kontrolle additiv: 0/1.

**Frage 4:** Später Ersatz bei T=512: 0/64, bei T=10.000: 0/64. Dosisarm ausgelöst: True; Rauscharm ausgelöst: True. Alle ausgelösten Ergebnisse stehen in obiger Tabelle. Dosen 0,5/1/2/3/4 pro erstem Viererkanal, Standarddosis 2 aus IDs 0…7 wiederverwendet. Rauschen σ=0,01/0,05 verteilt auf alle 16 Komponenten/Zellen direkt vor dem Standardpuls; gepaarte identische Rauscharrays und ungesäte Rauschkontrollen, feste Seeds 340000/340001. Dies ist eine kleine explorative Kontrolle, kein großer Sweep und kein Nachweis universeller Kompetenz/Inkompetenz.

![Verzögerte Bildung](05_delayed_seeding_competence.png)

Die Ersatzmanipulation ist nicht biologisch gleichbedeutend mit dem additiven Marker. Sie verändert den ganzen Seedvektor statt nur vier Komponenten. Der additive Puls kann vor dem ersten Update aus dem modelltypischen Bereich [−4,4] herausführen; es wurde entsprechend Auftrag **nicht** geclippt. Außerhalb des Intervalls heißt hier außerhalb der durch einen Update-tanh beschränkten Zustandswerte, kein statistischer Beleg über die gesamte unbekannte Trainingsverteilung.

| späte Kohorte | kompletter Wertebereich direkt nach Puls | Anzahl Komponenten mit abs(h)>4 |
|---|---|---|
| age512_add_f32 | -2.73287…4.72246 | 128 |
| age512_replace_f32 | -2.73287…2.72246 | 0 |
| age10000_add_f32 | -2.73287…4.72246 | 128 |
| age10000_replace_f32 | -2.73287…2.72246 | 0 |
| age512_add_f64 | -2.73287…4.72246 | 16 |
| age512_replace_f64 | -2.73287…2.72246 | 0 |
| age10000_add_f64 | -2.73287…4.72246 | 16 |
| age10000_replace_f64 | -2.73287…2.72246 | 0 |
| dose0.5_age10000_f32 | -2.73287…3.22246 | 0 |
| dose1_age10000_f32 | -2.73287…3.72246 | 0 |
| dose3_age10000_f32 | -2.73287…5.72246 | 16 |
| dose4_age10000_f32 | -2.73287…6.72246 | 16 |
| noise0.01_age10000_f32 | -2.77047…4.73357 | 16 |
| noise0.05_age10000_f32 | -2.91439…4.80485 | 16 |

![Repräsentative vollständige Masken](06_representative_masks.png)

Die frühen Karten τ=1,2,4,8,16,32,64,128 vergleichen jede Intervention mit ihrem zeitgleich fortgesetzten ungesäten Feld. Nicht sichtbare Ausbreitung wird über D und ΣD² getrennt von der Binärmaske erfasst. Beim vorab bestimmten Beispiel ID0, T=10.000 additiv, sinkt ΣD² von 16 auf 0.000278363 und bei1024 auf 4.52978e-10; in float64 liegt sie bei1024 nur noch bei 5.00192e-27. Zellen über D≥10⁻³ reichen zwischenzeitlich bis Seed-Manhattan-Abstand6 (τ=32), ohne ein F zu erzeugen. Es handelt sich um vorübergehende interne Ausbreitung mit anschließendem Abklingen; der kleine float32-Rest ist kein stabiler großer Organisator. `cohorts/*.npz` speichert die komplette Normzeitreihe und repräsentative Zustände. Eine kleine Restenergie ist von einem erfolgreichen F und von exakt verschwindender Antwort zu unterscheiden. Die ungesäten Fortsetzungen werden über jeden vollständigen Binärzustand kontrolliert.

![Frühe Ausbreitung](07_early_intervention_spread.png)

## 5. Mikroskopische Endzustände und Frage 5

**epistemic_status: observation**

Für erfolgreiche verzögerte Zweige ergeben sich bei zeitgleichem τ folgende Komponenten-RMS-Distanzen zum gewöhnlichen F: age1_add_f32: 2.62033e-07…0.0130607.

**Antwort auf Frage 5:** Für das erfolgreiche frühe Verzögern auf T=1 sind die inneren Felder **nicht in allen Fällen innerhalb numerischer Präzision ununterscheidbar**. Bei τ=1024 liegen 28/64 RMS-Abstände über10⁻⁵; das obere Niveau von etwa0,013 liegt deutlich über dem float32/float64-Vergleich des gewöhnlichen F (~3,2·10⁻⁷). Beide Masken bleiben korrekt. Der ausgehende Ein-Schritt-RMS der T=1-Endfelder beträgt 1.2003e-08…6.49327e-07. Diese endlichen Zustände werden daher nicht vorschnell als verschiedene stationäre Attraktoren klassifiziert; T=1 wurde entsprechend Auftrag nur bis1024 beobachtet.

![Innere Felder bei gleicher F-Maske](09_delayed_F_microscopic_comparison.png)

Für die eigentlichen späten T=512/10.000-Protokolle wurden insgesamt 0 Erfolge bis 1024 in vier float32-Kohorten gezählt. Wenn kein verspätetes F vorliegt, ist mikroskopische Gleichheit zweier erfolgreicher F-Zustände dort **nicht prüfbar**, statt als Übereinstimmung oder neuer Attraktor ausgegeben zu werden. `mature_field_comparisons.tsv` enthält auch fehlgeschlagene Zweige, explizit mit `exact_F=False`: deren Abstand zum gewöhnlichen F ist kein Vergleich gleicher Phänotypen.

Alle Vergleiche erfolgen bei gleichem post-seeding τ=1024 oder 10.000 mit dem gewöhnlichen F derselben ID und Präzision. Komponenten-RMS, maximale/ mittlere Zell-L2-Abstände, maximale Logitdifferenz und korrekte Readoutmarge bleiben getrennt. Die ersten acht späten Protokolle werden vollständig mit in float64 gereiftem Hintergrund wiederholt; ihre Beobachtungen stehen als eigene Kohorten da. Endliche mikroskopische Differenzen allein sind kein Nachweis verschiedener Attraktoren.

![Präzision und bedingte Kontrollen](08_precision_and_conditional_controls.png)

## 6. Verifikation, Grenzen und Reproduktion

**epistemic_status: observation**

`verification.json`: bestanden=True. T=0 stimmt mit Task33 bitweise überein: alle 64 vollständigen Masken bis 1024, sämtliche Zustände bei 1024 und die ersten acht gespeicherten frühen Felder. Alle Interventionen sind lokal exakt wie spezifiziert. Nullpuls-Kontrollen stimmen mit ungesäter Fortsetzung überein. Periodische Manhattan-Abstände wurden unabhängig per Mehrquellen-Breitensuche und euklidische Abstände über übersetzte Toruskopien geprüft. Readoutprojektion, Originalcheckpoint, Startarrays, Endfelder und alle gespeicherten vollständigen Masken sind geprüft; 1471339 gepaarte Einzelzeitpunkte = 2942678 Binärmasken, 33 SHA-gebundene NPZ-Dateien. Darin enthalten sind die beiden bereits vor Ende des Interventionslaufs ausgewerteten Geometrie-/Lokalisierungsdateien aus den unveränderten Task33-Endpunkten; sie wurden zusammen mit den Primärdateien gehasht. Auch die ursprünglichen späten float32-Einzelschritte und die letzten float64-Schritte sind bitweise kontrolliert. Keine nichtendlichen archivierten Werte oder wissenschaftlichen Ausführungsfehler. Frühere Tasks 20–33: **813 unveränderte Manifest-Einträge**.

Alle 64 vorgesehenen Hintergründe und ersten acht Präzisionsfälle sind vorhanden. Bedingungen und tatsächliche Horizonte werden explizit aufgeführt, einschließlich nicht ausgelöster Zusatzarme. Dichte Langzeitfelder jedes Zweigs wurden vermieden; vollständige Masken/Fehler und Normzeitreihen, alle Starts und Endpunkte sowie die ersten acht repräsentativen 16D-Felder sind gespeichert. Python-Einrückung: zwei Leerzeichen. `environment.json` und `analysis_environment.json` dokumentieren die tatsächlich verwendeten Umgebungen.

Ein anfänglicher reiner Grafikaufruf verwendete eine von der älteren lokalen Matplotlib-Version nicht unterstützte Layout-Option; diese wurde korrigiert. Die getrennte frühe Kartenaufbereitung wurde ergänzt, bevor die abschließende Gesamtgrafik lief. Davon waren keine Simulationen oder Rohdaten betroffen. Eine vorübergehend unterbrochene SSH-Abfrage erforderte keinen Neustart: der persistente tmux-Lauf wurde vollständig abgeschlossen. Neun Abbildungen wurden nach dem Rendern visuell geprüft.

**epistemic_status: inference / uncertainty**

Die ursprüngliche gemeinsame Relaxation und der später beruhigte weiße Hintergrund sind verschiedene Bedingungen für denselben Puls. Ein eventuelles Scheitern im späten Hintergrund ist protokollspezifisch; Ersatz, Dosis und erneuerte Fluktuationen grenzen dies ein. Erfolgreiches T=1-Seeden zeigt allein noch keine Unabhängigkeit vom ursprünglichen Transienten; T=1 ist noch frühes aktives Gewebe. Weder Alterung noch eine Phasengrenze werden aus dem diskreten Altersraster behauptet. Endliche Torusgröße und der Präzisionsboden begrenzen Fernschwanz- und Fixpunktaussagen.

**epistemic_status: speculation**

Ein lokal organisiertes F auf weißem Gewebe kann als endliche stationär wirkende morphogenetische Anregung beschrieben werden. Eine mathematische Lösungsklasse, ein universelles Nukleationsgesetz oder ein absoluter Kompetenzverlust wären weitergehende Hypothesen. Sie wurden hier nicht bewiesen.

Rechen-/Prüfbefehle und Dateiachsen siehe `README.md`. Vollständige lokale Bereitstellung und Serverkopie unter `/home/claus/projects/SymmetricMorpho/34_Localized_Excitations_and_Background_Competence`; beide durch `manifest.sha256` gesichert. Nach Task34 Stopp; keine Seedentfernung und keine automatischen Folgeexperimente.
