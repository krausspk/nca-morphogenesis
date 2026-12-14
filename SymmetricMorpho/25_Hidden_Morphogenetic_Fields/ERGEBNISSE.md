# Task25: Verborgene morphogenetische Felder des F-R1

**Eine gemeinsame PCA konzentriert die beobachtete lokale h-Varianz stark:** PC1–4 erklären 95.85% der Fitvarianz; die Participation Ratio beträgt 2.199. Die exakte Readout-Zerlegung ist numerisch bestätigt. Die F-Regionen haben ähnliche führende2D-Unterräume, der lokale Hintergrund unterscheidet sich deutlich. Das beschreibt statistische Beobachterachsen, keine kausalen dynamischen Moden.

## 1. Gemeinsame Basis und Datenumfang

Genau 32 neue unabhängige Starts, φ=0°, σ=0°, t=0…48 mit allen vollständigen h-/Logitgittern. IDs0…23 definieren eine einzige globale PCA, IDs24…31 werden ohne Refitting angewendet. Fit:24×49×169=198744 gleichgewichtete Zellbeobachtungen im 13×13-Fenster. Ausschließlich ein globaler16D-Mittelwert, keine Standardisierung. Kovarianz mit Populationsnenner, absteigende Eigenwerte, Vorzeichen durch größte absolute Ladung positiv. Keine Basis pro Zeit oder Organismus.

| PC | Varianz % | kumulativ % | Readout a | Anteil Fit-Logitvarianz a²λ % |
|---|---|---|---|---|
| 1 | 64.3772 | 64.3772 | -1.42250 | 97.09036 |
| 2 | 17.0411 | 81.4183 | -0.23679 | 0.71215 |
| 3 | 8.8293 | 90.2476 | -0.56441 | 2.09631 |
| 4 | 5.6059 | 95.8535 | +0.14773 | 0.09118 |
| 5 | 1.5431 | 97.3966 | +0.02648 | 0.00081 |
| 6 | 0.6823 | 98.0789 | -0.06539 | 0.00217 |
| 7 | 0.6177 | 98.6966 | +0.03937 | 0.00071 |
| 8 | 0.3344 | 99.0310 | +0.03001 | 0.00022 |
| 9 | 0.2687 | 99.2998 | -0.05469 | 0.00060 |
| 10 | 0.2450 | 99.5447 | +0.13454 | 0.00330 |
| 11 | 0.1523 | 99.6970 | +0.09069 | 0.00093 |
| 12 | 0.1123 | 99.8093 | +0.03276 | 0.00009 |
| 13 | 0.0692 | 99.8785 | -0.14582 | 0.00110 |
| 14 | 0.0561 | 99.9345 | +0.00984 | 0.00000 |
| 15 | 0.0408 | 99.9753 | -0.01246 | 0.00000 |
| 16 | 0.0247 | 100.0000 | -0.05223 | 0.00005 |

PC1 erklärt 64.38%, PC1–2 81.42%, PC1–3 90.25%. Auf den 8 zurückgehaltenen Organismen erfassen dieselben unveränderten PC1–4 95.86% der dortigen zentrierten Varianz. Dabei wurde ausschließlich die Kovarianz in den festen Achsen ausgewertet, keine neue PCA definiert. Global gibt es nach der vorab festgelegten relativen Gap-Schwelle1e−6 keine beinahe entarteten benachbarten Eigenwerte; kleinster Eigenwert 0.00746355.

## 2. Räumlich-zeitliche Felder

Die Zeitstreifen zeigen PC1–4 als Mittel über alle 8 Testorganismen bei t=0,1,2,3,5,8,12,16,24,32,48. Jede PC behält über alle Panels ihren eigenen symmetrischen Wertebereich um 0. F-Umriss und Seed sind ausschließlich visuelle Overlays. Alle16 Felder sämtlicher32 Organismen und aller 49 Zeiten sind gespeichert. region_test_series.tsv beschreibt F(20 Zellen) und lokalen Hintergrund(149) pro Organismus getrennt; daraus werden keine unabhängigen Zellreplikate konstruiert.

Die Karten zeigen zunächst vom Seed ausgehende lokale Veränderungen, später räumlich abgestufte und regional unterschiedliche Zustände im F und seiner Umgebung. PC1 ist stark readoutparallel; sein negativer Score fördert wegen a1<0 positives Readout. Die übrigen großen PCs enthalten räumliche Kontraste, die im Readout unterschiedlich stark gewichtet werden. Karten können daher Strukturen zeigen, die im binären F-Readout kaum sichtbar sind. Das PCA-Vorzeichen selbst ist Konvention, kein biologisches Vorzeichen einer Aktivierung.

Die annähernd homogenen PC-Farbflächen bei t=0 enthalten den Offset der Startwerte zum zeitübergreifenden globalen Mittelwert μ. Die letzte Zeile zeigt q_parallel aus dem unzentrierten h als PCA-unabhängige Kontrolle, ebenfalls mit einer festen symmetrischen Skala. Dessen Schwarzschwelle ist q_parallel>−b/||w||, nicht generell q_parallel>0.

Die globalen PCs mischen räumliche Unterschiede, zeitliche Veränderungen und Unterschiede zwischen Organismen. PR≈2,2 ist deshalb keine gemessene intrinsische Dimension eines autonomen Attraktors oder ein Nachweis von nur zwei benötigten dynamischen Zustandsvariablen.

## 3. Exakte Readout-Beiträge und frühe Schwärzung

Es gilt z=(h−μ)E, a=wE und b_eff=b+w·μ. Für jede Zelle/Zeit: **logit=b_eff+Σaₖzₖ**. Die Beiträge sind vorzeichenbehaftet; λₖ ist davon eine andere Größe. aₖ²λₖ beschreibt lediglich den Anteil der Logitvarianz im gepoolten Fitdatensatz, wo die PCs unkorreliert sind; dies ist keine kausale Wichtigkeit und keine entsprechende Zerlegung der Testvarianz bei korrelierten Test-PCs.

Readout-Bias b=-1.002598, effektive konstante Baseline b_eff=-5.361478, ||w||=1.575439. PC1 trägt hier 97.09% der gepoolten Fit-Logitvarianz, trotz eines h-Varianzanteils von 64.38%. Niedrigvariante PCs werden in der exakten Summe behalten und dürfen wegen kleiner Varianz nicht als dynamisch oder kausal unwichtig verworfen werden.

Numerik über alle Fit-/Testzustände: maximale h-Rekonstruktionsabweichung 8.88e-15; Logitabweichung 3.93e-06. Aus gespeicherten float32-Scores/Beiträgen: h≤2.6e-07, Logit≤4.65e-06. Kein Schwarz/Weiß-Unterschied zur Originalschwelle logit>0. Die PCA-unabhängige Kontrolle q_parallel=(w/||w||)·h reproduziert b+||w||q_parallel mit maximal 3.93e-06 Abweichung; q_parallel und orthogonale Norm sind ebenfalls gespeichert.

**Task24-Beobachtung auf den neuen Daten:** In 32/32 Starts wird (0,+1) bei 2 schwarz und in 32/32 ist es die einzige erste Zelle des gesamten576er-Grids. Alle32 bilden bei 48 das exakte F; erstmalige exakte F-Bildung zwischen 27 und 28 (Median 27). Es wird keine Stabilität über 48 behauptet.

Für die 8 Testorganismen steigt der mittlere Logit oben von -0.322 bei 1 auf +0.906 bei 2 (Δ=+1.228). Die größten mittleren signed PC-Änderungen sind:

| PC | Δ Beitrag1→2 Mittel ± SD |
|---|---|
| 1 | +1.029021 ± 0.019064 |
| 3 | +0.248465 ± 0.004450 |
| 2 | -0.091137 ± 0.002822 |
| 4 | +0.031271 ± 0.000465 |
| 13 | +0.009339 ± 0.000496 |
| 10 | +0.008359 ± 0.000406 |

Die konstante Baseline ändert sich dabei exakt um 0. Summe aller 16 Beitragsänderungen ist die Logitänderung; dies erklärt das Überschreiten algebraisch, nicht die Entstehung der PCs durch den nichtlinearen NCA-Schritt.

| Zelle | t | Logit Mittel | PC1 | PC2 | PC3 | Rest PC4–16 | b_eff |
|---|---|---|---|---|---|---|---|
| Seed | 0 | -1.841 | +4.869 | +0.055 | -1.205 | -0.199 | -5.361 |
| Seed | 1 | -3.581 | +3.623 | -0.314 | -1.258 | -0.270 | -5.361 |
| Seed | 2 | -5.578 | +2.075 | -0.655 | -1.310 | -0.328 | -5.361 |
| Seed | 3 | -7.276 | +0.716 | -0.915 | -1.355 | -0.360 | -5.361 |
| oben | 0 | -1.035 | +5.023 | +0.488 | -1.143 | -0.041 | -5.361 |
| oben | 1 | -0.322 | +5.633 | +0.427 | -1.002 | -0.019 | -5.361 |
| oben | 2 | +0.906 | +6.663 | +0.336 | -0.754 | +0.023 | -5.361 |
| oben | 3 | +2.520 | +8.005 | +0.197 | -0.398 | +0.078 | -5.361 |
| unten | 0 | -0.983 | +5.056 | +0.489 | -1.123 | -0.044 | -5.361 |
| unten | 1 | -1.017 | +5.079 | +0.400 | -1.070 | -0.064 | -5.361 |
| unten | 2 | -1.302 | +4.898 | +0.265 | -1.006 | -0.098 | -5.361 |
| unten | 3 | -2.003 | +4.326 | +0.104 | -0.931 | -0.140 | -5.361 |
| links | 0 | -0.961 | +5.076 | +0.486 | -1.116 | -0.045 | -5.361 |
| links | 1 | -0.789 | +5.426 | +0.283 | -1.050 | -0.086 | -5.361 |
| links | 2 | -0.720 | +5.764 | +0.020 | -0.995 | -0.147 | -5.361 |
| links | 3 | -0.815 | +5.971 | -0.270 | -0.937 | -0.218 | -5.361 |
| rechts | 0 | -1.000 | +5.045 | +0.483 | -1.124 | -0.043 | -5.361 |
| rechts | 1 | -1.115 | +4.967 | +0.352 | -1.027 | -0.045 | -5.361 |
| rechts | 2 | -1.458 | +4.725 | +0.136 | -0.903 | -0.054 | -5.361 |
| rechts | 3 | -2.350 | +4.036 | -0.168 | -0.775 | -0.081 | -5.361 |

Die Tabelle verwendet das ursprüngliche Seed-Kreuz aus Task24. Die Readout-Figur zeigt zusätzlich ausdrücklich die erste schwarze Zelle(0,+1) und deren vier tatsächliche direkte Nachbarn: Seed darunter(0,0), darüber(0,+2), links(−1,+1), rechts(+1,+1). Deren vollständige Reihen stehen in first_cell_neighbor_series.tsv und first_cell_delta_1_2.tsv. Die drei zusätzlich dargestellten Zellreihen wurden ausschließlich aus gespeicherten Feldern extrahiert; keine neuen Rollouts oder PCA-Fits.

### Alle20 Test-F-Pixel an ihrer eigenen Schwellenüberschreitung

Je Organismus wird zuerst sein eigener first_on bestimmt und dessen vorige/erste positive Beiträge ausgewertet; erst danach wird über 8 Organismen gemittelt. Die folgenden dominanten signed Beiträge sind Maxima/Minima der so gemittelten Beiträge, kein Ranking kausaler PCs. first_crossings.tsv enthält alle 16 Beiträge vor/nach Crossing einschließlich der 3 stärksten positiven/negativen Beiträge je Einzelorganismus.

| Pixel | (u,v) | first Median [Min–Max] | größter positiver Beitrag | größter negativer Beitrag | größter positiver Δ-Beitrag | Logit davor→danach |
|---|---|---|---|---|---|---|
| 1 | (-4,4) | 22.5 [22–23] | PC1: +5.106 | PC6: -0.026 | PC1: +2.171 | -1.123→+1.375 |
| 2 | (-3,4) | 17 [17–17] | PC1: +6.258 | PC12: -0.013 | PC1: +2.345 | -1.092→+1.720 |
| 3 | (-2,4) | 14 [13–14] | PC1: +6.608 | PC3: -0.022 | PC1: +1.824 | -0.703→+1.509 |
| 4 | (-1,4) | 12 [11–13] | PC1: +5.986 | PC3: -0.210 | PC1: +0.888 | -0.528→+0.562 |
| 5 | (0,4) | 17 [16–18] | PC1: +5.922 | PC6: -0.019 | PC1: +1.998 | -1.238→+1.140 |
| 6 | (1,4) | 13 [12–13] | PC1: +6.144 | PC3: -0.199 | PC1: +1.173 | -0.668→+0.777 |
| 7 | (2,4) | 16.5 [16–17] | PC1: +6.362 | PC6: -0.018 | PC1: +1.840 | -0.663→+1.502 |
| 8 | (3,4) | 23 [22–23] | PC1: +4.979 | PC4: -0.053 | PC1: +1.561 | -0.891→+0.791 |
| 9 | (-4,3) | 24 [23–25] | PC1: +6.148 | PC2: -1.060 | PC1: +0.668 | -0.381→+0.244 |
| 10 | (-4,2) | 26 [25–26] | PC1: +4.844 | PC4: -0.176 | PC1: +1.842 | -0.746→+1.064 |
| 11 | (-4,1) | 17 [17–18] | PC1: +5.023 | PC6: -0.014 | PC1: +1.310 | -0.887→+0.761 |
| 12 | (-3,1) | 11 [10–11] | PC1: +6.185 | PC3: -0.187 | PC1: +1.259 | -0.497→+1.127 |
| 13 | (-2,1) | 6 [6–7] | PC1: +6.256 | PC3: -0.619 | PC1: +1.032 | -0.557→+0.748 |
| 14 | (-1,1) | 3 [3–4] | PC1: +6.216 | PC3: -0.815 | PC1: +0.920 | -0.659→+0.468 |
| 15 | (0,1) | 2 [2–2] | PC1: +6.663 | PC3: -0.754 | PC1: +1.029 | -0.322→+0.906 |
| 16 | (1,1) | 5 [4–5] | PC1: +6.412 | PC3: -0.727 | PC1: +0.918 | -0.351→+0.786 |
| 17 | (-4,0) | 14 [14–16] | PC1: +5.538 | PC3: -0.153 | PC1: +0.335 | -0.298→+0.186 |
| 18 | (-4,-1) | 16 [16–16] | PC1: +5.987 | PC3: -0.133 | PC1: +1.104 | -0.465→+0.853 |
| 19 | (-4,-2) | 21 [20–21] | PC1: +5.671 | PC7: -0.026 | PC1: +1.322 | -0.446→+1.122 |
| 20 | (-4,-3) | 27 [26–28] | PC1: +4.506 | PC6: -0.044 | PC1: +1.135 | -0.849→+0.432 |

## 4. Regionale Unterräume: gepoolt und nach Variationsquelle getrennt

Vor Auswertung festgelegte, disjunkte Regionen: früh im mittleren Balken {(-1,+1),(0,+1),(+1,+1)}; restlicher mittlerer Balken {(-4,+1),(-3,+1),(-2,+1)}; übrige14 F-Zellen (oberer Balken und Stamm ohne doppelte Zählung);149 lokale Hintergrundzellen einschließlich Seed. Die exakten Koordinaten und Nenner stehen in results.json. Die frühe Auswahl stammt aus der vorangegangenen Task24 und wurde nicht anhand dieser Testorganismen angepasst.

| Region | Zellen | gepoolte Beobachtungen | PR gepoolt | zeitlicher Anteil % | Organismusanteil % | räumlicher Anteil % |
|---|---|---|---|---|---|---|
| early_middle | 3 | 3528 | 1.598 | 72.123 | 0.230 | 27.647 |
| remaining_middle | 3 | 3528 | 1.344 | 77.609 | 0.257 | 22.133 |
| upper_and_stem | 14 | 16464 | 1.517 | 81.249 | 0.495 | 18.255 |
| background | 149 | 175224 | 2.570 | 65.114 | 0.270 | 34.617 |

Die Populationskovarianz zerfällt exakt in: zeitliche Variation der über Organismen gemittelten Trajektorie bei festgehaltener Zelle; Variation zwischen Organismen bei festgehaltener Zelle UND Zeit; Unterschiede der über Zeit/Organismen gemittelten Zellzustände. Die zweite Komponente enthält auch Organismus×Zeit-Wechselwirkungen, keine reine dauerhafte Organismusachse. Komponenten-PR und Spektren stehen getrennt in local_subspaces.tsv/regional_eigenvalues.tsv. Eine höhere PR einer Komponente mit sehr kleiner Spur wird nicht als stärkere Dynamik interpretiert.

| Region A | Region B | Hauptwinkel1/2 (k=2) | Projektorüberlappung |
|---|---|---|---|
| early_middle | remaining_middle | 5.07° / 10.19° | 0.980 |
| early_middle | upper_and_stem | 6.56° / 17.53° | 0.948 |
| early_middle | background | 40.49° / 63.27° | 0.390 |
| remaining_middle | upper_and_stem | 4.42° / 15.87° | 0.960 |
| remaining_middle | background | 38.89° / 64.69° | 0.394 |
| upper_and_stem | background | 37.04° / 57.97° | 0.459 |

Die führenden2D-Unterräume der drei F-Regionen sind ähnlich (Hauptwinkel ungefähr4–18°), jene zum Hintergrund deutlich verschieden (ungefähr37–65°). Alle betrachteten gepoolten zweiten Eigenwerte bestehen die vorab definierte Effektivvarianzschwelle. Unterschiedliche gepoolte Unterräume können unterschiedliche Mischungen von Zeitverläufen/räumlichen Zuständen widerspiegeln; sie beweisen keine unabhängigen regionalen Rechenmodule.

Numerische/strukturelle Entartungen werden pro regionalem Spektrum dokumentiert. Besonders die räumliche Komponente einer3-Zellen-Region hat Rang höchstens2; die verbleibenden Eigenrichtungen sind entsprechend nicht interpretierbar. Principal angles werden nur für k=2 der gepoolten regionalen Kovarianzen berichtet, keine 169 per-Zell-PCAs und keine zusätzlichen k-/Regionensuchen.

## 5. Offene kausale Fragen und Budget

Die lineare Darstellung macht gemeinsame räumlich-zeitliche Strukturen und ihre direkte Projektion auf das Readout sichtbar. Sie zeigt nicht, welche nichtlinearen Rückkopplungen ein Feld erzeugen, welche PCs für die Morphogenese notwendig sind oder ob niedrige Varianz eine wichtige latente Steuergröße verbirgt. Auch die genaue Schwärzungsreihenfolge ist eine beobachtete Korrelation. **PCA-Varianz ≠ Readout-Wichtigkeit ≠ kausale Bedeutung.** Keine Zustands-/Kanalinterventionen, mechanistischen Ablationen oder neuen Prädiktoren wurden durchgeführt.

Exakt32 Rollouts bis 48 auf physischer GPU1, Simulations-/Speicherzeit 2.882s, unveränderter Original-Checkpoint 09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc. Alle vollständigen h-/Logitgitter und t=0 liegen vor, θ in jedem Schritt bitgleich, Modellgewichte vor/nachher bitgleich. Keine σ10-Kontrolle, längeren Rollouts, NCA-Trainings oder neuen MLP-Probes. PCA aus 24 Fitorganismen, gehaltene8 ohne Neufit; alle gewählten Regionen/Seeds/Skalenregeln vorab dokumentiert. Alte Aufgaben unverändert.

![Gemeinsame PC-Felder über Zeit](pc_time_fields.png)

![Frühe Readout-Beiträge](early_readout_contributions.png)

![Spektren und regionale Unterräume](spectra_subspaces.png)

**Pilot abgeschlossen. Vollständig STOPP; keine automatische Folgeaufgabe.**
