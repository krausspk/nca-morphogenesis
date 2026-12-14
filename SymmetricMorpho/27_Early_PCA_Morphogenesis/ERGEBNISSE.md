# Task27: Beginn der F-Morphogenese im festen PCA-Raum

**Frühes Muster:** Der Beginn des mittleren Balkens lässt sich als gerichtete, räumlich versetzte Entwicklung weniger beobachteter Felder beschreiben. In dieser Basis ist die readoutfördernde PC1-Bewegung ein **Fallen von z1**, weil a1<0. PC3 unterstützt die frühe Logitzunahme, PC2 wirkt in der algebraischen Summe meist dagegen. Das ist keine kausale Zerlegung des nichtlinearen Update-Schritts.

## Daten, feste Basis und Reichweite

32 neue unabhängige Organismen, Pose0°,σ0°, Original-F-R1 (Task20, Update2500), exakt t=0…6. Unveränderte globale PCA aus Task25, kein Neufit und keine Frühzeit-PCA. Hauptkarten/Statistiken über alle 32 Organismen; Streuung ist Stichproben-SD über Organismen, keine Zell-Pseudoreplikation. Für spätere Crossings der 20 Zielzellen werden ausschließlich vorhandene8 gehaltene Task25-Organismen benutzt. Diese historische Ergänzung wird nicht als Verlängerung oder als neue Replikation der 32er-Kohorte ausgegeben.

Die algebraische Prüfung auf allen frühen Vollgittern liefert max|Δh|=4.44e-15, max|ΔLogit|=1.89e-06, keine binären Abweichungen. Globaler Mittelwert und Vorzeichen unverändert; homogene Offsets bei 0 stammen aus der zeitübergreifenden Zentrierung. Die Prädiktor-Standardisierung ist davon getrennt und ändert die PCA-Felder nicht.

## A. Frühe Felder und gerichtete Balkenbildung

Alle 32 Starts bleiben bis 1 weiß und zeigen bei 2 ausschließlich A=(0,+1) schwarz. Danach wird zuerst die linke Nachbarzelle(−1,+1), später die rechte(+1,+1) und die weiter linke(−2,+1) sichtbar. Die Entwicklung ist räumlich asymmetrisch, nicht einfach eine nur nach links laufende oder überall gleich schnelle Front.

| Balken u, v=+1 | bis 6 aktiviert /32 | first_on Median [Min–Max] beobachtet | Median argmax z1 in 0…6 | Median argmin z1 | kleinstes Δz1: Median Übergang | min. mittleres Δz1 |
|---|---|---|---|---|---|---|
| -4 | 0 | bis 6 unbeobachtet | 6.0 | 0.0 | 0.0→1.0 | +0.064 |
| -3 | 0 | bis 6 unbeobachtet | 6.0 | 0.0 | 0.0→1.0 | +0.070 |
| -2 | 25 | 6.0 [6–6] | 3.0 | 6.0 | 5.0→6.0 | -0.559 |
| -1 | 32 | 3.0 [3–4] | 1.0 | 6.0 | 5.0→6.0 | -1.792 |
| 0 | 32 | 2.0 [2–2] | 0.0 | 6.0 | 3.0→4.0 | -1.013 |
| 1 | 32 | 5.0 [4–5] | 2.0 | 6.0 | 5.0→6.0 | -1.079 |

Die Maxima von z1 liegen typischerweise bei 0 an A, bei 1 links davon, bei 2 rechts und bei 3 an(−2,+1). Das ist eine kleine anfängliche Gegenbewegung vor dem späteren Fallen und **kein** universelles PC1-Maximum-Schwellenkriterium. Bei u=−3/−4 liegt das Maximum am rechten Fensterrand6; ein eigentlicher Gipfel ist dort nicht beobachtet. Auch die Minima mehrerer aktiver Zellen bei 6 sind randzensiert. Bei diesen Grenzen darf keine vollständige laufende Welle mit gemessener Geschwindigkeit behauptet werden.

Δz1 und Δz3 machen lokale, mit Verzögerung räumlich weiterreichende Veränderungen deutlicher sichtbar als die absolut zentrierten Felder. Vor der Schwarzschwelle existieren bereits kleine Feldänderungen. Zunahme von z2 kann einem positiven Readout vorangehen, ist bei a2<0 aber selbst ein negativer Beitrag. Ein solches Vorläufersignal ist weder ein eigener universeller Schwellwert noch ein Beweis kausaler Vorbereitung der Figur. Mittelwert- und SD-Karten sowie Inkremente und deren SD liegen vollständig vor.

Bei den bis 6 noch nicht aktiven Balkenzellen u=−3/−4 steigt z1 im Mittel während des ganzen Fensters: Dort ist der Index des kleinsten Inkrements kein wirkliches „stärkstes Fallen“. An A wechselt der Mittelwert von z3 erst bei 4 und von z2 erst bei 5 das Vorzeichen, also nach first_on=2. Frühere Amplitudenänderung und später Vorzeichenwechsel sind verschiedene Beobachtungen. Der obere Balken ist in 0…6 noch keine vollständige vorgezeichnete F-Struktur; die markierte empfindliche Zelle(−1,+4) bleibt in allen 32 Starts bis 6 weiß (Task24-Referenz-first_on=12). Ihre Feldwerte sind in early_cell_series.tsv enthalten.

## B. Warum A bei 2 die Readoutschwelle überschreitet — exakt algebraisch

a1=-1.422497, a2=-0.236792, a3=-0.564409; b_eff=-5.361478. Für die 32 neuen Starts steigt A im Mittel von Logit -0.272 bei 1 auf +0.977 bei 2. Es gilt exakt Δℓ=Δc1+Δc2+Δc3+ΔRest; die Baseline ändert sich um 0.

| Seednachbar | Schritt | Δz1 | Δz2 | Δz3 | Δc1 | Δc2 | Δc3 | ΔRest | Δℓ |
|---|---|---|---|---|---|---|---|---|---|
| above | 0→1 | -0.4362 | +0.2547 | -0.2536 | +0.6206 | -0.0603 | +0.1432 | +0.0226 | +0.7260 |
| above | 1→2 | -0.7349 | +0.3830 | -0.4456 | +1.0454 | -0.0907 | +0.2515 | +0.0425 | +1.2487 |
| below | 0→1 | -0.0134 | +0.3754 | -0.0930 | +0.0191 | -0.0889 | +0.0525 | -0.0199 | -0.0371 |
| below | 1→2 | +0.1302 | +0.5720 | -0.1141 | -0.1852 | -0.1354 | +0.0644 | -0.0329 | -0.2891 |
| left | 0→1 | -0.2389 | +0.8488 | -0.1136 | +0.3399 | -0.2010 | +0.0641 | -0.0399 | +0.1631 |
| left | 1→2 | -0.2366 | +1.1023 | -0.0978 | +0.3365 | -0.2610 | +0.0552 | -0.0610 | +0.0697 |
| right | 0→1 | +0.0535 | +0.5610 | -0.1692 | -0.0761 | -0.1328 | +0.0955 | -0.0018 | -0.1153 |
| right | 1→2 | +0.1797 | +0.9239 | -0.2157 | -0.2556 | -0.2188 | +0.1217 | -0.0106 | -0.3633 |

An A ist der positive Beitrag des fallenden z1 bereits0→1 am stärksten;1→2 liefert er ungefähr+1,045 Logiteinheiten, PC3 ungefähr+0,252, PC2 ungefähr−0,091 und der Rest+0,043. Unterhalb/rechts des Seeds ist Δc1 im zweiten Schritt negativ; links ist Δc1 positiv, wird aber stark durch Δc2 kompensiert. Das beschreibt die unterschiedliche Readoutprojektion der gemessenen Zustandsänderungen. Es erklärt noch nicht, warum der Update-MLP genau diese h-Änderungen produziert.

Für A, die folgenden Balkenzellen und alle vier Seednachbarn liegen z1/z2/z3, signed Beiträge und Logits als Einzelorganismusreihen und Mittel±SD vor. bar_crossings.tsv zerlegt den eigenen ersten Crossing-Schritt nur dort, wo er bis 6 tatsächlich beobachtet ist (A32/32, links32/32, rechts32/32, weiter links25/32); fehlende Ereignisse werden nicht auf 6 gesetzt.

### Vier unmittelbare Seednachbarn bei 0/1/2

| Nachbar | t | (z1,z2,z3) Mittel | Logit Mittel ± SD |
|---|---|---|---|
| above | 0 | (-3.547, -2.038, +1.984) | -0.998 ± 0.059 |
| above | 1 | (-3.983, -1.783, +1.730) | -0.272 ± 0.076 |
| above | 2 | (-4.718, -1.400, +1.284) | +0.977 ± 0.099 |
| below | 0 | (-3.544, -2.062, +1.978) | -0.990 ± 0.070 |
| below | 1 | (-3.558, -1.687, +1.885) | -1.027 ± 0.072 |
| below | 2 | (-3.427, -1.115, +1.771) | -1.317 ± 0.078 |
| left | 0 | (-3.545, -2.029, +1.992) | -1.004 ± 0.084 |
| left | 1 | (-3.784, -1.181, +1.878) | -0.841 ± 0.098 |
| left | 2 | (-4.021, -0.078, +1.780) | -0.771 ± 0.109 |
| right | 0 | (-3.537, -2.055, +1.995) | -1.013 ± 0.073 |
| right | 1 | (-3.483, -1.494, +1.826) | -1.129 ± 0.092 |
| right | 2 | (-3.304, -0.571, +1.610) | -1.492 ± 0.130 |

## C. Alle 20 F-Zellen: Brücke zu den Task24-Aktivierungszeiten

Die folgende Tabelle benutzt ausdrücklich die sigma0-Mediane aus Task24 als **feste Referenzzeiten**, ausgewertet in den 8 vorhandenen Task25-Testorganismen. Ein Task24-Median muss dort nicht mit dem first_on jedes einzelnen Organismus zusammenfallen. Deshalb werden ergänzend tatsächliche organismusspezifische Crossings getrennt ausgewertet; keine erfundenen t>6-Werte der neuen Kohorte. Mittelwerte hier über 8 historische Organismen; alle SD/Einzelwerte in TSV.

| Pixel | (u,v) | Task24 t_on | z bei t_on−1 | z bei t_on | Δz | z bei t_on+1 |
|---|---|---|---|---|---|---|
| 1 | (-4,4) | 23 | (-2.81, -0.61, -1.93) | (-4.42, -0.06, -2.58) | (-1.61, +0.55, -0.66) | (-5.96, +0.59, -3.14) |
| 2 | (-3,4) | 17 | (-2.75, -1.10, +0.04) | (-4.40, -0.73, -0.79) | (-1.65, +0.38, -0.83) | (-6.54, -0.17, -1.71) |
| 3 | (-2,4) | 14 | (-3.62, -0.93, +0.62) | (-5.04, -0.44, -0.18) | (-1.42, +0.49, -0.80) | (-6.81, +0.26, -1.14) |
| 4 | (-1,4) | 12 | (-3.47, -0.91, +1.00) | (-4.12, -0.36, +0.49) | (-0.65, +0.54, -0.51) | (-4.78, +0.35, -0.09) |
| 5 | (0,4) | 17 | (-2.89, -1.06, +0.18) | (-4.36, -0.79, -0.52) | (-1.47, +0.27, -0.70) | (-6.29, -0.35, -1.30) |
| 6 | (1,4) | 13 | (-3.59, -0.83, +0.89) | (-4.44, -0.26, +0.26) | (-0.85, +0.57, -0.62) | (-5.38, +0.52, -0.48) |
| 7 | (2,4) | 16 | (-2.68, -1.44, +0.60) | (-3.79, -1.12, +0.00) | (-1.11, +0.31, -0.59) | (-5.24, -0.61, -0.69) |
| 8 | (3,4) | 23 | (-2.57, -1.29, -1.30) | (-3.66, -0.79, -1.71) | (-1.10, +0.50, -0.40) | (-4.70, -0.23, -2.05) |
| 9 | (-4,3) | 24 | (-3.91, +4.25, -0.72) | (-4.39, +4.51, -0.76) | (-0.47, +0.27, -0.04) | (-4.89, +4.65, -0.79) |
| 10 | (-4,2) | 26 | (-2.27, -1.31, -2.51) | (-3.57, -0.72, -2.69) | (-1.30, +0.59, -0.18) | (-4.82, -0.15, -2.82) |
| 11 | (-4,1) | 18 | (-3.13, -1.55, -0.85) | (-4.21, -1.18, -1.48) | (-1.07, +0.38, -0.63) | (-5.35, -0.64, -2.07) |
| 12 | (-3,1) | 11 | (-3.53, -1.84, +0.88) | (-4.46, -1.70, +0.26) | (-0.93, +0.14, -0.62) | (-5.86, -1.42, -0.49) |
| 13 | (-2,1) | 6 | (-3.48, -1.95, +1.67) | (-4.02, -1.90, +1.31) | (-0.54, +0.05, -0.36) | (-5.05, -1.73, +0.74) |
| 14 | (-1,1) | 3 | (-3.60, -1.96, +1.86) | (-4.13, -1.86, +1.57) | (-0.53, +0.10, -0.29) | (-5.13, -1.62, +1.04) |
| 15 | (0,1) | 2 | (-3.96, -1.81, +1.78) | (-4.68, -1.42, +1.34) | (-0.72, +0.38, -0.44) | (-5.63, -0.83, +0.71) |
| 16 | (1,1) | 5 | (-3.97, -1.95, +1.59) | (-4.70, -1.81, +1.18) | (-0.73, +0.14, -0.41) | (-5.78, -1.52, +0.61) |
| 17 | (-4,0) | 15 | (-3.78, -0.39, +0.48) | (-3.99, -0.09, +0.13) | (-0.20, +0.30, -0.35) | (-4.17, +0.16, -0.23) |
| 18 | (-4,-1) | 16 | (-3.43, -1.17, +0.65) | (-4.21, -0.93, +0.24) | (-0.78, +0.24, -0.42) | (-5.15, -0.55, -0.24) |
| 19 | (-4,-2) | 20 | (-2.57, -0.94, +0.02) | (-3.38, -0.84, -0.39) | (-0.81, +0.10, -0.41) | (-4.39, -0.64, -0.85) |
| 20 | (-4,-3) | 27 | (-2.48, -0.32, -1.29) | (-3.29, -0.16, -1.59) | (-0.81, +0.17, -0.29) | (-4.11, +0.08, -1.86) |

Ein eigener Crossing-Vergleich dieser8 historischen Organismen zeigt: z1 fällt an allen 160 F-Erstcrossings. Ein z2-Vorzeichenwechsel tritt aber nur in durchschnittlich3,125% der F-Crossings auf, bei z3 in 14,375%. Ein universeller PC2-Vorzeichenwechsel ist damit nicht zu sehen. Diese Prozentsätze wurden erst je Organismus und dann über 8 gemittelt.

| Historische Kontrollgruppe | z1 fällt, Anteil Mittel ± SD | z2 wechselt Vorzeichen | z3 wechselt Vorzeichen |
|---|---|---|---|
| F_actual_crossing | 1.0000 ± 0.0000 | 0.0312 | 0.1437 |
| background_transient_crossing | 1.0000 ± 0.0000 | 0.0750 | 0.1625 |
| background_never_on_matched_reference_times | 0.0570 ± 0.0026 | 0.0238 | 0.0367 |

Das Fallen von z1 ist **nicht F-spezifisch**: Es tritt auch bei sämtlichen vorübergehenden Hintergrund-Erstcrossings auf. Diese Zellen sind bei 48 wieder weiß; nur Stabilität bis zum Beobachtungsende wird damit beurteilt. Nie schwarze Hintergrundzellen werden an denselben unterschiedlichen Task24-Referenzzeiten verglichen (nicht an erfundenen Crossings). Dort fällt z1 nur bei etwa 5,7% der Zell-Zeit-Beobachtungen. Die Kontrollgruppen besitzen unterschiedliche Positions-/Ereignisverteilungen; dies sind keine kausalen oder exakt zeit-/positionsgematchten Tests.

## D. Kleine Vorhersageprüfung t=1→2

Vier vorab festgelegte logistische Modelle, Inputs ausschließlich derselben Zelle bei 1. Organismus-Split16 Fit/8 Validation/8 Test; keine Optimierung anhand Validation/Test, feste L2=0,01 und Scoregrenze0,5. Fitfeature-Standardisierung nur aus 16 Fitorganismen. Klassenbalancierte Lossgewichte verhindern Dominanz der weißen Klasse; die Scores sind deshalb **keine kalibrierten Wahrscheinlichkeiten** der seltenen Schwarzereignisse.

| Modell | ROC-AUC | Average precision | Balanced accuracy | Precision | Recall | F1 | Falsche Positive/Organismus |
|---|---|---|---|---|---|---|---|
| all_white | 0.5000 ± 0.0000 | 0.0059 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| z1 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9981 ± 0.0015 | 0.6875 ± 0.2588 | 1.0000 ± 0.0000 | 0.7917 ± 0.1725 | 0.6250 ± 0.5175 |
| z1_z2 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9981 ± 0.0015 | 0.6875 ± 0.2588 | 1.0000 ± 0.0000 | 0.7917 ± 0.1725 | 0.6250 ± 0.5175 |
| z1_z2_z3 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9993 ± 0.0014 | 0.8750 ± 0.2315 | 1.0000 ± 0.0000 | 0.9167 ± 0.1543 | 0.2500 ± 0.4629 |
| c1_c2_c3 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9993 ± 0.0014 | 0.8750 ± 0.2315 | 1.0000 ± 0.0000 | 0.9167 ± 0.1543 | 0.2500 ± 0.4629 |

Bei jedem Testorganismus ist genau ein Pixel unter 169 bei 2 schwarz. „Alles weiß“ erreicht deshalb schon99,41% gewöhnliche Accuracy, aber Recall0 und Balanced Accuracy0,5; gewöhnliche Accuracy allein ist hier irreführend. Bereits z1 ordnet A in allen 8 Testorganismen an Rang1 (AUC/AP=1). Die feste0,5-Grenze liefert jedoch zusätzliche falsche Positive: mittlere Precision0,6875 mit z1,0,875 mit z123. Drei Felder verbessern in diesem kleinen Test die Abgrenzung, ohne die ohnehin perfekte Rangordnung zu verbessern.

c123 und z123 sind nach Fitstandardisierung bis auf Vorzeichen dieselbe invertierbare Darstellung: Ihre Scores unterscheiden sich maximal 1.78e-15. Das ist kein unabhängiger zusätzlicher Informationsgewinn der Beiträge. Die beiden anderen PC-Kombinationen werden ebenfalls vollständig berichtet; kein bestes Modell anhand Test ausgewählt.

Die Prüfung betrifft ausschließlich eine frühe einzelne Schwarzstelle bei fester Pose0°/σ0°. Sie belegt weder Vorhersage des ganzen F noch Orientierungsgeneralisierung, Positionsdekodierung, einen kausalen PC1-Mechanismus oder spätere Schwärzungswellen. Acht gehaltene Testorganismen und eine gemeinsame geometrische Bedingung begrenzen die Generalisierung.

## Drei Interpretationsebenen

**A — Beobachtete Feldmuster:** Reproduzierbare lokale Änderungen beginnen am Seedumfeld und erreichen benachbarte Balkenzellen zu unterschiedlichen Zeiten. Links und rechts sind nicht symmetrisch; innerhalb0…6 sieht man den Beginn einer gerichteten Entwicklung, keine vollständig rekonstruierte Frontdynamik.

**B — Exakte algebraische Readout-Zerlegung:** Vorzeichen und Summe aₖzₖ erklären quantitativ, weshalb die beobachteten h-Zustände die schwarze Schwelle überschreiten. Global-PC1 fällt dabei typischerweise; PC2 muss nicht sein Vorzeichen wechseln, und ähnliche Crossing-Muster existieren im transient schwarzen Hintergrund.

**C — Mechanistische Hypothesen:** Die Kopplung der verborgenen Felder könnte eine gerichtete Verstärkung/Verschiebung im Seedumfeld erzeugen. Diese Analyse bestimmt aber weder die kausalen Beiträge der Wahrnehmungs-/MLP-Terme noch natürliche Eigenmoden oder die Notwendigkeit einzelner PCs. Es gibt hier keine neue Intervention und kein Zerlegen des Update-Mechanismus. Task26 ist kein Ersatz für einen solchen Nachweis pro beobachtetem frühen Feld.

Budget und Kontrolle: genau 32 neue Rollouts bis 6, 0.974s auf physischer GPU1,32 eindeutige Startzustände mit Seeds271000…271031. Winkel in jedem Schritt bitgleich, Checkpoint/Basis unverändert. Keine 32→64-Erweiterung,σ10-Kontrolle oder PCA-Neufits. Historische Daten nur lesend benutzt; Originalaufgaben unverändert. Vollständige Rohdaten, alle Karten/SD/Inkremente, Crossing- und Prädiktortabellen sind gespeichert.

![Frühe Felder und Streuung](early_field_mean_sd.png)

![Inkremente und signed Beiträge](increments_readout_maps.png)

![Balkenzellen über Zeit](middle_bar_traces.png)

![Readout und Asymmetrie](readout_asymmetry.png)

![Einfache Prädiktoren](simple_prediction.png)

**Task27 abgeschlossen. Keine automatische Folgeaufgabe.**
