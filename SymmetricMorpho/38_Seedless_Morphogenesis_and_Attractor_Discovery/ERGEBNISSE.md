# Task38 — Seedlose Entwicklung und alternative Morphologien

**Ergebnis:** Kein exaktes vollständiges F und keine exakte Vereinigung mehrerer vollständiger F-Masken wurde im untersuchten Screening oder in den ausgewählten float64-Wiederholungen beobachtet. Stärkeres Start-Rauschen erzeugt jedoch häufig ausgedehnte Streifenmuster. Viele davon erfüllen im strengeren float64-Test bis t=10000 noch kein Stationaritätskriterium. **Binärmaskenklassen sind keine nachgewiesenen Attraktoren.**

## 1. Versuchsrahmen und vollständige Kohorten

**epistemic_status: observation**

Unverändertes Task20 F-R1, SteerableNCA B, Update2500; SHA-256 `09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`. Originale deterministische synchrone Regel, θ=0 überall, 24×24 periodisches Gitter, 16 Komponenten und ursprünglicher linearer Readout. Task35 W/F₀ sind unveränderte Referenzen. Keine Gewichtsänderung, kein Training, kein expliziter Organizer, keine koordinatenabhängige Zellenauswahl und kein Rauschen während der Entwicklung. Frühere Tasks und das Manuskript bleiben unverändert.

Alle **1024 Pflichtstarts** und zusätzlich **96 vorab eingeplante W-zentrierte Starts** wurden ausgeführt: acht gaußsche Amplituden mit je64 Replikaten; fünf sekundäre Verteilungsfamilien mit drei Amplituden und je32 Replikaten; zwei geklippte Kontrollen mit je16 gepaarten Replikaten. Alle1120 Starts bleiben archiviert, einschließlich fehlgeschlagener F-Bildung und offener Dynamik.

Die 64 standardisierten gaußschen Felder werden über σ hinweg wiederverwendet. Replikate sind unabhängig, σ-Bedingungen desselben Replikats gepaart. Auch innerhalb der sekundären Familien werden standardisierte Felder über σ gepaart; verschiedene Familien besitzen getrennte Seedbereiche. Die geklippten Kontrollen nutzen die ersten16 Primärreplikate bei σ=2 und4. `runs_plan.json` enthält Reihenfolge, Seeds, Bedingungen und Paar-IDs; diese Datei und die Schwellen wurden vor Ergebnisbeobachtung eingefroren.

Zufallszahlen werden zunächst in NumPy-float64 erzeugt und einmal nach float32 gerundet. **Genau diese gespeicherten Anfangszahlen** dienen dem GPU-Screening und werden für die unabhängigen CPU-float64-Wiederholungen exakt hochkonvertiert. Es werden keine neuen Zufallsstarts gezogen. Diese Quantisierung gehört zur dokumentierten Initialisierungsverteilung; kein primäres gaußsches Feld wird beschnitten.

## 2. Anfangsverteilungen und räumliche Symmetrie

**epistemic_status: observation**

Primär: iid N(0,σ²) bei σ=0,05;0,1;0,2;0,5;1;2;3;4. Sekundär: iid Uniform mit Halbbreite√3σ; iid Laplace mit Skalaσ/√2; periodisch gaußgefilterte Felder mit nominalen Filterbreiten1 und2; sowie Equikorrelation0,5 in den ersten vier Kanälen bei unabhängigen Orten. Die räumlichen Filter sind zirkulär und durch√ΣK² theoretisch varianznormiert, **nicht** durch Bildextrema oder realisierte Bildvarianz. Alle marginalen Sollvarianzen sindσ². Die Kanal-Mischung bevorzugt statistisch gemeinsame Schwankungen der ersten vier Kanäle, setzt aber an keinem Ort einen Marker.

Die optionalen W+Gauss-Starts bilden eine getrennte Kohorte. Ihre absoluten Komponentenmengen enthalten die verschiedenen W-Kanalmittelwerte; deshalb muss ihre globale Varianz nichtσ² sein. Kanalvarianzen und tatsächliche Feldwerte werden unverändert dokumentiert. Nur die expliziten Kontrollbedingungen `clipped` beschneiden bei±4. Alle übrigen Startwerte außerhalb[−4,4] bleiben erhalten; erst die Originalschrittregel beschränkt Folgezustände durch ihre Tanh-Abbildung.

Tatsächliche Mittelwerte, Varianzen, Extrema, Anteile außerhalb[−4,4], alle16 Kanalmittel/-varianzen, räumliche Nachbarkorrelationen und Kanalkorrelationen stehen **für jeden Start** in `initial_statistics.json`. Es gab keine Rejektion nach Anfangsmaske oder Erfolg. Die folgende Tabelle fasst die realisierten Felder zusammen; Varianz ist der Mittelwert der innerhalb jedes Feldes gemessenen Gesamtkomponentenvarianz.

| Bedingung | n | Feldmittel, Mittel über Replikate | realisierte Varianz | außerhalb±4 | initial nichtweiß | mittlere anfängliche Schwarzpixel |
|---|---:|---:|---:|---:|---:|---:|
| gaussian_s0.05 | 64 | 3.9117e-05 | 0.002497 | 0 | 0/64 | 0.000 |
| gaussian_s0.1 | 64 | 7.8234e-05 | 0.0099878 | 0 | 0/64 | 0.000 |
| gaussian_s0.2 | 64 | 0.00015647 | 0.039951 | 0 | 25/64 | 0.453 |
| gaussian_s0.5 | 64 | 0.00039117 | 0.2497 | 0 | 64/64 | 59.031 |
| gaussian_s1 | 64 | 0.00078234 | 0.99878 | 6.9512e-05 | 64/64 | 151.906 |
| gaussian_s2 | 64 | 0.0015647 | 3.9951 | 0.045337 | 64/64 | 216.969 |
| gaussian_s3 | 64 | 0.002347 | 8.9891 | 0.18202 | 64/64 | 240.484 |
| gaussian_s4 | 64 | 0.0031294 | 15.981 | 0.31674 | 64/64 | 252.828 |
| uniform_s0.5 | 32 | 0.0012814 | 0.25029 | 0 | 32/32 | 57.688 |
| uniform_s1 | 32 | 0.0025627 | 1.0012 | 0 | 32/32 | 151.062 |
| uniform_s2 | 32 | 0.0051255 | 4.0047 | 0 | 32/32 | 215.812 |
| laplace_s0.5 | 32 | -0.00034517 | 0.24979 | 1.0173e-05 | 32/32 | 57.344 |
| laplace_s1 | 32 | -0.00069034 | 0.99915 | 0.0034214 | 32/32 | 149.500 |
| laplace_s2 | 32 | -0.0013807 | 3.9966 | 0.059028 | 32/32 | 216.438 |
| spatial1_s0.5 | 32 | -0.00031727 | 0.25085 | 0 | 32/32 | 56.312 |
| spatial1_s1 | 32 | -0.00063453 | 1.0034 | 8.138e-05 | 32/32 | 148.844 |
| spatial1_s2 | 32 | -0.0012691 | 4.0136 | 0.046451 | 32/32 | 214.094 |
| spatial2_s0.5 | 32 | 0.016066 | 0.25116 | 0 | 32/32 | 52.344 |
| spatial2_s1 | 32 | 0.032133 | 1.0046 | 7.7989e-05 | 32/32 | 141.125 |
| spatial2_s2 | 32 | 0.064265 | 4.0185 | 0.046946 | 32/32 | 207.031 |
| channel_s0.5 | 32 | 6.2969e-05 | 0.25121 | 0 | 32/32 | 56.281 |
| channel_s1 | 32 | 0.00012594 | 1.0048 | 8.4771e-05 | 32/32 | 151.062 |
| channel_s2 | 32 | 0.00025188 | 4.0193 | 0.045946 | 32/32 | 217.250 |
| clipped_s2 | 16 | 0.0037345 | 3.681 | 0 | 16/16 | 214.438 |
| clipped_s4 | 16 | 0.0056128 | 8.2694 | 0 | 16/16 | 238.375 |
| W_gaussian_s0.5 | 32 | -0.085073 | 5.5015 | 0.0014886 | 0/32 | 0.000 |
| W_gaussian_s1 | 32 | -0.084733 | 6.2593 | 0.054209 | 0/32 | 0.000 |
| W_gaussian_s2 | 32 | -0.084052 | 9.2793 | 0.1985 | 2/32 | 0.094 |

Insgesamt waren **859/1120** Starts bereits sichtbar nichtweiß. Neue räumliche Organisation ist daher von erstmaliger Schwarzpixelentstehung zu unterscheiden. `runs_analysis.json` enthält pro Start die Zahl der zwischen Anfang und Ende veränderten Pixel. Die Abbildungen zeigen die tatsächlichen Anfangsmasken, keine künstlich weiße oder nachträglich mit einem Seed versehene Ausgangslage.

Statistische Translationsinvarianz bedeutet gleiche Initialisierungsgesetze an jedem Gitterort, nicht exakt räumlich homogene Einzelrealisierungen. Positionsauswahl aus solchen Fluktuationen ist keine Entwicklung aus einem exakt homogenen Anfangszustand. θ=0 und die gelernte Regel sind vorgegeben; eine bevorzugte Streifenrichtung wird nicht als spontane Wiederherstellung oder Brechung vollständiger Rotationssymmetrie behauptet.

## 3. Screening: Häufigkeiten und Horizonte

**epistemic_status: observation**

Vorläufige float32-Kategorien: **{'W': 218, 'stationary_nonwhite': 800, 'unresolved': 102}**. Tatsächliche Screeninghorizonte: {'1024': 349, '4096': 771}. Jeder Start wird mindestens1024 Schritte beobachtet. Am Ende1024 dürfen nur bekannte mikroskopische Kandidaten oder numerisch stationäre Fälle beendet werden; alle übrigen laufen bis4096. Die letzten32 ausgehenden Schritt-RMS müssen≤10⁻⁶ UND die maximalen Schrittkomponenten≤10⁻⁴ sein. Eine konstante Maske allein genügt nicht. Vorläufiger W-Match in float32: RMS≤10⁻⁵ UND∞≤10⁻³ für32 Schritte. Dies ist ausdrücklich kein strenger Task35-float64-Nachweis.

| Bedingung | n | W vorläufig | stationär nichtweiß | stationär weiß/anders | offen | exakte F-Maske | 95%-Wilson-Obergrenze bei null F |
|---|---:|---:|---:|---:|---:|---:|---:|
| gaussian_s0.05 | 64 | 64 | 0 | 0 | 0 | 0 | 0.0566 |
| gaussian_s0.1 | 64 | 58 | 6 | 0 | 0 | 0 | 0.0566 |
| gaussian_s0.2 | 64 | 0 | 59 | 0 | 5 | 0 | 0.0566 |
| gaussian_s0.5 | 64 | 0 | 58 | 0 | 6 | 0 | 0.0566 |
| gaussian_s1 | 64 | 0 | 61 | 0 | 3 | 0 | 0.0566 |
| gaussian_s2 | 64 | 0 | 54 | 0 | 10 | 0 | 0.0566 |
| gaussian_s3 | 64 | 0 | 58 | 0 | 6 | 0 | 0.0566 |
| gaussian_s4 | 64 | 0 | 55 | 0 | 9 | 0 | 0.0566 |
| uniform_s0.5 | 32 | 0 | 28 | 0 | 4 | 0 | 0.1072 |
| uniform_s1 | 32 | 0 | 28 | 0 | 4 | 0 | 0.1072 |
| uniform_s2 | 32 | 0 | 30 | 0 | 2 | 0 | 0.1072 |
| laplace_s0.5 | 32 | 0 | 32 | 0 | 0 | 0 | 0.1072 |
| laplace_s1 | 32 | 0 | 32 | 0 | 0 | 0 | 0.1072 |
| laplace_s2 | 32 | 0 | 29 | 0 | 3 | 0 | 0.1072 |
| spatial1_s0.5 | 32 | 0 | 29 | 0 | 3 | 0 | 0.1072 |
| spatial1_s1 | 32 | 0 | 27 | 0 | 5 | 0 | 0.1072 |
| spatial1_s2 | 32 | 0 | 28 | 0 | 4 | 0 | 0.1072 |
| spatial2_s0.5 | 32 | 0 | 22 | 0 | 10 | 0 | 0.1072 |
| spatial2_s1 | 32 | 0 | 23 | 0 | 9 | 0 | 0.1072 |
| spatial2_s2 | 32 | 0 | 29 | 0 | 3 | 0 | 0.1072 |
| channel_s0.5 | 32 | 0 | 28 | 0 | 4 | 0 | 0.1072 |
| channel_s1 | 32 | 0 | 27 | 0 | 5 | 0 | 0.1072 |
| channel_s2 | 32 | 0 | 28 | 0 | 4 | 0 | 0.1072 |
| clipped_s2 | 16 | 0 | 14 | 0 | 2 | 0 | 0.1936 |
| clipped_s4 | 16 | 0 | 15 | 0 | 1 | 0 | 0.1936 |
| W_gaussian_s0.5 | 32 | 32 | 0 | 0 | 0 | 0 | 0.1072 |
| W_gaussian_s1 | 32 | 32 | 0 | 0 | 0 | 0 | 0.1072 |
| W_gaussian_s2 | 32 | 32 | 0 | 0 | 0 | 0 | 0.1072 |

Die Baseline σ=0,05 ergibt **64/64 W-Kandidaten**. Die Häufigkeiten beziehen sich auf unabhängige Replikate **innerhalb** einer Bedingung, mit Wilson95%-Intervallen in `conditions.json`. Gepaarte σ-Vergleiche berücksichtigen dieselben standardisierten Primärfelder: gepaarter Replikat-Bootstrap mit10000 Resamples, Seed3888, Resultate in `paired_comparisons.json`. Unterschiedliche σ-Werte werden nicht als unabhängige Stichproben behandelt. Wegen der unterschiedlichen Verteilungen wird keine gemeinsame unverzerrte Basin-Volumenschätzung aus1120 Starts konstruiert. Null F-Erfolge schließen seltenere Ereignisse, spätere Bildung oder andere Verteilungen nicht aus.

## 4. Vollständiges F, Mehrfachstrukturen und Alternativen

**epistemic_status: observation**

Exakte F-Masken: **0/1120 im Screening**, **0/48** in den gezielt ausgewählten Wiederholungen. Vollständig enthaltene übersetzte F-Vorlagen auch mit Zusatzpixeln: 23/1120 bzw.0/48. Exakte Vereinigung mehrerer vollständig enthaltener F-Vorlagen: **0** bzw.**0**. Von den 23 Screeningfällen mit vollständigem F-Teilmuster und Zusatzpixeln wurden 0 gezielt wiederholt; 23 bleiben unter der48er-Kapazitätsgrenze ohne Wiederholung. In 12 Screeningfällen liegen mindestens zwei vollständige Vorlagenpositionen vor; sie dürfen überlappen und beweisen deshalb keine getrennten F-Objekte. Weil keine exakte gesamte F-Endmaske gefunden wurde, gibt es keine entsprechenden Erfolgsfälle, für die ein nachträglich inferierter Organizerort mit dem ursprünglichen Marker verglichen werden könnte.

F-ähnliche Fragmente nach der vorab festgelegten Schwelle Precision≥0,5 UND Recall≥0,5, aber ohne vollständig enthaltene F-Vorlage: **0**. Kurze Balken- und Winkelformen werden dennoch vollständig im Atlas gezeigt; sie werden durch diese quantitative Halbziel-Schwelle nicht automatisch zu F-Fragmenten. `runs_screen.json`/`runs_analysis.json` speichern für jeden Endpunkt die beste Übersetzung, Schnittmenge, Precision, Recall, alle vollständigen enthaltenen Vorlagen, Vereinigungsfehler und Überlappungspixel. Eine Ansammlung partieller Treffer gilt nicht als mehrere vollständige F-Objekte.

Der Atlas enthält **109** unterschiedliche vollständige Binärmasken modulo aller576 periodischen Translationen. Die häufigste Klasse **C000** tritt **770/1120** auf und besteht aus horizontalen Streifen; diese Beschreibung bezieht sich auf echte gespeicherte Masken, nicht auf eine stilisierte Ersatzgrafik. Die kanonische Darstellung ist das lexikographisch kleinste72-Byte-Paket unter allen Translationen, anschließend nur zur Anzeige fest um(12,12) gerollt. Absolute Positionen bleiben in allen Feldern erhalten. Keine Rotationen oder Spiegelungen werden identifiziert.

Mikroskopische Endpunktgruppierung innerhalb derselben Maske: minimaler toroidaler Komponenten-RMS, Prototype/First-ID-Regel bei10⁻⁴ für das Screening. Es ergeben sich 131 solche numerischen Gruppen. Die48 float64-Endpunkte bilden 30 Maskenklassen und 38 mikroskopische Gruppen bei10⁻⁸. Diese toleranzabhängigen Gruppen zählen **keine Attraktoren**. Alle Repräsentanten, kanonischen Masken, Bedingungen, Häufigkeiten und bestätigten Teilmengen stehen in `morphology_catalog.json/.tsv`, `confirmed_catalog.json` und vier vollständigen Atlasseiten.

Von den neun Task37-Referenzmasken wird 1 Klasse erneut im Screening gefunden; Task37 bleibt ausschließlich Referenz. Strenge mikroskopische Übereinstimmungen der ausgewählten float64-Endpunkte mit archivierten Task37-Kandidaten: 1 (r0088). Gleiche Masken allein werden nicht als gleicher innerer Zustand behandelt. Es wurden weder neue Nullstellensuchen noch Spektral- oder Stabilitätstests gestartet.

## 5. Float64-Bestätigung und Präzisionsgrenzen

**epistemic_status: observation**

Genau **48** unabhängige Original-CPU-float64-Wiederholungen wurden aus t=0 bis10000 ausgeführt; die Obergrenze wurde eingehalten. Enthalten sind alle acht vorab bestimmten Baseline-IDs, die vorbestimmte kleine offene Stichprobe und nach Klassenhäufigkeit/First-ID priorisierte nichtweiße Repräsentanten. Es werden keine erfolgreichen Fälle nachträglich verworfen. Bei109 Screeningmaskenklassen überschreitet die Zahl möglicher Kandidaten die Kapazität: **68** nichtweiße Klassen bleiben ohne eigenen Bestätigungslauf. Ihre IDs sind ausdrücklich in `confirmation_selection.json` erhalten. Keine neue Kohorte wurde stillschweigend verkleinert.

Endklassifikationen bei t=10000: **{'W': 8, 'unresolved': 33, 'stationary_nonwhite': 7}**; streng bestätigte bekannte Roots: **{'W': 8, 'unbestätigt': 40}**. Für Stationarität müssen über die letzten32 Schritte RMS≤10⁻¹⁰ UND∞≤10⁻⁸ gelten. Für W oder übersetztes F₀ gelten dieselben Schwellen als Abstand zum ursprünglichen Root, nicht nur als Schrittweite. Alle576 F-Translationsmasken werden explizit geprüft; bei einer exakten F-Maske würde zusätzlich der volle Zustandsabstand zur passenden F₀-Translation für32 Schritte geprüft.

Von den **33** offenen float64-Fällen haben **0** in den letzten32 Updates dennoch eine konstante Binärmaske. Sie bleiben offen, weil die mikroskopischen Kriterien nicht erfüllt sind. Dies beweist weder eine periodische Umlaufbahn noch einen weiteren Attraktor. Schrittweiten, Maskenwechsel, W-Abstände und toleranzabhängige Stationarität jedes bestätigten Falls stehen unten und in den Rohdaten.

Der Vergleich wechselt auch von GPU zu CPU; er isoliert deshalb nicht allein den Datentyp auf identischer Hardware. **Gleicher Horizont:** 3/48 Wiederholungen haben bei ihrem ursprünglichen Screeninghorizont eine andere vollständige Maske in float64 als in float32. **Unterschiedliche Horizonte:** 36/48 unterscheiden sich zwischen float32-Screeningende und float64-t10000; bei 35/48 ändert sich die float64-Maske noch zwischen dem gemeinsamen Vergleichszeitpunkt und t10000. Die zweite Zahl vermischt Präzision und längere Beobachtung und wird **nicht allein dem Datentyp zugeschrieben**. RMS-Differenzen in `runs_analysis.json` vergleichen gleiche Horizonte. 3 Unterschiede der vorläufigen/abschließenden Kategorien werden ebenfalls als gemischter Präzisions-/Zeiteffekt ausgewiesen, nicht als isolierter Präzisionstest.

| ID | ursprüngliche Bedingung | Screenende | Kategorie bei t10000 | max. Schritt-RMS im32er-Fenster | max. Schritt∞ | Maskenwechsel im32er-Fenster | stationär locker / primär / streng |
|---|---|---:|---|---:|---:|---:|---|
| r0000 | gaussian_s0.05 | 1024 | W | 0 | 0 | 0 | True/True/True |
| r0001 | gaussian_s0.05 | 1024 | W | 0 | 0 | 0 | True/True/True |
| r0002 | gaussian_s0.05 | 1024 | W | 0 | 0 | 0 | True/True/True |
| r0003 | gaussian_s0.05 | 1024 | W | 0 | 0 | 0 | True/True/True |
| r0004 | gaussian_s0.05 | 1024 | W | 0 | 0 | 0 | True/True/True |
| r0005 | gaussian_s0.05 | 1024 | W | 0 | 0 | 0 | True/True/True |
| r0006 | gaussian_s0.05 | 1024 | W | 0 | 0 | 0 | True/True/True |
| r0007 | gaussian_s0.05 | 1024 | W | 0 | 0 | 0 | True/True/True |
| r0141 | gaussian_s0.2 | 4096 | unresolved | 0.040109 | 0.58074 | 40 | False/False/False |
| r0149 | gaussian_s0.2 | 4096 | unresolved | 0.038665 | 0.57761 | 32 | False/False/False |
| r0151 | gaussian_s0.2 | 4096 | unresolved | 0.040786 | 0.58099 | 40 | False/False/False |
| r0157 | gaussian_s0.2 | 4096 | unresolved | 0.025846 | 1.0692 | 9 | False/False/False |
| r0128 | gaussian_s0.2 | 4096 | stationary_nonwhite | 0 | 0 | 0 | True/True/True |
| r0373 | gaussian_s2 | 4096 | unresolved | 0.040776 | 0.58138 | 32 | False/False/False |
| r0390 | gaussian_s3 | 4096 | unresolved | 0.039394 | 0.58137 | 32 | False/False/False |
| r0074 | gaussian_s0.1 | 4096 | stationary_nonwhite | 3.614e-19 | 2.7756e-17 | 0 | True/True/True |
| r0076 | gaussian_s0.1 | 4096 | stationary_nonwhite | 2.4702e-18 | 2.2204e-16 | 0 | True/True/True |
| r0088 | gaussian_s0.1 | 1024 | stationary_nonwhite | 3.9754e-19 | 2.7756e-17 | 0 | True/True/True |
| r0224 | gaussian_s0.5 | 4096 | unresolved | 0.039667 | 0.5792 | 32 | False/False/False |
| r0248 | gaussian_s0.5 | 4096 | unresolved | 0.037415 | 0.5807 | 24 | False/False/False |
| r0299 | gaussian_s1 | 4096 | unresolved | 0.042666 | 0.58004 | 32 | False/False/False |
| r0311 | gaussian_s1 | 4096 | unresolved | 0.039543 | 0.57968 | 32 | False/False/False |
| r0322 | gaussian_s2 | 4096 | unresolved | 0.041505 | 0.58072 | 32 | False/False/False |
| r0346 | gaussian_s2 | 4096 | unresolved | 0.040923 | 0.57497 | 24 | False/False/False |
| r0397 | gaussian_s3 | 4096 | unresolved | 0.039411 | 0.5808 | 32 | False/False/False |
| r0415 | gaussian_s3 | 4096 | unresolved | 0.041639 | 0.58061 | 32 | False/False/False |
| r0480 | gaussian_s4 | 4096 | unresolved | 0.039805 | 0.58065 | 32 | False/False/False |
| r0508 | gaussian_s4 | 4096 | unresolved | 0.026026 | 0.6499 | 5 | False/False/False |
| r0711 | spatial1_s0.5 | 4096 | unresolved | 0.040984 | 0.58059 | 32 | False/False/False |
| r0191 | gaussian_s0.2 | 4096 | unresolved | 0.039979 | 0.58117 | 40 | False/False/False |
| r0196 | gaussian_s0.5 | 4096 | stationary_nonwhite | 0 | 0 | 0 | True/True/True |
| r0206 | gaussian_s0.5 | 4096 | unresolved | 0.040518 | 0.58032 | 32 | False/False/False |
| r0208 | gaussian_s0.5 | 4096 | unresolved | 0.042963 | 0.58065 | 40 | False/False/False |
| r0233 | gaussian_s0.5 | 4096 | stationary_nonwhite | 4.6259e-18 | 4.4409e-16 | 0 | True/True/True |
| r0283 | gaussian_s1 | 4096 | unresolved | 0.039707 | 0.58072 | 32 | False/False/False |
| r0321 | gaussian_s2 | 4096 | unresolved | 0.037252 | 0.57358 | 24 | False/False/False |
| r0331 | gaussian_s2 | 4096 | stationary_nonwhite | 0 | 0 | 0 | True/True/True |
| r0333 | gaussian_s2 | 4096 | unresolved | 0.043254 | 0.57208 | 32 | False/False/False |
| r0341 | gaussian_s2 | 4096 | unresolved | 0.044128 | 0.58022 | 32 | False/False/False |
| r0352 | gaussian_s2 | 4096 | unresolved | 0.040947 | 0.57861 | 32 | False/False/False |
| r0378 | gaussian_s2 | 4096 | unresolved | 0.036228 | 0.62773 | 16 | False/False/False |
| r0386 | gaussian_s3 | 4096 | unresolved | 0.040824 | 0.5803 | 40 | False/False/False |
| r0407 | gaussian_s3 | 4096 | unresolved | 0.039004 | 0.57964 | 32 | False/False/False |
| r0411 | gaussian_s3 | 4096 | unresolved | 0.041739 | 0.57611 | 32 | False/False/False |
| r0450 | gaussian_s4 | 4096 | unresolved | 0.039973 | 0.58049 | 32 | False/False/False |
| r0471 | gaussian_s4 | 4096 | unresolved | 0.040987 | 0.58137 | 24 | False/False/False |
| r0475 | gaussian_s4 | 4096 | unresolved | 0.043236 | 0.58072 | 32 | False/False/False |
| r0479 | gaussian_s4 | 4096 | unresolved | 0.041912 | 0.5807 | 24 | False/False/False |

Locker:10⁻⁹/10⁻⁷; primär:10⁻¹⁰/10⁻⁸; streng:10⁻¹¹/10⁻⁹. Die Tabellenzeilen sind gezielt ausgewählte Bestätigungen, keine Zufallsstichprobe für Populationshäufigkeiten.

## 6. Abbildungen und MDS

**epistemic_status: observation**

- [Layout A — Atlas zuerst](paper_figures/Fig_seedless_A.pdf): die acht vorab nach Häufigkeit/First-ID und W/F-Reservierung gewählten Klassen; darunter Original-float64-Trajektorien und vollständige Frequenzvergleiche.
- [Layout B — Quantitativ/Trajektorien zuerst](paper_figures/Fig_seedless_B.pdf): identische wissenschaftliche Daten, aber Frequenzen und Zeitentwicklung stehen vor dem Atlas.
- [Gemeinsame metrische MDS und Shepard-Diagramm](paper_figures/Fig_joint_MDS.pdf); [PCA mit drei Komponenten](paper_figures/Supplement_PCA3.pdf).
- Vier vollständige [Atlasseiten ab Seite1](paper_figures/Atlas_page_01.pdf) berichten auch seltene und offene Formen. [Referenzatlas](paper_figures/Supplement_reference_shapes.pdf) zeigt W, F₀ und alle neun Task37-Formen getrennt von neuen Stichproben.

Empfehlung: **Layout A**, weil die dominante Streifenklasse und die seltenen Alternativen sofort sichtbar sind. Beide Layouts behalten W, negative F-Befunde, offene Dynamik und Replay-Unterschiede sichtbar. Häufigkeiten und die kanonischen Atlasbilder stammen aus dem vollständigen float32-Screening; die zeitlichen Beispielreihen stammen aus den ausgewählten unabhängigen float64-Wiederholungen. „Replay differs“ kennzeichnet eine am längeren float64-Ende abweichende kanonische Maske und ist kein isolierter Nachweis eines Präzisionseffekts. Referenzbilder sind nicht neue Erfolge.

Haupt-Storyboards: dieselben tatsächlichen Zeiten0,4,16,64,256,1024,10000 für alle drei gezeigten Replays; absolute Koordinaten, keine nachträgliche Ausrichtung der Einzelbilder. Der Atlas ist separat translationskanonisch ausgerichtet. Die Daten liegen vollständig in `figure_data.npz`; die Darstellung benötigt keine neue Simulation oder Gewichte. Englische Bildunterschriften: `paper_figures/captions.md`. Exportbreite180mm, nichtkursive Schriften, Vektor-PDF/SVG und PNG360dpi.

Die MDS bettet **alle 74 gezeigten Punkte gemeinsam** ein: ein First-ID-Lauf je höchstens acht Klassen, logarithmisch verteilte tatsächliche Zustandsfelder einschließlich Start und t10000 sowie die ursprünglichen W-/F₀-Referenzen. Die Distanz ist der rohe euklidische Komponenten-RMS im9216-dimensionalen Zustand, ohne Translationsoptimierung. Zwei Initialisierungen, Seeds3801/3802, je maximal500 SMACOF-Schritte; beide erreichen die Iterationsgrenze. Es wird das vorab vorgesehene kleinere Stress-Ergebnis dargestellt.

- Seed3801: normierter Stress 0.256195; Spearman-Korrelation der gemessenen und2D-Distanzen 0.849542; 500 Iterationen.
- Seed3802: normierter Stress 0.252781; Spearman-Korrelation der gemessenen und2D-Distanzen 0.856991; 500 Iterationen.

**Die2D-Verzerrung ist erheblich.** Deshalb werden Shepard-Diagramm und PCA-Vergleich gezeigt. Die ersten drei PCs erklären zusammen 51.45% der Varianz derselben gemeinsamen Felder. Nahe oder sich kreuzende2D-Kurven beweisen keine Nähe oder Kreuzung im ursprünglichen Zustandsraum und keine Basin-Nachbarschaft. Farben bezeichnen dieselben ausgewählten Läufe; Klassennamen beziehen sich auf ihre Screeningklasse. Ähnliche spätere Masken werden nicht als voneinander unabhängige finale Attraktoren gezählt. Es gibt keine erfundene Potentiallandschaft.

## 7. Audit, Ressourcen und technische Ereignisse

**epistemic_status: observation**

Unabhängiger Audit bestanden=True; unveränderte frühere Manifest-Dateieinträge: 1336. Geprüft werden sämtliche1120 aus Seeds rekonstruierten Starts, vollständige Bedingungsgrößen und Varianznormierung, Filter-Translationsäquivarianz, alle576 Zielverschiebungen, kanonische Vollmasken, künstliche Zwei-F-/Fragment-Kontrollen der Klassifikation, Screening-Endpunktmetriken mit originaler GPU-Arithmetik, sämtliche letzten32 float64-Zustände, Original-/NumPy-Gegenupdates, gleiche Präzisionsvergleichshorizonte und tatsächliche Daten-zu-Figur-Verknüpfung einschließlich MDS-Distanzen und Stress. Diese Kontrollen ersetzen keinen Stabilitätsnachweis.

Benchmark: CPU64er-Batch etwa16,1ms/Schritt, GPU1 etwa1,28ms/Schritt; tatsächliche Werte in `environment.json`. Screening ungefähr131.1s, float64-Bestätigungen 333.0s. Die Simulationen bleiben deutlich unter vier Stunden. Die gesamte Serveraufgabe liegt auf der privaten Datenpartition, mit Projekt-Verzeichnislink; alle Archivschreibvorgänge prüfen5GiB und5000 Inodes Reserve sowie das512MiB-Hardlimit. Ausgabestand und Laufzeiten: `resource_audit.json`; RAM-Spitze wurde nicht instrumentiert und wird als Schätzung gekennzeichnet. Checkpoints ermöglichen explizites `--resume`; es gab keinen abgebrochenen wissenschaftlichen Lauf und keine ersetzte Kohorte.

Vor der Endauswertung wurde eine rein beschreibende Label-Regel präzisiert: vollständig enthaltene F-Vorlagen mit Zusatzpixeln gehören nicht in die Fragmentkategorie. `shape_label_revision.json` erhält die ursprünglichen Metadatenhashes und jede geänderte Flag-Zeile. Exakte Erfolgsschwellen, kanonische Klassen, bestätigte IDs und sämtliche Trajektorien wurden dadurch nicht verändert. Die Bildprüfung trennt Atlas-Fußzeile und Referenzbeschriftungen und zeigt den F₀-Referenz-Torus zentriert statt an den Bildrändern zerschnitten; diese Darstellungsänderung ist keine Zustandsänderung. Abschließende Sichtprüfung und SHA-256-Manifest werden mitgeliefert.

## 8. Interpretation und Grenzen

**epistemic_status: inference**

Das gelernte Medium kann ohne expliziten Organizer aus statistisch ortsunabhängigen Fluktuationen strukturierte nichtweiße Muster erzeugen. In diesen Verteilungen dominiert bei stärkerem Rauschen ein Streifenmuster, nicht der trainierte Buchstabe. Das F-Training hat somit kein globales Versprechen erzeugt, aus beliebigen zufälligen Zuständen F-Morphogenese zu leisten. Die starke Rauschabhängigkeit und die W-zentrierte Kontrollkohorte charakterisieren Verteilungsabhängigkeit, keine unbiased Basin-Geometrie.

**epistemic_status: uncertainty**

109 Binärklassen und131 float32-Zustandsgruppen sind kein Katalog109 oder131 stabiler Attraktoren. Präzision, Horizonte und Numerik beeinflussen Kandidatenlabels; viele Bestätigungen bleiben mikroskopisch offen. Seltene Klassen bleiben wegen der vorgegebenen48er-Grenze unbestätigt. Ein exaktes F kann bei anderen Starts, größeren Ensembles oder längerer Beobachtung dennoch auftreten. Die endliche24×24-Geometrie und festgelegte Polarität begrenzen jede Verallgemeinerung.

**epistemic_status: speculation**

Die wiederkehrenden Streifen könnten auf eine bevorzugte räumliche Dynamik der trainierten Regel hinweisen. Ein Mechanismus oder eine Stabilitätseigenschaft wird daraus nicht abgeleitet; keine Spektral-, Root- oder Perturbationskampagne wurde angeschlossen.

## 9. Paper-ready Results (English)

We screened 1,120 seedless, statistically translation-invariant initial states, comprising 1,024 prespecified zero-centered or clipped controls and 96 Gaussian perturbations of the homogeneous reference. All 64 baseline Gaussian starts at σ=0.05 were provisionally classified as W returns. No exact translated F mask or exact union of multiple complete F templates was observed through the screening horizons (1,024 or 4,096 updates), nor in 48 selected independent float64 replays to 10,000 updates. Twenty-three screening masks contained a complete translated F template together with extra black pixels, and were counted separately from exact F phenotypes. The screen contained 109 binary-mask classes modulo translations, dominated by a horizontal stripe class (770/1,120). Float64 replay confirmed 8 W returns and 7 stationary nonwhite candidates, while 33 selected trajectories remained microscopically unresolved. Masks differed between precisions at matched horizons in 3/48 cases; comparisons at unequal horizons were reported separately. These finite, distribution-dependent observations reveal alternative sampled morphologies without establishing their stability or an unbiased attractor-basin volume.

Stopp nach Task38. Keine Manuskriptänderung, kein Training, keine automatische Task39.
