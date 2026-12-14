# Task36 — Räumliche Struktur morphogenetischer Eigenmoden

## Ergebnis und Reichweite

**epistemic_status: observation**

Das reife F besitzt auf dem festen24×24-Torus sehr langsame, räumlich konzentrierte Relaxationsmoden. Alle **11 algebraischen Eigenwerte mit |λ|≥0,98** sind wiedergefunden und geprüft; sie entsprechen **sieben reellen Moden und zwei konjugierten Paaren**, also neun reellen Interpretationseinheiten. Ihre komplexen, phaseninvarianten Energiehüllen besitzen **N_eff=1.98517…7.82502** statt576 Zellen für die homogenen Fourierhüllen.

Die Konzentration liegt überwiegend im **weißen Umfeld**, nicht auf den schwarzen F-Pixeln: Jede dieser langsamen Moden trägt mindestens **98.587%** ihrer Energie in weißen Zellen. Die Lage ist heterogen; der Anteil innerhalb von vier Gitterabständen zum F reicht von **30.329% bis 96.202%**. Einzelne Moden sind deutlich versetzt. Der readout-parallele Anteil liegt nur bei **3.406…10.232%**; entsprechend ist der überwiegende Teil intern readout-orthogonal.

**epistemic_status: inference**

Das unterstützt eine räumlich konzentrierte langsame lineare Dynamik des organisierten Fixpunkts, die von den räumlich uniformen Energiehüllen des weißen Hintergrunds verschieden ist. Langsamer als W bedeutet zunächst längere lineare Relaxation; Lokalisierung folgt erst aus den separat gemessenen räumlichen Energien. Es wird weder eine biologische Funktion noch funktionale Notwendigkeit, Gedächtniskapazität, Regeneration oder ein universeller Mechanismus daraus abgeleitet.

## 1. Quellen, Modell und ressourcenschonender Ablauf

**epistemic_status: observation**

Unverändertes Task20-F-R1, `SteerableNCA('B')`, Update2500; Modell-SHA-256:

`09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`

Task35-W und F0 sowie deren verifizierte9216×9216-Jacobians werden unverändert übernommen. Zustände haben24×24×16 Komponenten, C-order mit schnellstem Kanalindex: `((row*24+col)*16+channel)`. θ=0 bleibt fester Parameter; alle Zustandsrechnungen sind float64, Eigenvektoren complex128. Keine Änderung an Architektur, Regel, Gewichten oder früheren Aufgaben.

Die tatsächlichen Archivschlüssel und Task35-Berichte wurden gelesen. `F0_arnoldi128.npz` enthält128 führende Eigenpaare, `F0_dense.npz` ausschließlich das bereits berechnete vollständige Referenzspektrum. **Keine neue dichte Spektralrechnung und keine neue Arnoldi-Rechnung waren nötig.** Alle Eigenpaare werden gegen den gespeicherten vollständigen Datensatz abgeglichen. `plan.json` hält Auswahl, Toleranzen, Unterraumregel, Störungen, Darstellungsboden und Ressourcengrenzen vor den neuen Dynamiktests fest.

Vor Rechenbeginn wurden Mounts, freie Bytes und Inodes geprüft. Die Systempartition hatte nur rund263MiB frei, der private Datenmount rund1,5TiB und mehr als98Millionen freie Inodes. Der **gesamte Task36-Serverordner** liegt deshalb unter `/data/claus/private/SymmetricMorpho/36_Spatial_Structure_of_Morphogenetic_Eigenmodes`; der Projektpfad `/home/claus/projects/SymmetricMorpho/36_Spatial_Structure_of_Morphogenetic_Eigenmodes` ist ein Verzeichnis-Symlink. Sicherheitsreserve5GiB und5000 Inodes; Speicherschätzung128MiB, harte Ausgabekontrolle512MiB, geschätzter RAM-Bedarf2GiB. Es werden keine dichten neuen Trajektorienarchive geschrieben. Umgebung und tatsächliche Datenpfade stehen in `environment.json` / `resource_audit.json`. CPU mit zwei Threads, eigene bestehende Task35-Umgebung, persistente tmux-Sitzungen. Die lokale Kopie enthält reguläre Dateien.

## 2. Vollständigkeit und Interpretation der Eigenpaare

**epistemic_status: observation**

Primär: **11/11** Eigenwerte mit |λ|≥0,98. Sekundär: **45/45** Eigenwerte mit |λ|>ρ(W)=0.955251; vollständige Abdeckung auch dieses Sets, überprüft anhand des gespeicherten dichten Spektrums. Die45 algebraischen Paare entsprechen35 reellen Moden/Paaren. Größter normalisierter Eigenpaarrest **1.00106e-13**, Ziel≤10⁻⁹. Maximaler Abstand zum eindeutig zugeordneten dichten Eigenwert **1.92735e-13**, Matchingtoleranz10⁻⁸. Der dichte Datensatz dient nur als Referenz.

Jeder rechte Eigenvektor ist auf globales komplexes L2=1 normiert. Die erste Komponente maximalen Betrags im flachen Array wird reell positiv gedreht; exakte Gleichstände werden über den kleinsten Index gebrochen. Für konjugierte Paare wird die gleiche räumliche Hülle nur einmal interpretiert; Tabellen bewahren dennoch beide algebraischen Mitglieder. Unterschiedliche rechte Eigenvektoren werden nicht als orthogonale Basis behandelt.

τ=−1/ln|λ| ist die lineare Abklingzeit in Updates. Ein positiver reeller Eigenwert oszilliert nicht; negative reelle Werte würden alternieren. Bei komplexem Argument gilt die vorhergesagte Periode T=2π/|argλ|. Hier sind alle sieben primären reellen Eigenwerte positiv; die beiden komplexen Paare beschreiben gedämpfte Unterraumrotation.

| Einheit / algebraische IDs | λ des Repräsentanten | Betrag | τ [Updates] | T [Updates] | N_eff | d50/d90/d95 [Gitterabstände] |
|---|---|---|---|---|---|---|
| U00 (M00) | 0.989131+0i | 0.989131 | 91.5063 | — | 2.46134 | 1/4/5 |
| U01 (M01) | 0.987505+0i | 0.987505 | 79.5317 | — | 7.40318 | 4/5/6 |
| U02 (M02/M03) | 0.986754+0.00846218i | 0.986791 | 75.2031 | 732.685 | 1.98517 | 3/3/3 |
| U03 (M04) | 0.984338+0i | 0.984338 | 63.3467 | — | 7.82502 | 5/6/6 |
| U04 (M05) | 0.982468+0i | 0.982468 | 56.5382 | — | 5.50429 | 4/5/6 |
| U05 (M06/M07) | 0.98208+0.00239469i | 0.982083 | 55.3122 | 2576.79 | 5.07164 | 4/5/6 |
| U06 (M08) | 0.981254+0i | 0.981254 | 52.8441 | — | 2.81458 | 3/5/5 |
| U07 (M09) | 0.98057+0i | 0.98057 | 50.966 | — | 4.49443 | 3/4/4 |
| U08 (M10) | 0.980089+0i | 0.980089 | 49.7225 | — | 3.78251 | 1/4/5 |

![Spektrale Auswahl](01_spectrum_selection.png)

## 3. Zellenergie, räumliche Konzentration und Lage zum F

**epistemic_status: observation**

Für v_i∈C¹⁶ gilt e_i=Σa|v_ia|², Σi e_i=1. √e_i ist die Amplitude. Bei komplexen Moden ist dies eine phaseninvariante Hülle, kein einzelner reeller Schnappschuss. IPR=Σi e_i², N_eff=1/IPR im Bereich1…576. N_eff zählt eine **effektive Beteiligung**, nicht exakt von null verschiedene Zellen. Kleine Fernanteile bleiben möglich.

Abstand ist das Minimum der periodischen Manhattan-Distanzen zur festen20-Zell-F-Zielmaske. d=0:20 schwarze Zellen; d=1:39 angrenzende weiße Zellen; d>1:517 übrige weiße Zellen. Die Basisanteile bei gleichförmiger Energie sind3,4722%,6,7708%,89,7569%. Enrichment bedeutet Energieanteil geteilt durch diesen Größenanteil, keine statistische Signifikanz.

| Einheit | Energie schwarz [%] | angrenzend weiß [%] | übriges Weiß [%] | Enrichment schwarz | Enrichment angrenzend | Enrichment übriges Weiß | energiegewichteter mittlerer Abstand |
|---|---|---|---|---|---|---|---|
| U00 | 1.118 | 67.252 | 31.631 | 0.321884 | 9.93255 | 0.352404 | 1.65282 |
| U01 | 0.534 | 23.235 | 76.231 | 0.153874 | 3.43164 | 0.849301 | 3.52391 |
| U02 | 0.132 | 1.608 | 98.260 | 0.0381239 | 0.237498 | 1.09473 | 2.84115 |
| U03 | 0.002 | 0.141 | 99.858 | 0.000478285 | 0.0207618 | 1.11254 | 4.89826 |
| U04 | 0.301 | 14.053 | 85.646 | 0.086771 | 2.07554 | 0.954194 | 3.94254 |
| U05 | 0.087 | 5.010 | 94.903 | 0.0249794 | 0.739957 | 1.05733 | 4.26997 |
| U06 | 0.010 | 0.019 | 99.970 | 0.0029417 | 0.00287948 | 1.11379 | 3.5699 |
| U07 | 1.413 | 1.664 | 96.923 | 0.406881 | 0.245802 | 1.07984 | 3.05619 |
| U08 | 1.204 | 49.052 | 49.744 | 0.346732 | 7.24459 | 0.55421 | 2.1673 |

| Einheit | bis d=0 [%] | bis1 [%] | bis2 [%] | bis3 [%] | bis4 [%] | bis6 [%] | bis8 [%] |
|---|---|---|---|---|---|---|---|
| U00 | 1.118 | 68.369 | 82.026 | 89.525 | 94.775 | 99.869 | 99.996 |
| U01 | 0.534 | 23.769 | 27.246 | 33.217 | 69.921 | 99.347 | 99.983 |
| U02 | 0.132 | 1.740 | 23.618 | 95.050 | 96.202 | 99.926 | 99.998 |
| U03 | 0.002 | 0.142 | 0.335 | 2.416 | 30.329 | 98.240 | 99.962 |
| U04 | 0.301 | 14.354 | 15.215 | 23.000 | 62.748 | 98.736 | 99.946 |
| U05 | 0.087 | 5.097 | 5.858 | 14.459 | 58.257 | 98.560 | 99.940 |
| U06 | 0.010 | 0.030 | 3.206 | 54.291 | 89.250 | 99.300 | 99.959 |
| U07 | 1.413 | 3.077 | 15.733 | 80.005 | 95.644 | 99.712 | 99.983 |
| U08 | 1.204 | 50.256 | 57.810 | 85.062 | 93.346 | 99.707 | 99.995 |

**Versetzte Moden werden nicht verschwiegen:** U03 (M04) besitzt nur 30.329% innerhalb d≤4 und einen energiegewichteten mittleren Abstand von 4.89826. Sein Energiepeak liegt bei(u,v)=(0,-4), F-Abstand 5. Kleine Beteiligungszahl bedeutet hier also lokale Konzentration in einem weißen Gewebebereich, nicht automatisch Unterstützung auf dem schwarzen Buchstaben oder dessen direkter Nachbarschaft. Zum Vergleich umfasst d≤4 schon 165/576 Zellen; ein geringer Überschuss über diese Größenbasis ist kein starker F-Nähenachweis.

![Alle langsamen Hüllen, pro Mode normalisiert](02_slow_modes_normalized.png)

![Gemeinsame absolute logarithmische Skala](03_slow_modes_absolute_log.png)

Die lineare Montage zeigt e_i/max(e) pro Mode; die logarithmische Montage zeigt log10(e_i) mit gemeinsamem Darstellungsboden10⁻¹² und gemeinsamem oberen Wert1. Der Boden verändert keine Rohwerte, IPR, Energiesummen oder Quantile. Rot=F-Kontur, Grün=ursprünglicher Seedbezug; u nach rechts, v nach oben, reiner Darstellungsroll um12 Zellen. Das Modell erhält dabei keinen Seed oder äußeren Antrieb.

`spatial_profiles.tsv` enthält **Schalenmasse und mittlere Energie je Zelle getrennt** und die wechselnden Schalen-Zellzahlen. Ein großer Schalenanteil allein kann aus einer großen Schale entstehen. Die Kartengeometrie bleibt anisotrop; Schalenmittel behaupten keine Radialsymmetrie. Auf dem24×24-Torus lässt sich kein unendlicher gebundener Zustand oder asymptotisches Abklinggesetz etablieren.

### Hintergrund und stationäre F−W-Abweichung

Die dominante uniforme W-Mode und die langsamste nichtuniforme W-Fouriermode besitzen als **komplexe Hüllen** e_i=1/576 und N_eff=576. Eine einzelne stehende reelle Quadratur könnte räumlich moduliert sein; das wäre kein Beleg einer lokalisierten Eigenmode. Es wird ausdrücklich die volle komplexe Hülle verglichen.

Die normierte stationäre Abweichung F−W besitzt N_eff=35.3199; sie ist eine endliche Zustandsdifferenz und kein Eigenvektor. Die zusätzliche Task34-Referenz ist das vollständige float64-Paar0 bei10000. Maximale Differenz ihrer normierten Zellenergie zur Task35-F−W-Referenz: 3.98986e-17. Die räumlichen Pearson-Korrelationen, Bhattacharyya-Überlappungen Σ√(e_mode e_stat) und Energieintersektionen Σmin(e_mode,e_stat) stehen für alle45 Mitglieder in `modes.tsv`. Sie sind deskriptiv und beweisen keinen kausalen Zusammenhang zwischen stationärer Form und langsamer Mode.

![Lokalisierung, Referenzen und Profile](04_localization_summary.png)

## 4. Interne Struktur und Readoutkopplung

**epistemic_status: observation**

Mit ursprünglichem Readout w und u=w/||w|| gilt r_i=uᵀv_i, q_i=v_i−u r_i. Auch bei komplexem v ist u hier reell. Geprüft wird Σ|r_i|²+Σ||q_i||²=1. Die Logitänderung lautet wᵀv_i; eine nichtnull Änderung ist kein Binärpixelwechsel. `max_logit_to_margin_ratio_per_unit_L2` vergleicht die Einheitsvektor-Sensitivität mit den ursprünglichen korrekten lokalen Readoutmargen; dies wird **nicht als nichtlinearer Ausfallschwellenwert** interpretiert.

Pro Kanal werden Energieanteile gespeichert. C=Σi v_i v_iᴴ ist eine16×16-Hermitesche Matrix mit Spur1; Entropierang exp(−Σp ln p) und Partizipationsrang1/Σp² beschreiben die Verteilung ihrer Eigenwerte. Interne Kanäle erhalten keine biologische Identität.

| Einheit | parallel [%] | orthogonal [%] | interner Entropierang | interner Partizipationsrang | räumliches Pearson zu F−W | Bhattacharyya-Überlappung |
|---|---|---|---|---|---|---|
| U00 | 10.232 | 89.768 | 3.05637 | 2.1681 | 0.00727314 | 0.147974 |
| U01 | 6.374 | 93.626 | 2.77782 | 2.10658 | -0.0124773 | 0.113313 |
| U02 | 3.406 | 96.594 | 2.201 | 1.63493 | -0.00227193 | 0.118515 |
| U03 | 3.461 | 96.539 | 2.07483 | 1.76853 | -0.026884 | 0.0598387 |
| U04 | 5.080 | 94.920 | 2.1684 | 1.59728 | -0.0168118 | 0.0859063 |
| U05 | 4.701 | 95.299 | 1.7184 | 1.30514 | -0.0203576 | 0.0650036 |
| U06 | 5.095 | 94.905 | 1.18428 | 1.06537 | -0.0173476 | 0.0228625 |
| U07 | 5.126 | 94.874 | 1.4572 | 1.17351 | -0.0167653 | 0.065111 |
| U08 | 5.501 | 94.499 | 3.58371 | 2.83398 | 0.00430368 | 0.147327 |

Die drei langsamsten Einheiten werden mit identischen absoluten Amplitudenskalen für Gesamt-, parallele und orthogonale Zellamplitude gezeigt. Bei komplexen Vektoren ist das signierte reale Logitbild eine ausdrücklich phasenfixierte Quadratur. Der vollständige Kopplungsatlas am Ende zeigt **alle35 reellen Einheiten**, also alle45 algebraischen Eigenpaare, nicht nur die optisch attraktivsten.

![Drei langsamste Einheiten](05_three_slowest_details.png)

Für die primären reellen Moden zeigt die folgende Tabelle den energiegewichteten mittleren signierten Kosinus lokaler16D-Vektoren zur lokalen Richtungsreferenz der Zelle mit maximaler Modeenergie. +1 bedeutet parallel, −1 antiparallel, Werte dazwischen heterogene Richtungen. Diese lokale Richtungsdiagnose ist keine Orthogonalitätsannahme zwischen verschiedenen rechten Eigenvektoren. Insbesondere besitzen schwarze Zellen hier oft sehr wenig Gesamtenergie; ihre normierte Richtungsstatistik wird nicht als große Wirkung ausgegeben. Für komplexe Moden verwenden die Hauptabbildung und Tabellen den phaseninvarianten quadrierten Hermiteschen Kosinus.

| reelle Einheit | schwarzer Bereich | angrenzendes Weiß | übriges Weiß |
|---|---|---|---|
| U00 | 0.384408 | 0.946833 | 0.0376243 |
| U01 | 0.360219 | 0.943894 | -0.0309724 |
| U03 | -0.238743 | 0.225548 | 0.0968785 |
| U04 | 0.0544457 | -0.0639197 | 0.756448 |
| U06 | -0.842851 | -0.00383091 | 0.91252 |
| U07 | -0.0248375 | 0.106973 | 0.284789 |
| U08 | 0.275924 | 0.972892 | -0.0276871 |

![Interne Struktur](06_internal_structure.png)

![Komplexe Quadraturen](07_complex_quadratures.png)

## 5. Konjugierte Paare und nahe Eigenwertcluster

**epistemic_status: observation**

Jedes konjugierte Paar ist **ein reeller zweidimensionaler invarianter Unterraum**, keine zwei unabhängigen reellen Mechanismen. Zusätzlich zur komplexen Hülle werden aus einer SVD-orthonormalen reellen Basis Q die Zellbeiträge der Projektordiagonale berechnet und durch den Rang geteilt: Σa,basis Q_ia²/rank. Diese Karte summiert sich auf1 und ist unabhängig von der Wahl der orthonormalen Basis. Sie muss bei nichtorthogonalen Real-/Imaginärteilen nicht mit der komplexen Einzelvektorhülle übereinstimmen.

Vorab bestimmte Nähe-Regel: Eigenwertabstand≤10⁻⁴, danach Abschluss unter Konjugation. Numerische Matching-/Residuenfehler sind viel kleiner; die nahen Werte werden nicht als exakt degeneriert behauptet. Die zusätzliche Clusterkarte verhindert eine Interpretation einer beliebigen nichtorthogonalen Basis als eindeutige räumliche Struktur.

- C00: Mitglieder M29,M32, reeller Rang2, N_eff des normierten Projektors 12.8457; größter Hauptwinkel zwischen Arnoldi64/128 2.96386e-11 rad.

`subspaces.tsv` enthält für sämtliche35 Einheiten die separate Projektor-Lokalisierung und den Vergleich mit der unabhängig initialisierten Task35-Arnoldi64-Rechnung. `clusters.json` enthält zusätzliche nahe Gruppen. Hauptwinkel sind numerische Robustheitsdiagnostik, keine biologische oder statistische Konfidenzangabe.

![Unterraumkarten](10_invariant_subspaces.png)

## 6. Minimale dynamische Demonstration

**epistemic_status: observation**

Ausgewählt sind die drei langsamsten verschiedenen Einheiten U00, U01 und das komplexe Paar U02. Pro Einheit werden die reelle Phase0-Richtung auf **globales Komponenten-RMS=1** normiert und die Amplituden10⁻⁷/10⁻⁵ verwendet, insgesamt sechs Störungen. Die beiden positiven dominanten Task35-Läufe werden wiederverwendet: volle gespeicherte Zustände0…128; fehlende Zwischenzustände129…512 werden aus dem archivierten Zustand128 mit derselben ungetriebenen Regel fortgesetzt. Die Checkpoints256/512 werden unabhängig gegen die ursprünglichen Task35-Archive kontrolliert. Vier weitere Proben betreffen ausschließlich die beiden übrigen Einheiten. Dies ist keine erneute vollständige Task35-Testbatterie.

Gespeichert sind513 Zeitpunkte mit vollständigen Norm-/Fehler-/Masken-/ReLU-Messungen und nur neun ausgewählte räumliche Zustände0,1,4,16,32,64,128,256,512. Das lineare Feld wird exakt mit dem verifizierten sparse J fortgeschrieben, beginnend bei der tatsächlich dargestellten Anfangsdifferenz. Ein ungestörter Rootlauf bildet die gepaarte Referenz. Relative Fehler werden nur oberhalb max(10⁻¹³,100×maximalem Kontroll-Drift-RMS) ausgewertet.

| Einheit | Amplitude RMS | Herkunft | mittlerer Vektorfehler t1…32 | maximaler Vektorfehler bis512 | max. ReLU-Wechsel | max. Maskenfehler | Endabstand zum selben Root, RMS |
|---|---|---|---|---|---|---|---|
| U00 | 1e-07 | Task35 + Fortsetzung ab128 | 1.76436e-06 | 8.71291e-06 | 0 | 0 | 3.71546e-10 |
| U00 | 1e-05 | Task35 + Fortsetzung ab128 | 0.000176478 | 0.000841761 | 0 | 0 | 3.71242e-08 |
| U01 | 1e-07 | neue kleine Probe | 8.62676e-07 | 6.58548e-06 | 0 | 0 | 1.6001e-10 |
| U01 | 1e-05 | neue kleine Probe | 8.62738e-05 | 0.000499302 | 0 | 0 | 1.59979e-08 |
| U02 | 1e-07 | neue kleine Probe | 2.29474e-06 | 1.68073e-05 | 0 | 0 | 7.28201e-11 |
| U02 | 1e-05 | neue kleine Probe | 0.000229427 | 0.00127485 | 0 | 0 | 7.28953e-09 |

Die Fehler sind ||δH_nl,gepaart−δH_lin||/||δH_lin||, nicht nur ein Vergleich skalarer Normkurven. Größter Fehler über alle sechs Fälle: 0.00127485; für10⁻⁷ höchstens 1.68073e-05. Alle vollständigen576-Pixel-Masken bleiben korrekt, kein ReLU-Schaltwechsel tritt auf. Die vorab erlaubte Zusatzamplitude10⁻⁸ wurde nicht benötigt (0 Zusatzfälle). Nicht benötigte Varianten werden nicht nachträglich ausgeführt.

![Lineare und nichtlineare Dynamik](08_minimal_dynamics.png)

### Komplexe Phase ohne Orthogonalitätsannahme

Für v=Re(v)+i Im(v), λ=a+ib und B=[Re(v),Im(v)] lautet die reelle Koordinatenabbildung A=[[a,b],[−b,a]]. Es werden eine validierte Pseudoinverse B⁺ und eine Unterraumanpassung c=B⁺δH verwendet; B⁺B≈I und JB≈BA werden geprüft. Das ist **keine unabhängige Modenamplitudenzerlegung** eines beliebigen Felds durch einfache Skalarprodukte mit rechten Eigenvektoren. Anpassungsrest, Basis-Kondition und volle Vektorabweichung werden getrennt gespeichert.

Die U02-Phase wird als unwrap(atan2(−c₂,c₁)) gemessen. Vorhergesagte Periode **732.685 Updates**, Beobachtung512 Updates, also weniger als eine volle Periode. Für die kleine Amplitude beträgt die Phasenzunahme 4.39068rad gegenüber linear 4.39069rad; maximaler gültiger Phasenfehler 4.83955e-06rad. Die Drehung gehört zur komplexen Zustandsmode; **der Orientierungswinkel θ bleibt0**.

![Dynamische Phase](09_complex_dynamical_phase.png)

## 7. Vollständiger Atlas, Audit und Grenzen

Alle weiteren Einheiten einschließlich versetzter oder schwächer F-naher Moden werden berichtet. Sekundäres Set: N_eff=1.28968…32.8024; paralleler Energieanteil 2.280…10.232%. Das sind Bereiche einer fest ausgewählten endlichen Eigenmodenmenge, keine unabhängigen Organismenstichproben; es werden keine künstlichen p-Werte oder Zell-Replikate erzeugt.

- [Complete readout coupling atlas · page1/7 · global complex L2=1](appendix_readout_01.png)
- [Complete readout coupling atlas · page2/7 · global complex L2=1](appendix_readout_02.png)
- [Complete readout coupling atlas · page3/7 · global complex L2=1](appendix_readout_03.png)
- [Complete readout coupling atlas · page4/7 · global complex L2=1](appendix_readout_04.png)
- [Complete readout coupling atlas · page5/7 · global complex L2=1](appendix_readout_05.png)
- [Complete readout coupling atlas · page6/7 · global complex L2=1](appendix_readout_06.png)
- [Complete readout coupling atlas · page7/7 · global complex L2=1](appendix_readout_07.png)

**epistemic_status: observation**

Unabhängige Prüfung bestanden=True: Quellen und Originalmodell, vollständige Auswahl gegen das gespeicherte dichte Spektrum, Eigenpaarreste, Normierung, Konjugate, Projektionsidentität, BFS-Abstände und Regionszahlen, neu berechnete IPR/N_eff und Profile, Unterraumprojektoren, Kontrollläufe und gespeicherte Zustände. Prüfergebnis und Toleranzen stehen in `verification.json`. Frühere Tasks20…35: **982 unveränderte Manifest-Dateieinträge**. Die vollständige Lieferliste erhält `manifest.sha256`; SVG-Versionen der zehn Hauptabbildungen ergänzen PNG, sieben zusätzliche Atlasseiten zeigen sämtliche Kopplungskarten.

Beim ersten Start der Dynamikaufbereitung war eine technische Prüfung zu streng: Aus der Differenz nahezu gleicher Zustände wurde bei Amplitude10⁻⁷ die Einheitsrichtung zurückgerechnet, wodurch Rundung einen relativen Unterschied von1,1761·10⁻⁹ statt der gesetzten1·10⁻⁹ erzeugte. Die eigentlichen Anfangsarrays waren **bitidentisch**, der direkte Vergleich der erzeugenden Richtungen liegt bei1,68·10⁻¹⁶. Die Prüfung wurde deshalb auf die erzeugenden Richtungen und den schon vorgesehenen absoluten Zustandsvergleich umgestellt. Vor dem Abbruch hatte keine neue Dynamik begonnen; es wurde kein wissenschaftlicher Lauf verworfen oder ersetzt. Ursprünglicher Code, Log und Fehlerdatei sowie `DYNAMICS_RESUME.json` bleiben erhalten. Die ursprünglichen Planungsschwellen bleiben dokumentiert; die Bedeutung der Richtungsprüfung wird präzisiert, nicht eine wissenschaftliche Erfolgsschwelle aufgeweicht.

**epistemic_status: inference / uncertainty**

Die langsamen F-Moden sind auf diesem endlichen Gitter stark räumlich konzentriert und überwiegend readout-orthogonal. Ihre F-Nähe ist verschieden und liegt oft in weißen Zellen; der eigenwertbasierte Abstand zum W-Spektrum erklärt allein weder den Ort noch die biologische Funktion. Der Vergleich mit F−W ist ein Vergleich verschiedener Objekte: stationäre endliche Zustandsdifferenz gegen infinitesimale rechte Eigenrichtung. Eine phaseninvariante Hülle ist kein stehendes reelles Momentbild. Der24×24-Torus, vorgegebene Orientierung und geprüfte kleine Störungen begrenzen die Aussage; keine Behauptung über unendliche gebundene Zustände, asymptotische Abklinggesetze, Kritikalität oder universelle Mechanismen.

**epistemic_status: speculation**

Die konzentrierten, überwiegend verborgenen langsamen Richtungen können als Ansatzpunkte einer mechanistischen Beschreibung des trainierten Fixpunkts dienen. Ob sie funktional notwendig sind oder eine biologische Rolle besitzen, wurde nicht getestet und wird hier nicht behauptet.

## 8. Paper-ready results paragraph (English)

At the mature F fixed point, eleven algebraic eigenmodes had |λ|≥0.98, comprising seven real modes and two conjugate pairs. Their phase-invariant cell-energy envelopes had effective participation counts of 1.99–7.83 out of 576 cells, compared with 576 for homogeneous Fourier-mode envelopes. At least 98.6% of each slow mode's energy was supported by white cells. Localization relative to the target was heterogeneous: 30.3–96.2% of energy lay within four toroidal Manhattan steps of the F. Only 3.4–10.2% was parallel to the linear readout. Six 512-update local probes, including two reused Task35 perturbations, agreed with the full linear prediction to relative vector errors below 1.7e-05 at component-RMS amplitude 10⁻⁷, without ReLU switches or binary-mask changes. The selected complex pair exhibited damped rotation in a validated real invariant subspace; its predicted period of 732.7 updates exceeded the observation window. These results establish spatially concentrated slow linear responses on this fixed 24×24 torus, rather than infinite-domain bound states or biological function.

Reproduktion, Dateiachsen und Ressourcen siehe `README.md`. Vollständig lokal/Dropbox und im privaten Server-Datenpfad bereitgestellt. Abschluss nach Task36; keine automatische Task37, keine weiteren offenen Explorationen. Die nächste Phase bleibt die gesondert zu beauftragende Paperkonzeption.
