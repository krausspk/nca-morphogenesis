# Task29: Lokale 16D-Dynamik bei eingefrorenen Nachbarn

Bei **848 von 1152 Pulstests (73,6 %)** wird der Abstand zur frei weiterlaufenden Kontrolle im gesamten Fenster τ=49…64 auf unter ein Prozent des Anfangsabstands reduziert. Dieser Anteil beschreibt die festgelegten Testfälle, keine 1152 unabhängigen Organismen. Je Ort, Richtung, Dosis und Vorzeichen wurden dieselben acht Organismen untersucht.

Die lokale Rückkehr ist deutlich ortsabhängig. A, C, E, F, G, H und J synchronisieren in jeder der zwölf Pulsbedingungen bei allen acht Organismen. Am schwarzen Stamm-Balken-Schnittpunkt **D synchronisiert kein Test**. Der Zustand der Kontrolle bewegt sich dort ebenfalls deutlich weiter. Ein universeller lokaler 16D-Fixpunktmechanismus an allen zwölf Orten wird damit im untersuchten Fenster nicht gestützt.

Alle **1152 Pulse und alle 96 Kontrollen besitzen bei τ=64 den richtigen binären Zielreadout**. In **257 Pulstests (22,3 %)** stimmt der Readout mit der Kontrolle überein, obwohl R(64) ≥ 0,01 bleibt. Alle weißen Zielzellen gehören ebenso wie die schwarzen zum vollständigen F-Muster.

## Versuchsaufbau und unveränderte Quellen

Originales F-R1 aus Task20, Update 2500, Variante B; keine Änderung an Architektur, Regeln, Gewichten oder Winkeln. Die acht vorab bestimmten Task25-Organismen 24…31 werden bei globalem t=48 entnommen. Alle 32 Task25-Endmasken und speziell alle acht Testmasken sind zu diesem Zeitpunkt exakt das vollständige F. Die gespeicherten Vollgitter sind bereits seedrelativ; es erfolgt keine zusätzliche Verschiebung oder Rotation.

| Quelle | SHA-256 |
|---|---|
| Task20 `runs/R1/best.pt` | `09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc` |
| Task25 `raw_full.npz` | `b617c1b3cbc055ab02f301711055ecf3a7e5a0883e2f28adb1daca8ef78f16b7` |
| Task25 `pca_basis.npz` | `8a89a77e1ab523aacb755dbc43e0233eb1809d2099a6076a0d70478ebe5ffe69` |

Abweichung der Quelldateibeschreibung in Task29: `raw_full.npz` enthält keine eigene θ-Zeitreihe. θ=0 und eingefrorene Orientierungen werden durch den ursprünglichen Task25-Audit und Simulationsnachweis der Variante B belegt. Der lokale Versuch speichert θ explizit als Null und kontrolliert es bitweise.

Aus jedem ursprünglichen 3×3-Block bleiben alle acht Nachbarn unverändert gespeichert. Nur N/S/E/W gehen in die Originalregel ein, mit Nord = row−1. Die zentrale Zelle und ihre Kontrolle entwickeln sich frei über τ=0…64. Keine erneuten Pulse, kein Zurückkopieren des Anfangszustands. Der Mittelpunktseintrag des gespeicherten Patches wird nie als Eingang anstelle des freien Zentrums verwendet.

Es gibt genau **96 Kontrollen plus 1152 Pulse = 1248 lokale Zeitreihen**. Die Kontrolle wird je Organismus/Ort nur einmal berechnet und für zwölf Paarvergleiche wiederverwendet. Der ausdrücklich geforderte Abgleich verwendet einen einzelnen Original-Vollgitterschritt für die acht vorhandenen t=48-Gitter, keinen vollständigen Morphogenese-Rollout. Die ergänzenden 192 Autograd-Jacobians betreffen ausschließlich die gespeicherten Kontrollzustände bei τ=0 und 64; die Auswertung von F_N(h_control(64)) dient dem Punktresiduum und verlängert keine Zeitreihe.

Die Dosen sind ε=0,10 und 0,40, jeweils ±. P=w/||w||; O2 ist der normierte readout-orthogonale Anteil des unveränderten PC2; OR ist einmalig mit `default_rng(290029)` erzeugt, orthogonal projiziert und normiert. Alle Orte und Organismen erhalten dieselben Richtungen. ||w||=1.57543929; O2-Projektionsnorm=0.98864014. Die ursprüngliche PC2-Richtung hat den vorzeichenabhängigen Winkel 98.6444° zu w. O2 wird hier als Interventionsrichtung verwendet, nicht als nachgewiesener dynamischer Eigenmodus.

![Lokales Schema](01_local_schema.png)

## A — Synchronisation unterschiedlicher 16D-Startzustände

Primär gilt d_pair(τ)=||h_pulse(τ)−h_control(τ)||₂ und R(τ)=d_pair(τ)/d_pair(0), mit der **tatsächlich angewandten float32-Pulsnorm** im Nenner. Starke Synchronisation verlangt strikt R<0,01 an **jedem** Zeitpunkt 49…64. Ein kleiner Endwert allein genügt nicht. Kontrolle und Puls müssen dabei nicht zum ursprünglichen h*(48) zurückkehren.

In den folgenden Tabellen ist jeder Eintrag die Anzahl synchronisierender Organismen **von acht**. Positive und negative Pulse werden einzeln ausgewertet; keine signierte Mittelung. Schwarz/weiß ist der Zielreadout im vollständigen F-Muster. u zeigt nach rechts, v nach oben; (row,col)=(-v,u) mod 24.

### Dosis ε=0,10

| Ort (u,v), Ziel | P+ | P− | O2+ | O2− | OR+ | OR− |
|---|---:|---:|---:|---:|---:|---:|
| A (+0,+1), schwarz | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| B (-1,+1), schwarz | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| C (-3,+1), schwarz | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| D (-4,+1), schwarz | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| E (-1,+4), schwarz | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| F (-4,-3), schwarz | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| G (+0,+0), weiß | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| H (+0,+2), weiß | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| I (+2,+1), weiß | 8/8 | 8/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| J (-3,+0), weiß | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| K (+5,+5), weiß | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| L (-6,-6), weiß | 3/8 | 3/8 | 8/8 | 8/8 | 0/8 | 0/8 |

### Dosis ε=0,40

| Ort (u,v), Ziel | P+ | P− | O2+ | O2− | OR+ | OR− |
|---|---:|---:|---:|---:|---:|---:|
| A (+0,+1), schwarz | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| B (-1,+1), schwarz | 8/8 | 8/8 | 8/8 | 8/8 | 7/8 | 8/8 |
| C (-3,+1), schwarz | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| D (-4,+1), schwarz | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| E (-1,+4), schwarz | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| F (-4,-3), schwarz | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| G (+0,+0), weiß | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| H (+0,+2), weiß | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| I (+2,+1), weiß | 8/8 | 8/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| J (-3,+0), weiß | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| K (+5,+5), weiß | 0/8 | 0/8 | 0/8 | 5/8 | 0/8 | 0/8 |
| L (-6,-6), weiß | 5/8 | 1/8 | 8/8 | 8/8 | 0/8 | 0/8 |

Bei B verfehlt genau ein Organismus im OR+-Test mit ε=0,40 das gesamte Zeitfensterkriterium, obwohl alle B-Endwerte unter 0,01 liegen. Bei I synchronisieren die P-Pulse, die orthogonalen Pulse dagegen nicht im gesamten Fenster. K zeigt nur bei O2− und ε=0,40 fünf synchronisierende Organismen. L reagiert richtungs- und teilweise vorzeichenabhängig. Diese Beschreibungen verwenden alle festgelegten Bedingungen ohne nachträgliche Auswahl.

Die vorab bestimmte Kurvenabbildung zeigt ε=0,40, alle drei Richtungen und beide Vorzeichen, an allen zwölf Orten. Bänder sind Mittel ± Stichproben-SD über acht Organismen, keine Konfidenzintervalle. Für die logarithmische Darstellung werden Linien und Bandgrenzen unter 10⁻⁸ nur grafisch auf 10⁻⁸ gesetzt; die Berechnungen verwenden unveränderte Werte einschließlich Null.

![Paarkurven aller zwölf Orte](02_paired_curves.png)

![Alle Bedingungen: Endabstand und Synchronisation](03_condition_matrix.png)

`organism_results.tsv` berichtet für jeden der 1152 Pulstests R(64), Rmin/Rmax, Zeitpunkt des Maximums, nichtmonotone Verläufe, Drift, ΔLogits und Readouts. `aggregate_results.tsv` enthält alle 144 Ort×Bedingung-Gruppen separat mit n=8, Mittel, SD, Median und Spannweite. `time_summary.tsv` enthält deren vollständige Zeitverläufe mit Organismusstreuung.

R(64) reicht über alle Einzeltests von 0 bis 0.694812; der größte Wert über alle Zeitpunkte ist 1.162427. **139 Tests** zeigen mindestens einen R-Anstieg >10⁻⁵ (96 an D, 43 an F). Das ist ein festgelegter numerischer Deskriptor, kein Test auf Oszillation. Besonders die OR-Pulse an D behalten große Unterschiede; kein D-Endwert liegt unter 0,01. Eine feste, nur langsam abklingende Differenz und ein dauerhafter Attraktionsverlust sind mit dem begrenzten Horizont nicht abschließend unterscheidbar.

## B — Kontrollbewegung, Stationarität und Jacobian

Unter statischen Nachbarn ist h*(48) im Allgemeinen kein Fixpunkt. Folgende Werte beziehen sich auf die **Kontrolle**. Die Schrittnorm ist ||h_control(τ+1)−h_control(τ)||₂, im späten Fenster τ=48…63. „Nahe stationär“ bedeutet vorab festgelegt: maximale Schrittnorm dieses Fensters <10⁻⁵. Das ist eine numerische Beschreibung, kein exakter Fixpunktbeweis.

| Ort | mittlere Drift zu h*(48) bei 64 | mittlere späte Schrittnorm | größte späte Schrittnorm | nahe stationär /8 | mittleres ρ(J64) | mittleres σmax(J64) |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.20579 | 4.0977e-05 | 9.3244e-05 | 0/8 | 0.89231 | 0.91425 |
| B | 0.13178 | 8.9274e-05 | 0.00019908 | 0/8 | 0.91804 | 0.93855 |
| C | 0.20056 | 1.0629e-06 | 4.4091e-06 | 8/8 | 0.82015 | 0.84889 |
| D | 3.1803 | 0.026916 | 0.037958 | 0/8 | 1.00989 | 1.04699 |
| E | 0.021368 | 4.6883e-08 | 4.2982e-07 | 8/8 | 0.80570 | 0.82472 |
| F | 2.768 | 0.00029648 | 0.0014212 | 0/8 | 0.85743 | 1.04643 |
| G | 0.037387 | 0 | 0 | 8/8 | 0.78202 | 0.83549 |
| H | 0.25179 | 0.00010801 | 0.00025579 | 0/8 | 0.92176 | 0.93283 |
| I | 1.4991 | 0.005145 | 0.010509 | 0/8 | 0.92389 | 1.04234 |
| J | 0.086158 | 3.0462e-08 | 3.5763e-07 | 8/8 | 0.79707 | 0.83377 |
| K | 0.48927 | 0.0022553 | 0.0035388 | 0/8 | 0.97871 | 0.98507 |
| L | 0.22152 | 0.00054573 | 0.0014613 | 0/8 | 0.95680 | 0.96160 |

**32/96 Kontrollen**, sämtliche an C, E, G und J, erfüllen das Kriterium numerischer Näherungsstationarität. Dort sind die Punktresiduen bei 64 höchstens 6.85e-07 und sämtliche ρ(J64)<1. Das ist mit lokaler Attraktion zu einem stationären Zustand vereinbar. Die ursprünglichen h*(48) unterscheiden sich dennoch von den späteren Kontrollzuständen.

An D liegt die mittlere späte Schrittnorm bei 0,0269 und die mittlere Drift bei 3,1803. Dort ist die Dynamik bis 64 klar nicht stationär. F zeigt starke Synchronisation bei gleichzeitig noch erkennbarer Kontrollbewegung: Annäherung zweier Trajektorien ist somit nicht gleich Rückkehr zu einem bereits erreichten Fixpunkt. Auch A, B, H, I, K und L erfüllen das strenge Stationaritätskriterium nicht. Ein periodischer Attraktor wird aus diesen 64 Schritten und den Schrittnormen nicht nachgewiesen; beobachtet sind weiterbewegte bzw. abklingende Trajektorien.

Bei τ=0 liegen die Spektralradien zwischen 0.776254 und 1.030971, bei τ=64 zwischen 0.781154 und 1.015407. Die größte Singularzahl bei 64 liegt zwischen 0.815664 und 1.052560. **89/96** Endzustände haben ρ<1; **17 davon zugleich σmax>1**. Das betrifft F (8), I (8) und einen Organismus an D. Damit ist transiente Verstärkung trotz Eigenwerten innerhalb des Einheitskreises möglich. Die finite Pulsdynamik ist zusätzlich nichtlinear und ihre Tangentenabbildung verändert sich entlang der Trajektorie; einzelne Endpunkt-Jacobians ersetzen kein Produkt der zeitabhängigen Tangentenabbildungen.

Keiner der 192 Jacobian-Punkte liegt nach dem festgelegten Preaktivierungskriterium innerhalb 10⁻⁶ einer ReLU-Knickstelle. Die lokalen Eigenwerte wurden über den exakten Autograd-Input-Jacobian und eine unabhängige analytische Ableitung geprüft. Ein mathematischer Fixpunkt wurde weder gelöst noch dessen exakte Existenz bewiesen. **ρ<1 an einer noch driftenden Kontrolle ist kein asymptotischer Stabilitätsnachweis.** Einzelne float32-Nullschritte und bitgleiche Zustände sind auflösungsabhängig; die separat und mit anderer Batchform berechneten Punktresiduen können im Rundungsbereich von den gespeicherten Schrittnormen abweichen.

## C — Identischer Readout bei verschiedenem verborgenem Zustand

Alle 1152 Pulspaare haben bei 64 denselben binären Readout wie ihre Kontrolle und den richtigen Zielstatus. In **257/1152** Paaren liegt R(64) jedoch noch bei mindestens 0,01: D 96, I 43, K 86, L 32. Selbst wenn bereits jede nicht exakt verschwindende float32-Differenz gezählt wird, sind es 985/1152; diese zweite Zählung umfasst allerdings auch Rundungsreste. Der Schwellenwert R≥0,01 ist die aussagekräftigere vorab fixierte Beschreibung verbleibender Unterschiede.

Der sofortige Readout-Test passt zur Konstruktion: größtes |ΔLogit(0)| bei O2/OR = 3.8146973e-06; größter Fehler gegenüber ±ε||w|| bei P = 3.0679352e-06. Beide bleiben unter der vorab bestimmten Toleranz 10⁻⁵. Orthogonalität gilt unmittelbar für den linearen Readout, nicht notwendigerweise nach weiteren nichtlinearen Updates. Alle zeitabhängigen ΔLogits, beide binären Readouts und die Abstände zum ursprünglichen h*(48) bleiben in den vollständigen Daten erhalten.

![Kontrolldrift, Jacobian und verborgene Restunterschiede](04_drift_jacobian_readout.png)

## D — Bedeutung für die Stabilität des vollständigen F

Die Befunde stützen lokale Synchronisation an vielen Orten, aber keinen einheitlichen, innerhalb von 64 Schritten erreichten lokalen 16D-Attraktor an allen Orten. Gerade an D kann der korrekte schwarze Readout erhalten bleiben, während unterschiedliche verborgene Zustände bestehen und die Kontrolle weiterläuft. Auch weiße Zielpositionen I, K und L unterscheiden sich richtungsabhängig von den stark synchronisierenden weißen Positionen G, H und J.

Die aus früheren Aufgaben bekannte Stabilität des vollständigen F bei zugleich fehlender starker lokaler Synchronisation ist **mit einer kollektiven Stabilisierung vereinbar, aber kein Beweis dafür**. Das Einfrieren aller Nachbarn ändert das dynamische System: Im vollständigen NCA können Nachbarn reagieren und Rückkopplung vermitteln. Ebenso möglich ist eine langsamere lokale Konvergenz als das festgelegte Beobachtungsfenster oder eine stabile binäre Ausgabe über mehrere verborgene Zustände. Es wurde kein neuer Vollgitter-Regenerationsversuch durchgeführt.

## Audit und Abschluss

Der Plan wurde vor dem einzigen Versuch gespeichert. Keine adaptive Erweiterung von Orten, Dosen, Horizont oder Kohorte; kein Training, kein PCA-Neufit. Ausführung auf dem Research-PC, CPU mit zwei PyTorch-Threads, 2.175 Sekunden für den eigentlichen Versuch einschließlich Quellenprüfung und Jacobians. Gewichte und Nachbarn wurden bitweise auf Unverändertheit geprüft, Parametergradienten blieben leer, θ blieb Null. Ältere Projektdateien wurden ausschließlich gelesen.

Der erste lokale Schritt stimmt an allen 96 Zentren **exakt (maximaler Fehler 0)** mit dem Original-Vollgitterschritt überein. Die unabhängige NumPy-Prüfung aller **79872 gespeicherten Übergänge** ergibt maximal 3.571e-07 Abweichung; der analytische Jacobian stimmt bis 8.388e-08 mit Autograd überein. Diese Prüfungen werten gespeicherte Eingänge einzeln aus und erzeugen keine weiteren Rollouts. Readouts, Pulse, Quellpatches, Primärmetriken und Tabellen sind verifiziert. Vier Abbildungen wurden visuell geprüft. `manifest.sha256` sichert den abgeschlossenen Lieferumfang; `source_manifest_audit.json` dokumentiert die unveränderten Quellen.

Bei der zusätzlichen Windows/Linux-Prüfung wird die erneute float64-Berechnung der Richtungen mit absoluter Toleranz 2×10⁻¹⁴ und die erneute Berechnung der Distanzmetriken mit atol=10⁻¹³, rtol=10⁻¹² verglichen, weil die Numerikbibliotheken geringfügig unterschiedlich runden. Die gespeicherten Richtungsdateien und Rohdaten bleiben SHA-identisch, ebenso alle binären Synchronisationsentscheidungen. Der erste plattformübergreifende Prüflauf hatte ausschließlich die zu strenge Bitgleichheits-Assertion für erneut berechnete Richtungen beanstandet; kein Versuch wurde wiederholt oder verändert.

Alle Rohdaten, Programme und Prüfdateien befinden sich in diesem Ordner. Task29 endet mit diesem Bericht; keine automatische Folgeaufgabe.
