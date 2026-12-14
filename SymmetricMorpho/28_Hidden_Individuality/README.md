# Task28: Hidden Individuality aus vorhandenen Task25-Daten

Reine Auswertung: **0 neue NCA-Rollouts,0 Interventionen,0 Gewichtsänderungen,0 neuronale Probe-Fits**. Alle32 vorhandenen Organismen unverändert, alle49 gespeicherten Zeiten. Getrennte Aussagen A Konvergenz, B verbleibende Unterschiede, C nachweisbare Anfang-Ende-Zuordnung. Ergebnisbericht: [ERGEBNISSE.md](ERGEBNISSE.md). „Karma“ ist eine Metapher.

## Ausschließliche Datenquelle und Audit

Nur `../25_Hidden_Morphogenetic_Fields/`:

- raw_full.npz: SHA256 b617c1b3cbc055ab02f301711055ecf3a7e5a0883e2f28adb1daca8ef78f16b7.
- pca_basis.npz: SHA256 8a89a77e1ab523aacb755dbc43e0233eb1809d2099a6076a0d70478ebe5ffe69.
- README.md, audit.json, organisms.json, simulation.json; deren SHA in plan.json/audit.json gegen Task25/manifest.sha256 geprüft.

Kein Laden oder Ausführen eines NCA-Modells nötig. Die unveränderte Task25-Auditdatei weist Task20-F-R1/Update2500 als Quelle aus, Checkpoint-SHA256 09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc, SteerableNCA('B'),0°/σ0°, eingefrorene Winkel und unveränderte Gewichte. Vorhandene Qualitätsflags werden gelesen; Endmasken werden zusätzlich **neu aus gespeicherten Original-Logits** gegen die komplette F-Maske geprüft. Ergebnis32/32 exakt bei48, keine Ausnahmen oder ausgeschlossenen Fälle. Bei Ausnahmen würde audit.json deren IDs nennen und der fertige-F-Teil stoppen, statt stillschweigend auszuwählen.

Bestätigte Achsen: h[organism32,time49,row24,col24,channel16], logits[32,49,24,24], Zeiten0…48; Seeds251000…251031, tatsächliche Seedorte/IDs/Split gegen organisms.json geprüft. h0-Hashes durch ausschließlich für den Hashcheck invertierte Kanonisierung überprüft. Die Analyse selbst verschiebt **keine** Daten erneut. h0-Marker am kanonischen Seed in Kanälen0…3, abgezogener Marker liefert wieder Rausch-SD≈0,05. Readout-w/b aus raw_full.npz und pca_basis.npz identisch; lineare Rekonstruktion gegen Original-Logits geprüft.

Alle neuen Skripte verwenden zwei Leerzeichen Einrückung. prepare.py schreibt den Plan, bevor neue Streuungs-/Gedächtniswerte berechnet werden. Die Auswertung läuft auf CPU, ohne GPU-Belegung. Serverkopie im entsprechenden Projektordner28_Hidden_Individuality, ohne neue Simulation.

## Geometrie und gleich gewichtete Regionen

Die Quelle ist gemäß Task25 bereits seedrelativ: Seed bei row0,col0; u rechts,v oben,(row,col)=(-v,u) mod24. Signed Vollgitter-Koordinaten: row_signed=((row+12)%24)-12, u=col_signed, v=−row_signed. Lokale13×13-Karten [-6,6]² mit aufsteigendem v, origin='lower'. F-Geometrie aus gespeicherten target_rowcol/target_indices/target_mask rekonstruiert; F20 Zellen, Seed kein F, A(0,+1) ist F.

| Region | Zellen | Gewichtung |
|---|---:|---|
|F|20|jede F-Position gleich|
|seed|1|Seed separat; zugleich Teil des lokalen Hintergrunds|
|local_background|149|alle nicht-F-Zellen im169-Zellen-Fenster, jede gleich|
|full_grid|576|gesamter Torus, nur ergänzende Kontrolle|

Keine Vermischung nach unterschiedlichen Zellzahlen. Der407-Zellen-Fernbereich kann den Full-grid-Wert stark prägen; deshalb ersetzt dieser nie F/lokalen Hintergrund. Regionen überlappen und dürfen nicht zu einem gemeinsamen N addiert werden.

## Streuung, Paarabstände und feste Normierung

Für jedes t/r zunächst über32 Organismen m(r,t)=Mean_n h_n(r,t), dann e_n=h_n−m. V(r,t)=Mean_n||e_n||² mit Populationsnenner32, RMS(r,t)=sqrt(V). Region-RMS=sqrt(Mean_r V), zusätzlich Mean_r sqrt(V) separat. Einzelorganismus-RMS=sqrt(Mean_r||e_n||²), dessen Mittel/SD über32 nur zusätzlich berichtet. Verschiedene Reihenfolgen von Wurzel/Mittel werden nicht gleichgesetzt.

Sämtliche496 ungeordneten Paare n<m, Distanz stets an **derselben seedrelativen Position**. Mittlere euklidische Distanz=Mean_pair,cell||h_n−h_m||, Paar-RMS=sqrt(Mean_pair,cell||h_n−h_m||²). Positionsweise Identität Paar-RMS²=2·32/31·V geprüft. Paare sind abhängig und keine496 biologischen Replikate.

Vorab definierter fester Nenner D: RMS-Abstand der bei48 über32 Organismen gemittelten20 F-Zellzustände unter190 verschiedenen räumlichen Paaren. D=5,521052343. Paar-RMS/D für alle Zeiten/Regionen; kein schlecht definierter t=0-Kontrastnenner und kein automatisches Neu-Normieren je Zeit. Absolute Werte bleiben immer sichtbar.

Logitstreuung ebenfalls per Position um ihr32er-Mittel; regionale Logit-Populations-RMS ohne Verwechseln mit ddof1-SD. Für Plots von Residual-PC-Scores wird dagegen ausdrücklich Stichproben-SD über32 gezeigt; Faktor sqrt(32/31) gegenüber Populations-SD beachten.

## Residual-PCAs bei48 und ursprünglicher24/8-Split

**Positionsmittel zuerst entfernen**, dann Beobachtungen (Organismus,Position) in F bzw. lokalem Hintergrund zu einer16×16-Populationskovarianz zusammenfassen. Keine erneute PCA voller Zustände als Ersatz. Hauptanalysen alle32 rein deskriptiv,640 F- bzw.4768 Hintergrundvektoren; diese Beobachtungszahlen sind keine unabhängigen biologischen Stichproben.

Eigenwerte absteigend, Eigenvektorvorzeichen größte absolute Ladung positiv. Numerische Rundungsnegative nur nach Prüfung λ_min≥−1e−10·max(1,λ_max) auf0; rohe Minima dokumentiert. Beinahe entartet: benachbarter Gap≤1e−6·λ_max. PR=(Σλ)²/Σλ². Absolute Spur, Eigenwerte und Nenner berichten, nicht nur Prozente. Alle Hauptspektren hier positiv/nicht beinahe entartet.

Zusätzlicher transparenter Transfercheck: Regionale Positionsmittel und Residualbasis nur aus Original-Fit-IDs0…23. Die8 Original-Held-out-IDs24…31 verwenden diese Fitmittel/Basis ohne Neufit. Ausgewiesen ist Energieanteil der ersten3 Achsen, inklusive möglicher mittlerer Abweichung der8er-Gruppe vom Fitmittel; keine neue unabhängige Validierung. Hauptkarten/Basen bleiben alle32 deskriptiv. Beispiele IDs0,1,2,3 sowie Paar0/1 vor Ergebnissichtung festgelegt.

Projektionen zusätzlich auf die unveränderte globale Task25-PCA, ohne erneutes Zentrieren nach globaler μ (Residuen bereits positionsweise zentriert). Getrennt Readoutenergie: C_parallel=e_parallelᵀ C e_parallel, e_parallel=w/||w||, C_orth_trace=tr(C)−C_parallel. Anteil parallel an tr(C), absolute Varianzen/RMS sowie tatsächliche Logitreste. „85% orthogonal“ bedeutet bei15 orthogonalen Dimensionen nicht automatisch besondere Readoutneutralität; isotrop wäre die einzelne Readoutdimension1/16=6,25%.

## Vorab primärer Gedächtnistest

**Einziger primärer Endpunkt F bei t=48**, bevor Analysewerte gelesen wurden in plan.json fixiert:

```text
S_R(t) = sum_n,r,k e_n(r,0)_k * e_n(r,t)_k
         / sqrt(sum e(0)^2 * sum e(t)^2)
```

Normierte signierte Feld-Skalarproduktkovarianz. Gleiche Position/Kanäle vor Vergleich, gemeinsame Seedmarkierung und mittlere räumliche Struktur herauszentriert. Keine Prokrustes-/Kanalrotation oder Anpassung, kein Decoderfit. Bei exakter Null im Nenner ist S undefiniert (kein Epsilon-Faken); alle tatsächlichen Nenner positiv. Konservative numerische Skala pro Region/Zeit: RMS der Vektornormen eps_float32·max(1,|h|) pro Kanal. RMS≤10×diesem ULP-Proxy wird markiert. Alle vorliegenden Signale liegen deutlich darüber; dies ist keine Funktionsrelevanzschwelle.

999 ganze-Organismus-Permutationen der Endfelder, NumPy default_rng/PCG64-Seed280028. Ein gemeinsamer Permutationssatz für alle Regionen und Zeitpunkte, über alle Zellen/Kanäle desselben Organismus konsistent. Keine unabhängige Zellpermutation und kein Zerstören räumlicher Kovarianz. Echte Zuordnung gegen Blocknull, primär zweiseitig abs(S). p=(1+#abs(null)≥abs(echt))/(999+1), Auflösung0,001. Ergänzend positiver einseitiger p, signiertes Perzentil, Rohdifferenz zur Null, (S−Mean_null)/SD_null. Standardisierter Effekt ist keine Informationsmenge oder erklärte Varianz.

F-Zeiten1,2,6,16,32 sind explorativ; Seed und lokaler Hintergrund zu1,2,6,16,32,48 ebenfalls explorativ. Kein nachträglicher Wechsel zum stärksten p. t=0 dient nur als triviale Selbstähnlichkeitsreferenz S=1, nicht als Gedächtnistest. Schlussfolgerung bei nicht besserer echter Zuordnung: „kein Nachweis mit diesem Test“, nicht vollständige Informationslöschung.

Zusätzlich je Organismus: Kosinus des gesamten regionalen Residualfelds und Mittel der16D-Zellkosinus, getrennt vom energiegewichteten S. Je Organismenpaar: Richtungskosinus des Differenzfelds Δh_nm(0) gegen Δh_nm(t) und mittlerer16D-Zellkosinus. Paarwerte als abhängige deskriptive Daten; Unsicherheit des Paarmittels über32 Leave-one-organism-out-Jackknifes, nicht SD/sqrt(496). Für Differenzfelder heben sich gemeinsame Mittel bereits algebraisch auf. Paar-Null zusätzlich mit denselben ganzen Blockpermutationen; kein unabhängiger Paar-Effekt-Test mit N496.

Optionaler günstiger CI vorab festgelegt:1000 gepaarte Bootstrap-Resamplings ganzer Organismen nur für F48, Seed280029, jedes Mal Positionsmittel im Resample neu berechnet. Perzentilintervall2,5/97,5%. Kein Resampling einzelner Zellen/Paare. Aufgrund kleiner32er-Kohorte und explorativen Nebenendpunkten keine globale Gedächtnis-/Funktionsbehauptung.

## Vier Hauptfiguren und Dateien

1. individuality_time.png: lokale13×13-RMS-Karten zu0,1,2,6,16,32,48 mit gemeinsamer absoluter logarithmischer Skala; Kurven aller49 Zeiten pro Region, Paarabstandsmittel versus Paar-RMS, feste relative Normierung.
2. residual_directions.png: absolute Residualspektren, Readout-/Orthogonalanteile, Vergleich globale Basis, IDs0…3-RPC1 und32er-SD-Karten für RPC1…3. Regionale Residualbasen haben eigene dokumentierte Achsen/Skalen, keine Bilder pro Zeit neu gefittet.
3. memory_permutation.png: primäre F48-Nullverteilung, Zeitzerfall/Spätwerte, Einzelorganismen, Paarmittel mit Organismus-Jackknife-SE, gepaarter F48-Bootstrap.
4. fixed_pair_0_1.png: vorher festgelegtes Paar zu0,2,6,16,32,48, ||Δh|| und signed ΔLogit; gleiche Endmasken, Original-Logits und Residual-PC1. Gemeinsame Log-/SymLog-Skalen, SymLog-lineare Zone±1e−6; keine Glättung oder besonders große Beispiele ausgewählt. Alle Karten lokal, vollständige24×24-Maskenqualität separat geprüft.

plan.json/audit.json sichern Quelle/Geometrie/Selektion. results.json, summary.tsv (Endzeit), region_time.tsv (alle49 Zeiten), position_time.tsv (576 Positionen zu7 Zeiten) sowie individual_residuals.tsv (32 Werte je Region/Zeit). aggregates.npz enthält Float64-Positionsmittel/V/RMS/Pairmittel, Anfangs-/Endresiduen, feste Beispielkarten und Original-Logits/Binärmasken48. Quelle wird nicht kopiert oder verändert.

residual_pca.npz: Haupt- und24-Fit-Basen, Kovarianzen, Eigenwerte, Scores, heldout-Projektionen. residual_eigenvalues.tsv/residual_loadings.tsv sowie global_basis_residual_variance.tsv mit vollständigen Richtungen/Projektionen. memory_tests.tsv: alle vorab definierten S-/Null-/Paarzahlen, Rohpermutation und Bootstrap in memory_nulls.npz. memory_organisms.tsv, memory_pairs.tsv und pair_jackknife.tsv stellen individuelle/abhängige Paarwerte bereit. example_pair.tsv für die vorab festgelegten0/1. Primäre Bootstrapgrenzen zusätzlich in results.json.

## Reproduktion und Stopp

Lokal oder im Server-Projektordner `28_Hidden_Individuality` mit unverändertem Task25-Nachbarordner:

```text
python prepare.py
python analyze.py
python report.py
python verify_server.py
python manifest.py
python manifest.py --check
```

prepare.py/analyze.py verweigern automatische Wiederholung in einem bereits ausgefüllten Ergebnisordner. report.py erstellt nur Grafiken/Tabellen aus gespeicherten Auswertungen, keine Fits. verify_server.py nutzt ausschließlich unveränderte Task25-Quellen und gespeicherte Auswertungen, keine Simulation/neuen PCA-Achsen. Read-only-Prüfung mit `--read-only`. Alte Aufgaben bleiben unverändert.

Positive einfache Korrelation beweist keine funktionelle Rolle; negative einfache Korrelation schließt nichtlineare, gedrehte, räumlich verteilte oder schwache Anfangsinformation nicht aus. Keine neuronalen Decoder, keine Intervention, keine Langzeitdaten nach48. Task28 nach Auswertung vollständig STOPP und zur Besprechung bereit.
