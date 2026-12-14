# Task25: Gemeinsame PCA und Readout der verborgenen F-Felder

Rein beobachtender Pilot. Genau32 neue NCA-Rollouts bis48; **kein Training, keine Probes, keine Interventionen, keine zusätzlichen Bedingungen**. Eine gemeinsame PCA ist eine lineare Beobachtertransformation, kein Nachweis einer dynamisch kausalen Mode. Ergebnisse: [ERGEBNISSE.md](ERGEBNISSE.md).

## Quelle, Seeds und Vollständigkeit

Nur `../20_Frozen_Robustness_From_Scratch/runs/R1/best.pt`, F-R1 bei Update2500 gewählt, SHA-256:

```text
09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc
```

Hash und selection.json vor Simulation geprüft. model.py/protocol.py/targets.py byteidentisch zu Task20; Einzelhashes in audit.json. SteerableNCA('B'), 24×24-Torus,16 h-Kanäle. Vollständig deterministische Schritte mit θ=0 für alle Zellen; jedes θ nach jedem Schritt bitgleich geprüft. Gewichte vor/nachher bitgleich, requires_grad=False, inference_mode. Alle Gitter und Logits bei t=0…48 gespeichert. Keine fehlenden, ausgetauschten oder nach Erfolg ausgewählten Organismen.

Individueller CUDA-Datengenerator je Organismus i=0…31 mit Seed **251000+i**, disjunkt zu bisherigen Aufgaben. Originalinitialisierung: h-Rauschen SD0,05, zufälliger Seedort, Marker+2 in h-Kanälen0…3; draw(...,zero=True), kein zufälliger Poseverbrauch und kein Winkelrauschen. Formaler Pose-RNG251000+i+1000000 wird nicht konsumiert.32 unterschiedliche h0-Hashes, Seedorte und individuelle Seeds in raw_full.npz/organisms.json.

**Split vorab:** globale IDs0…23 definieren PCA/regionale Kovarianzen; IDs24…31 dienen der unveränderten Anwendung/Illustration. Test-ID0 entspricht globaler ID24. Das ist ein Split zur Generalisierung der Bildbasis, keine prädiktive Probe-Bewertung. Der Mittelwert der8 Testorganismen wird durchgängig gezeigt; es gibt keine Auswahl eines besonders schönen Einzelfalls.

## Geometrie und Readout

u rechts, v oben; (row,col)=(-v,u), modulo24. canonical_indices unverändert zur Seedzentrierung. Die vollständigen gespeicherten24×24-Gitter sind kanonisch seedrelativ: Seed bei row0,col0; negative Offsets sind modulo24 gewrappt. Lokaler Ausschnitt ausschließlich u,v∈[-6,6],169 Zellen. NPZ-Karten [13,13] sind mit aufsteigendem v organisiert (origin='lower'); F-Kontur und Seed nur Overlays. Alle576 Seedorte und C4-Zielmaskenrotationen geprüft. F hat20 Zellen, lokaler Hintergrund149; Seed ist Hintergrund, (0,+1) gehört zum mittleren Querbalken.

Schwarz genau bei originalem logit>0. Binärmasken werden aus den vollständigen Logits abgeleitet. first_on ist der erste positive Logit unter0…48, nie aktiviert=−1. Gesamt-F-Exaktheit umfasst alle576 Zellen; die20 Pixelzeiten ersetzen nicht die vollständige Maskenprüfung. Es wird nichts über Stabilität nach48 behauptet. Task24-Erstaktivierung wird auf sämtlichen32 neuen Starts geprüft, nicht nur auf den8 Testorganismen.

## Eine einzige globale PCA

Fitdaten:24 Organismen ×49 Zeiten ×169 Zellen =198744 gleichgewichtete16D-Beobachtungen. Nur ein globaler Featuremittelwert μ, **keine** Kanalstandardisierung und keine individuelle Zell-/Zeit-/Organismusnormalisierung. Population covariance C=(X−μ)ᵀ(X−μ)/N in float64; np.linalg.eigh auf16×16, absteigend sortiert. Pro Eigenvektor größte absolute Ladung positiv; bei Betragsgleichstand gewinnt der erste Kanal. Die Basis wird danach nicht gedreht, am Readout ausgerichtet oder neu gefittet.

Eigenwerte, Varianzanteile, kumulative Anteile und Participation Ratio PR=(Σλ)²/Σλ². Numerisch negative Rundungswerte werden nur nach Prüfung λ_min≥−1e−10·max(1,λ_max) auf0 gesetzt; rohe Minima dokumentiert. Beinahe entartete benachbarte Eigenwerte: Gap≤1e−6·λ_max. Solche einzelnen Eigenrichtungen werden nicht eigenständig interpretiert. Die Vorzeichenkonvention beseitigt keine Rotationsmehrdeutigkeit entarteter Unterräume.

Alle16 Scores z=(h−μ)E gespeichert, auf allen32 Organismen mit derselben Fitbasis. Held-out-Varianzanteile werden durch Var(z) in den festen Achsen bestimmt, ohne weitere PCA. Darstellung PC1–4 bei t=0,1,2,3,5,8,12,16,24,32,48: je PC gemeinsame symmetrische Skala ±max|mittleres Testfeld| über alle dargestellten Zeiten/Zellen. Gleiche Skala in jedem Panel einer PC, kein Autoskalieren pro Zeitpunkt. Die Skalen sind zwischen PCs verschieden und explizit angegeben. Eine fünfte Zeile derselben Figur zeigt q_parallel aus unzentriertem h, unabhängig von der PCA, mit eigener gemeinsamer symmetrischer Skala. Schwarz entspricht dort q_parallel>−b/||w||, nicht allgemein q_parallel>0.

## Exakte signed Readout-Zerlegung

Unveränderter Readout w,b aus dem Originalcheckpoint:

```text
z = (h-mu) E
a = w E
b_eff = b + w mu
logit = b_eff + sum_k a_k z_k
e_parallel = w / ||w||
q_parallel = h e_parallel
logit = b + ||w|| q_parallel
orthogonal_norm = ||h - q_parallel e_parallel||
```

Alle16 Beiträge werden behalten, mit Vorzeichen. Σa²λ ist die Fit-Logitvarianz; in dieser gepoolten Fitverteilung sind PC-Scores unkorreliert, daher a_k²λ_k/Σa²λ als separate deskriptive Varianzgröße. Das ist weder dasselbe wie λ_k/Σλ noch kausale Wichtigkeit; auf Testdaten können PCs korreliert sein. Keine niedrige PC wird wegen kleiner Varianz entfernt.

h-/Logit-Rekonstruktion auf sämtlichen Fit- und Testbeobachtungen sowie PCA-unabhängige q_parallel-Kontrolle numerisch geprüft. Rechnen in float64, gespeicherte Scores/Beitragsfelder float32; beide Genauigkeiten in results.json. Alle rekonstruierten binären Masken stimmen mit dem Original überein. Rekonstruktionstoleranzen: h float64<1e−10, Logits/parallel<2e−5; gespeicherte float32-Scores h<2e−6, gespeicherte Beitragslogits<2e−5. Hier liegt die tatsächliche maximale Logitabweichung bei ungefähr4e−6.

first_crossings.tsv: pro Testorganismus und allen20 F-Pixeln tatsächlicher first_on, Logits bei first_on−1/first_on, alle16 Einzelbeiträge beider Zeiten und deren Änderungen. Pro Zeitpunkt3 stärkste positive/negative Beiträge als Listen [PC, signed Wert]. crossing_summary.tsv mittelt **erst nach** organismusspezifischer Crossing-Ausrichtung. Maxima gemittelter Beiträge im Bericht sind keine Häufigkeit individueller Gewinner und kein kausales Ranking.

Zwei explizite Nachbarschaften: neighbor_series.tsv/neighbor_delta_1_2.tsv betrachten das Seed-Kreuz aus Task24 (Seed und oben/unten/links/rechts). Die frühe Figure zeigt die erste schwarze Zelle(0,+1) und **deren** vier direkte Nachbarn (0,0),(0,+2),(−1,+1),(+1,+1), mit separaten first_cell_neighbor_series.tsv/first_cell_delta_1_2.tsv. Die drei zusätzlichen Zellreihen stammen nur aus gespeicherten Feldern, kein Neufit oder neuer Rollout. Baseline b_eff als konstante Ebene separat, Δb_eff=0. Figur2 zeigt alle16 Beitragsänderungen1→2 und ihre Summe im Vergleich zum Original-ΔLogit. Der Beitragsebenen-Plot oben wählt die4 größten |mittleren Δa·z| für diese Zelle, die übrigen12 bleiben als Summe sichtbar; explorative Darstellungswahl, keine Basis-/Hyperparameterwahl.

## Vier vorab festgelegte disjunkte Regionen

Die Einteilung steht vor Simulation in plan.json; frühe Zellen anhand Task24 gewählt, keine nachträgliche Anpassung an neue Testdaten.

| Region | Koordinaten (u,v) | Zellen | Fitbeobachtungen |
|---|---|---:|---:|
| early_middle |(−1,+1),(0,+1),(+1,+1)|3|3528|
| remaining_middle |(−4,+1),(−3,+1),(−2,+1)|3|3528|
| upper_and_stem |oberer Balken v=+4,u=−4…+3; Stamm u=−4,v∈{+3,+2,0,−1,−2,−3}|14|16464|
| background |alle übrigen Zellen in[-6,6]², inklusive Seed|149|175224|

Die vier Bereiche decken169 Zellen ohne Überlappung ab. Lokale Kovarianzen ausschließlich aus denselben24 Fitorganismen/all49 Zeiten. Je Region globale regionale Zentrierung für gepoolte Kovarianz. Zusätzliche, exakt additive Komponenten, mit μ_tc=Mean_organism(h), μ_c=Mean_time(μ_tc), μ_R=Mean_cell(μ_c):

```text
C_pooled = C_time + C_organism + C_space
C_time = Mean_t,c [(mu_tc - mu_c)(mu_tc - mu_c)^T]
C_organism = Mean_o,t,c [(h_otc - mu_tc)(h_otc - mu_tc)^T]
C_space = Mean_c [(mu_c - mu_R)(mu_c - mu_R)^T]
```

Alle Nenner Population und alle Zell-/Zeit-/Organismusgewichte gleich. C_time = zeitlicher mittlerer Verlauf bei festgehaltener Zelle; C_organism = zwischen Organismen bei festgehaltener Zelle UND Zeit, einschließlich Organismus×Zeit-Variation; C_space = Unterschiede der zeit-/organismusgemittelten Zellzustände. Eigenwertspektren/PR dieser Komponenten getrennt, keine Vermischung in einer Dimensionsaussage. Eine hohe PR einer Komponente mit winziger Spur bedeutet keine große dynamische Amplitude. Bei3 Zellen hat C_space Rang höchstens2; Nullräume nicht interpretieren.

Hauptwinkel nur zwischen führenden **k=2**-Achsen der gepoolten regionalen Kovarianzen. Effektivvarianzbedingung λ₂>1e−8·Spur für beide Regionen, hier überall erfüllt. Singular values von E_AᵀE_B, Winkel arccos(s), Projektorüberlappung mean(s²). Keine k=3-Suche und keine per-Zell-PCAs. Unterrauminformation ist vorzeichenunabhängig; eigenspektrale Entartung kann sie dennoch begrenzen.

## Ausgaben und Reproduktion

- raw_full.npz: alle32×49 vollständigen h-/Logitgitter, Readout, F-Offsets, Seedpositionen/-Seeds und h0-Hashes.
- pca_basis.npz: μ,C,E,λ,w,b,a,b_eff,e_parallel. eigenvalues.tsv/readout_pc.tsv: Varianz und readoutgerichtete Größen getrennt.
- pc_fields.npz: alle16 Scores und signed Beiträge [32,49,13,13,16], q_parallel/orthogonale Norm/Logits, geometrische Koordinaten/Maske, Testmittel/SD der Scores. Keine Zeit-/Organismusbasiswechsel.
- target_series.npz: Logits und16 Beiträge aller20 F-Zellen auf8 Testorganismen; first_crossings.tsv, crossing_summary.tsv. activation_events.tsv/organism_events.tsv für alle32 Organismen.
- local_subspace_axes.npz: alle regionalen Kovarianzen/Eigenachsen/Spektren, getrennt nach Komponenten. local_subspaces.tsv, regional_eigenvalues.tsv, principal_angles.tsv; exakte Regionkoordinaten in results.json.
- region_test_series.tsv: Deskription von20 F-/149 Hintergrundzellen pro Testorganismus und Zeitpunkt, nicht zu Pseudoreplikaten über Zellen zusammengefasst.
- Genau3 Figuren: pc_time_fields.png, early_readout_contributions.png, spectra_subspaces.png. audit.json, results.json, verification.json, plan.json, organisms.json, manifest.sha256 und Prozesslogs sichern Protokoll/Zahlen.

Serverordner `/home/claus/projects/SymmetricMorpho/25_Hidden_Morphogenetic_Fields`. Vier serielle Batches à8 auf freier physischer GPU1 (UUID GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4, GTX TITAN X), persistente tmux-Sitzung fields25; Simulation PyTorch2.5.1+cu118. PCA/Visualisierung auf CPU ohne NCA-Schritte. In einer separaten neuen Ergebniskopie mit unveränderten Task20-Quellen:

```text
CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4 python -Bu simulate.py
python analyze.py
python report.py
python verify_server.py
python manifest.py
python manifest.py --check
```

RUN_STARTED.json verhindert wiederholte Simulation, results.json verhindert erneutes PCA-Fitting. Bei Fehlern failure.json und Stopp, keine neuen Kohorten oder längeren Horizonte. report.py/verify_server.py arbeiten ausschließlich auf gespeicherten Daten und unveränderter Basis, ohne neue Fits oder Rollouts. Alte Aufgaben/Checkpoints bleiben unverändert. Nach Bericht vollständig STOPP.
