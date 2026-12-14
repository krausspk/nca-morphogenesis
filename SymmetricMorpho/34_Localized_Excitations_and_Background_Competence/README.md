# Task34 — Daten und Reproduktion

`Task34.md` ist die unveränderte Aufgabenbeschreibung. Ergebnisinterpretation: `ERGEBNISSE.md`; `summary.json` maschinenlesbar. Kein Training. Unverändertes Task20-F-R1; Originalquellen und Task33 bleiben unangetastet.

## Ablauf und Befehle

`prepare.py` wurde einmal vor neuen Ergebnissen ausgeführt. Der Plan bindet Task33-Hashes, Quellen, erste acht Präzisions-IDs, Schwellen, Fitregeln, zusätzliche Bedingungen und Beobachtungshorizonte. Der wissenschaftliche Lauf ist durch `RUN_STARTED.json` gegen unbeabsichtigten Neustart geschützt.

Server, persistent in tmux `localized34`:

```sh
cd /home/claus/projects/SymmetricMorpho/34_Localized_Excitations_and_Background_Competence
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/claus/projects/Morphogenesis/.venv/bin/python -u experiment.py > experiment.log 2>&1
# Unabhängiger Audit nach Bereitstellung der abgeleiteten Abstandskarten:
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/claus/projects/Morphogenesis/.venv/bin/python verify.py --read-only
```

Nicht im fertigen Archiv erneut ausführen; um eine ausdrücklich gewünschte neue Rekonstruktion durchzuführen, separate neue Ausgabekopie verwenden. Auswertung ohne erneute Simulation, lokal mit NumPy/SciPy/Matplotlib/PyTorch:

```sh
python analysis.py > analysis.log
python figures.py
python report.py
python manifest.py --check
```

Ohne `--read-only` schreibt die Verifikation `verification.json`. `manifest.py` ohne Flag erstellt die Prüfsummen erst nach vollständigem Abschluss. Die Prüfung auf dem Server verwendet dessen dokumentierte Torch-Version für bitweise Vergleiche. Geräte-/Versionswechsel garantieren keine Bitidentität. Die verwendeten Auswertungs-Versionen stehen in `analysis_environment.json`.

## Koordinaten und Einheiten

Arrayachsen row,col,channel; Seed bei row0,col0, u=col mod24, v=−row mod24. Karten werden um zwölf Zeilen/Spalten verschoben, ausschließlich zur Darstellung. Der 24×24-Torus wird nicht geöffnet oder beschnitten. Ziel genau20 schwarze Zellen, Seed weiß. θ überall0°. Primärabstand zum F = Minimum periodischer Manhattan-Distanzen zu den festen20 schwarzen Zielzellen; F-euklidisch und Seed-Manhattan separat. „Remote“ hier dF≥4 oder ≥8, „adjacent“ dF=1.

D = 16D-Zell-L2, Readoutänderung in Logit-Einheiten, ΣD² in Zustand². Komponenten-RMS = Gesamt-L2/96 bei576×16 Komponenten. Projektion auf normiertes w: ||Δh||²=(Δh·û)²+||Δhorth||². τ=0 nach einmaligem Puls, T=Gewebealter vor Puls, t=absolute ursprüngliche Reifezeit. F-Erfolg = gesamte576-Pixel-Maske korrekt. Bestätigungszeit = Abschluss16 korrekter Masken, keine Verschiebung um16 statt15.

## Primäre Arrays

- `reference.npz`: hstar/root `(16,)`, seedless_endpoint/seeded_endpoint/bg_next64 `(64,24,24,16)`, target `(24,24)`, uniformer hstar-Schrittrest. Endpunkte aus Task33 bei10000 unverändert übernommen; bg_next64 ist ein einzelner float64-Schritt ab float32-Endzustand.
- `reconstruction64.npz`: `h_t` `(2,8,24,24,16)` bei0,1,2,4,8,16,32,64,128,256,512,1024,9999,10000; Zweig0=NO_SEED, Zweig1=gewöhnlich SEED. `next10000` gleicher Shape. Vollständige Rekonstruktion von identischen promovierten Task33-Anfangsarrays.
- `cohorts/NAME.npz`: n unabhängig verrauschte Hintergründe oder explizit deterministische homogene Kontrollen; IDs original Task33. `h_start`, `h_1024`, `h_final` `(2,n,24,24,16)`; Zweig0=zeitgleich fortgesetzte ungesäte Kontrolle, Zweig1=Intervention. `h_start` unmittelbar nach Puls. `h_final` bezieht sich auf individuellen `horizon` `(n,)`, nicht immer dasselbe τ.
- `packed_masks` `(M+1,2,n,72)`, `np.unpackbits(...,axis=-1).reshape(M+1,2,n,24,24)`, Standard-Bitorder big; gesamte576-Zellmaske in jedem Update. M=1024 oder10000. **Nur0…horizon[i] gültig**. Danach sind Paddingmasken0 und Fehler/Counts−1, Margen/Energie NaN; niemals als beobachtetes Weiß interpretieren.
- `errors`,`false_positive`,`false_negative`,`control_black`,`min_correct_margin`,`energy` `(M+1,n)`; Fehler beziehen sich nur auf Interventionszweig und das F, Kontrollcount auf schwarzen ungesäten Zustand. `min_correct_margin` Minimum über alle576 Zielzeichen-Logits; energy=ΣD² gegenüber gepaarter Kontrolle.
- `first_correct`,`confirmation`,`first_black` `(n,)`: −1 bedeutet durch eigenen Horizont nicht beobachtet. `first_black_rc` `(n,2)` lexikografisch erste schwarze Zelle zum ersten schwarzen Zeitpunkt, nicht behauptet einzige schwarze Zelle. `uninterrupted` `(n,)` ist die bedingte Aussage „kein Fehler ab Bestätigung“; ohne Bestätigung technisch True, im Ergebnistableau ausdrücklich undefiniert/leer. `residual_component_RMS` `(2,n)` aus ausgehendem Einzelschritt am individuellen Endpunkt.
- `early_h` `(12,2,min(8,n),24,24,16)`, Zeiten `early_times` =0,1,2,4,8,16,32,64,128,256,512,1024. Vollpräzise16D, keine PCA. Zu den ersten acht IDs je Kohorte, keine Auswahl nach Ergebnis.
- `noise_arrays.npz`, wenn ausgelöst: unabhängige zero-mean-distribution Gaussian-Arrays `(8,24,24,16)` fürσ=.01/.05, Seeds340000/340001. Empirische Stichprobenmittel werden nicht künstlich abgezogen. Identische Arrays in gepaarten Seed-/No-Seed-Kontrollen. Dosis2 wird nicht erneut berechnet, sondern aus primärer Kohorte IDs0…7 wiederverwendet.

## Abgeleitete Tabellen

- `geometry.npz`: drei eindeutig benannte periodische Abstandskarten und Zielmaske.
- `localization_maps.npz`: D/dl/orth, jeweils `(64,24,24)` für float32 oder `(8,24,24)` float64, gepaarte bzw. gemeinsame empirische hstar-Referenz. dl=w·Δh, nicht erneut gerundete Differenz zweierfloat32 Logits.
- `per_cell_localization.tsv`: alle Zellen, IDs, Präzision/Referenz, drei Abstände, D, signiertes dl und orthogonale Norm.
- `spatial_profiles.tsv`: pro unabhängiger ID und Schale Anzahl, Mittel, Median, q10/q90 über Zellen. Keine Zellen als unabhängige Stichproben.
- `remote_distances.tsv`: min/Median/Mittel/q90/max der entfernten weißen Zellen pro Lauf, zusätzlich Bezug zur verfeinerten Nullstelle.
- `energy_localization.tsv`, `white_thresholds.tsv`: run-level Mittel/SD und Bootstrap95-Intervalle, Schwellen .1/.01/.001/1e-6, Zählernenner je Region explizit.
- `decay_fits.tsv`: vollständige Sensitivitätsmatrix, mindestens5 nutzbare verschiedene Distanzen, ausgeschlossene Abstände immer benannt. Alle Modelle gleiche Schalen und Log-Fehlerskala. `decay_primary.json` enthält punktweise Residuen/Vorhersagen; `decay_uncertainty.json` run-level Variabilität und Bootstrap. Keine Konfidenzintervalle aus fälschlich unabhängigen Zellen.
- `directional_profiles.tsv`: vier seedbezogene Strahlen, Abstände0…11, Lage zum tatsächlichen F sowie Laufmittel/SD/min/max.
- `early_spread.tsv`: erste acht vorab bestimmte IDs, tatsächliche D-Energie, maximale Zellnorm und Distanz/Anzahl von Zellen über D≥10⁻³ je gespeichertem frühen Zeitpunkt. `cohort_timeseries.tsv`: gemeinsame ausgewählte Zeitpunkte mit tatsächlichem Nenner, Hamming/FP/FN/Marge und Normenergie; vollständige Zeitreihen bleiben in NPZ.
- `per_run_outcomes.tsv`: vollständige Erfolge/Zensierung/Bestätigung/Persistenz/Horizonte/Fehler/FP/FN/Margen/erste schwarze Zelle/Restaktivität.
- `mature_field_comparisons.tsv`: bei gleichem τ und gleicher ID/Präzision Abstand zum gewöhnlichen Task33-F bzw. dessen vollständiger float64-Rekonstruktion. Erfolg separat markiert; fehlgeschlagene Zustände nicht als zweites F interpretieren.
- `late_checkpoint_drift.tsv`: Komponenten-RMS von archivierten Task33-Spätcheckpoints zu 10000, beide Zweige und alle 64 IDs.
- `cohort_records.json`, `conditions.json`, `run.json`, `verification.json`: tatsächliche Arme, Auswahlregeln, Horizonte, Hashbindung und Kontrollen. `plan.json` ist der vorher festgelegte Plan.

## Grenzen

Uniforme additive Kontrollen deterministisch n=1, uniforme Ersatzkontrollen acht Seedvektoren ohne unabhängige Gewebe. Wilsonintervalle nur für die unabhängigen verrauschten Hintergründe. Die acht float64-Fälle sind Präzisionskontrollen derselben IDs, keine zusätzlichen unabhängigen Replikate. Numerische Stagnation ist kein Fixpunktbeweis; uniforme Nullstelle kein Globalstabilitätsbeweis; Exponentialfit kein unendlich lokalisierter Attraktor. Keine Folgeexperimente nach Task34.
