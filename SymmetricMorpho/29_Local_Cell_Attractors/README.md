# Task29 — Lieferumfang und Reproduktion

Der abgeschlossene lokale 16D-Test betrifft ausschließlich das originale F-R1 (Task20, Update 2500) und die acht vorab festgelegten Task25-Endzustände. Wissenschaftliche Auswertung: [ERGEBNISSE.md](ERGEBNISSE.md).

## Dateien

- `Task29.txt`: unveränderte Aufgabenbeschreibung; `plan.json`: vor dem Versuch festgelegter Plan; `positions.tsv` und `conditions.tsv`: eindeutige Reihenfolge.
- `directions.npz`: P, O2, OR und unveränderter Readout w/b. Keine neue PCA-Anpassung.
- `local_trajectories.npz`: vollständige lokale 16D-Zustände und Logits; keine Ausdünnung.
- `metrics.npz`: vollständige paarweise Distanzen, R, Drift, Kontrollschritte, ΔLogits, beide binären Readouts und Jacobian-Kennzahlen.
- `organism_results.tsv`: 1152 Einzeltests; `aggregate_results.tsv`: 144 Bedingungen, jeweils n=8; `time_summary.tsv`: 144×65 Zeilen.
- `control_results.tsv`: 96 Kontrollen; `jacobian_results.tsv`: 192 Kontroll-Jacobians; `summary.json`: kompakte Zusammenfassung.
- `01_…png` bis `04_…png`: die vier vorgegebenen Abbildungen.
- `audit.json`, `run.json`, `RUN_STARTED.json`, `experiment.log`: ursprünglicher Serverlauf. `verification.json`: unabhängige Prüfung; `source_manifest_audit.json`: Quellmanifeste; `manifest.sha256`: alle ausgelieferten Dateien außer sich selbst und Python-Caches.

## Array-Konventionen

`h`: (8,12,13,65,16), Achsen Organismus24…31, OrtA…L, Bedingung0…12, τ0…64, Kanal. `logits`: (8,12,13,65). Bedingung0 ist die einmal berechnete Kontrolle. Danach Dosis0,10 und0,40, innerhalb jeder Dosis P+, P−, O2+, O2−, OR+, OR−. `frozen_patches`: (8,12,3,3,16), `initial_centers`: (8,12,16), `actual_impulses`: (8,12,13,16), `theta`: (8,12,13) gleich Null. Die Kontrollpulse sind Null und besitzen keinen definierten R-Wert; `metrics.npz/R` enthält nur die zwölf echten Pulse, Form (8,12,12,65).

`Jacobians`: (8,12,2,16,16), Zeiten0 und64. `Jacobian_fn_values`: (8,12,2,16); bei64 ist dies nur die Punktdiagnostik F_N(h_control64), keine zusätzliche gespeicherte Zeitprobe. `Jacobian_hidden_preactivations`: (8,12,2,64). `control_step`: (8,12,64), Indexτ bezeichnet den Übergang τ→τ+1. `drift`: (8,12,13,65), jeweils Abstand zum ursprünglichen zentralen h*(48). `delta_logit`: (8,12,12,65), immer Puls minus Kontrolle. `binary`: (8,12,13,65), Schwarz genau bei Logit>0. Alle weißen Zielorte sind Teil des vollständigen F-Musters.

Die Originalquelle enthält keine θ-Arraydatei; θ0 wird aus Task25-Variant-B-Audit und dessen Nachweis eingefrorener Winkel übernommen. Die Vollgitter sind bereits seedrelativ. Die Richtungs-, Norm-, Sofortlogit- und lokalen Update-Prüfungen sowie die genauen Toleranzen stehen im Plan und Audit.

## Programme

Alle neuen Python-Dateien verwenden zwei Leerzeichen je Einrückungsstufe. `model.py` ist bytegleich zum Original aus Task20.

1. `prepare.py` erzeugte Plan und Richtungen vor der Ausführung, bricht bei vorhandenem Plan ab.
2. `experiment.py` führte den einzigen Versuch auf CPU mit zwei PyTorch-Threads aus. Es bricht bei vorhandenem `RUN_STARTED.json` ab und darf nicht nochmals gestartet werden. Fehlgeschlagene Assertions schreiben `failure.json` und beenden den Versuch; keine automatische Budgeterweiterung.
3. `analysis.py` berechnet ausschließlich aus gespeicherten Zeitreihen TSV/JSON/NPZ und die vier Figuren; `report.py` erzeugt diesen Text und den Ergebnisbericht aus den gespeicherten Kennzahlen. Keine Simulation.
4. `verify.py --read-only` prüft Quellhashes und alle gespeicherten Übergänge unabhängig in NumPy sowie die Jacobians analytisch. Keine verkettete Ausführung einer neuen Zeitreihe. Ohne Flag wird `verification.json` geschrieben.
5. `source_audit.py --read-only` prüft die vorhandenen SHA-Manifeste von Task20 und25. Ohne Flag schreibt es `source_manifest_audit.json`.
6. `python manifest.py --check` prüft den fertigen Lieferumfang. Nur bei bewusster Neupaketierung `python manifest.py` aufrufen.

Analyse benötigt NumPy und Matplotlib; Verifikation zusätzlich PyTorch zum Lesen der Originalgewichte. Lokal verwendet: Python3.9, NumPy, Matplotlib, PyTorch2.8.0+cpu. Originalversuch: PyTorch2.5.1+cu118 auf dem Research-PC, CPU-only. Grafische Versionsunterschiede betreffen ausschließlich reproduzierte Abbildungen; maßgeblich sind gespeicherte Rohdaten, Tabellen und Manifest. Bei großen BLAS-Threadzahlen kann die NumPy-Verifikation langsam sein; `OPENBLAS_NUM_THREADS=2` und `OMP_NUM_THREADS=2` sind ausreichend.

Serverkopie: `/home/claus/projects/SymmetricMorpho/29_Local_Cell_Attractors`. Persistenter Ausführungsstart erfolgte in tmux-Sitzung `local29`; der Job ist abgeschlossen. Keine GPU benutzt. Quellen aus älteren Aufgaben werden nur gelesen. Nach dem Bericht erfolgt keine Task30.
