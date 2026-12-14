# Task30 — Dateien und Reproduktion

Abgeschlossener Drei-Modi-Vergleich ausschließlich an D=(-4,+1), row23,col20. Bericht: [ERGEBNISSE.md](ERGEBNISSE.md). Originalmodell Task20-F-R1, Task25-IDs24…31 bei t48, Beobachtung τ0…64. Vier Figuren, alle zwölf vorzeichengetrennten Bedingungen; keine optionale A-Kontrolle.

## Ablauf und Herkunft

`Task30.txt` ist die unveränderte Aufgabe. `plan.json` wurde vor dem ersten Versuch festgelegt und nicht überschrieben. `attempt1/` bewahrt den ersten fehlerhaften Replay-Code samt Traceback, Startmarker und identischem Plan. Nach dem ausdrücklich vom Nutzer freigegebenen einmaligen Neustart (`restart_authorization.json`) sind die Dateien im Hauptordner die abgeschlossenen Ergebnisse. Nicht erneut simulieren: `experiment.py` besitzt einen Startmarker-Schutz. Die zusätzliche Rechenarbeit des verworfenen ersten Full-Laufs ist im Bericht offengelegt; Frozen wurde nie neu berechnet.

`model.py` ist byteidentisch zum Task20-Original; `directions.npz` und `conditions.tsv` sind direkte Task29-Kopien. Alle Quellhashes stehen im Plan. Task25-Daten sind bereits seedrelativ und enthalten kein eigenes θ-Array: θ=0 folgt aus dem ursprünglichen Variant-B-Audit und dem Nachweis eingefrorener Winkel. Im vorliegenden Full-Lauf wird θ in jedem Schritt bitweise kontrolliert.

## Vollständige Arrays

- `full_trajectories.npz/h`: (8,13,65,24,24,16), Achsen Organismus24…31, Bedingung0…12, τ0…64, Zeile, Spalte, Kanal. Bedingung0 ist jeweils die eine ungestörte Kontrolle; danach P+,P−,O2+,O2−,OR+,OR− bei0,10 und dieselbe Reihenfolge bei0,40. `logits`: (8,13,65,24,24). Zusätzlich Zielmaske, initiale Vollgitter, IDs/Zeiten, tatsächliche initiale Pulse und statisches θ-Endarray (8,13,24,24), dessen Unverändertheit während des Laufs geprüft wurde.
- `replay_trajectories.npz/h`: (8,13,65,16). Die gespeicherte Bedingung0 ist die redundant frei entwickelte Replay-Kontrolle; die primäre Kontrollreferenz steht explizit in `primary_control_h` und `primary_control_logits` und entspricht Full-D. Beide sind an allen Zeiten bitgleich. `control_neighbors`: (8,65,4,16), Reihenfolge N,S,E,W. Eingangsnachbarn beiτ erzeugen den Schritt τ→τ+1. Die Nachbarn werden ausschließlich aus Full-Bedingung0 gelesen, niemals aus einem Pulszweig.
- `frozen_reference.npz`: direkt extrahierte Task29-D-Zustände `h` (8,13,65,16), `logits`, tatsächliche Pulse, bereits berechnetes `R`, `d_pair`, `strong_sync`, Kontrolldrift und Kontrollschritte; keine neue Simulation. Bytegleichheit mit Task29 wird verifiziert.
- `metrics.npz`: Modusachse immer FROZEN,REPLAY,FULL. `central_h`: (3,8,13,65,16); `central_logits`/`binary`: (3,8,13,65). `R`, `d_pair`, `delta_logit`: (3,8,12,65), nur echte Pulse. `d0`: (8,12), tatsächliche Pulsnorm in float64. `drift`: (3,8,13,65), Abstand zum ursprünglichen zentralen h*(48); `control_step`: (3,8,64), Indexτ bezeichnet τ→τ+1. Keine Normierung durch null für die Kontrollen.
- Ebenfalls in `metrics.npz`: `paired_log_ratios` (8,12,3), Reihenfolge FULL/FROZEN, FULL/REPLAY, REPLAY/FROZEN; δ=10⁻⁸. `target_error`: (8,13,65), `pair_error`: (8,12,65), Pixelanzahlen im vollständigen Full-Gitter. `whole_grid_L2`, `whole_grid_RMS`, `whole_grid_normalized_L2`: (8,12,65). `shell_L2`/`shell_RMS`: (8,12,65,5), toroidale Chebyshev-Schalen0,1,2…3,4…6,7…12 mit Zellzahlen1,8,40,120,407. `direct_neighbor_L2`: (8,12,65,4), Reihenfolge N,S,E,W. RMS pro Komponente = L2/√(16×Zellzahl).

## Tabellen und Figuren

- `individual_results.tsv`: alle288 Modus×Organismus×Puls-Zeilen, R64/Min/Max, spätes Mittel, Synchronisation, Nichtmonotonie, Drift, ΔLogits und binärer D-Readout.
- `aggregate_results.tsv`:36 Gruppen mit je n=8, Mittel/Median/SD/Spannweite, späte Fläche, Erfolg und verbliebener 16D-Differenz trotz identischem Readout.
- `time_summary.tsv`:36×65 Zeitpunkte mit Organismusstreuung. Alle individuellen Verläufe bleiben vollständig in NPZ.
- `paired_results.tsv`:96 gepaarte Rohendwerte, untransformierte Differenzen und Logquotienten; `organism_summary.tsv`:8 unabhängige Ausgangsorganismen mit vorab festgelegter Mittelung über zwölf Bedingungen.
- `control_results.tsv`:24 Kontrollen; `full_control_results.tsv`:acht Vollmaskenkontrollen; `full_grid_results.tsv`:96 komplette Fehler-/Distanzzusammenfassungen. Dauer = Anzahl gespeicherter Zeiten mit wenigstens einem Fehler; −1 kennzeichnet fehlenden ersten/letzten Fehlerzeitpunkt.
- `full_spatial_time.tsv`:96×65 individuelle Zeitpunkte mit Ganzgitter-, Schalen-, Nachbar- und Maskenmetriken.
- `summary.json` und `analysis.log`: numerische Kurzfassung. Vier PNG-Hauptabbildungen; loggrafische Böden werden stets ausgewiesen, Rohdaten bleiben unverändert.

## Prüf- und Analyseprogramme

Alle Python-Dateien mit zwei Leerzeichen pro Einrückungsstufe. Originalversuch: Research-PC CPU-only, zwei PyTorch-Threads. Vollständige Simulation wird nicht wiederholt.

1. `prepare.py`: einmalige Planerstellung nach vollständiger Quellenmanifestprüfung, Schutz gegen Überschreiben.
2. `experiment.py`: exakt die geplante Simulation; Schutz durch `RUN_STARTED.json`, bei Fehler `failure.json`, keine automatische Wiederholung. Initialpuls durch byteidentische Übernahme der Task29-Startzustände. Keine stochastischen Masken, kein Clamp.
3. `analysis.py`: nur gespeicherte Daten → TSV/JSON/NPZ und vier Figuren. `report.py`: nur gespeicherte Ergebnisse → dieser Text und ERGEBNISSE.md.
4. `verify.py --read-only`: Quellen-, Impuls-, Metrik- und Vollmaskenprüfungen; unabhängig in NumPy ausgewertete gespeicherte Übergänge statt neuer verketteter Rollouts. Dafür NumPy und PyTorch (Gewichte lesen). Float64-Vergleiche von Metriken plattformübergreifend mit engen atol/rtol von10⁻¹²; gespeicherte Quellen und Pulse per SHA bzw. Bytegleichheit. Übergangsfehlergrenze5×10⁻⁶, Logitfehlergrenze10⁻⁵.
5. `source_audit.py --read-only`: alle ursprünglichen SHA-Manifeste von Task20/25/29 prüfen. Ohne Flag schreiben die beiden Prüfprogramme ihre JSON-Ergebnisse.
6. `python manifest.py --check`: vollständiges Paket prüfen; `manifest.py` ohne Flag schreibt ein neues Manifest und ist nur bei absichtlicher Neupaketierung nötig.

Für Analyse/Verifikation `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2` setzen; für Grafiken außerdem Matplotlib. Ausgelieferte Grafiken wurden auf dem Research-PC erstellt und visuell geprüft. Analyse benötigt keine GPU. CPU-Torch und Matplotlib-Versionen können bei Reproduktion geringfügig andere numerische Rundungen bzw. Grafikdetails erzeugen; maßgeblich sind Originalarrays und SHA-Manifest.

`audit.json` dokumentiert exakte Anfangs-/Replay-Kontrollgleichheit und unveränderte Gewichte/Winkel; `verification.json`/`.log` unabhängige Prüfungen, `source_manifest_audit.json`/`source_audit.log` unveränderte Quellen. `run.json` nennt Laufzeit, Rohdaten- und Programmhashes sowie die Freigabe des zweiten Versuchs. `manifest.sha256` umfasst alle Dateien einschließlich des ersten Abbruchs, außer sich selbst und Python-Caches.

Serverkopie: `/home/claus/projects/SymmetricMorpho/30_Collective_Stabilization_D`. Persistenter Neustart in tmux `collective30_retry`; abgeschlossen, keine laufenden Rechnungen. Keine Änderung an alten Aufgaben. Nach Task30 Stopp.
