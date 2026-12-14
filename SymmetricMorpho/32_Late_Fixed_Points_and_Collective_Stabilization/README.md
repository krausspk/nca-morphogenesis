# Task32 — Lokale späte Stabilität und Kopplung

Wissenschaftlicher Bericht: [ERGEBNISSE.md](ERGEBNISSE.md), mit explizitem `epistemic_status`. Originales Task20-F-R1, acht vorab festgelegte Task31-IDs0…7, unveränderte Vollzustände bei globalt=10.000. Keine Neuberechnung der Task31-Lebensdauerverläufe. Task30-Pulsdefinitionen bytegleich übernommen, einmaliger Puls, kein Reset. Alle neuen Python-Dateien mit zwei Leerzeichen je Einrückungsstufe.

## Quellen und Prospektivität

`Task32.md`, `plan.json`, `organisms.json`, `RUN_STARTED.json`, `initial_states.npz` sichern Aufgabe, vorab festgelegte Bedingungen, Seeds und tatsächliche Startzustände. `model.py` ist eine bytegleiche Originalkopie. `directions.npz` und `conditions.tsv` entsprechen Task30. Gegenüber den früheren Task25-Pulsversuchen ist dies eine andere unabhängige Kohorte: kein gepaarter Altersvergleich.

`initial_states.npz/h`: (8,24,24,16), `initial_D`: (8,13,16), `actual_impulses`: (8,13,16), Kontrolle0 hat Puls0. Zielmaske, ursprüngliche Logits und IDs/Datenseeds sind enthalten. D=row23,col20, u=−4,v=+1. Nachbarreihenfolge N,S,E,W entspricht row22,col20 / row0,col20 / row23,col21 / row23,col19.

## Dynamikarchive

`primary_256.npz` ist die unveränderte GPU-float32-Basisrechnung, `primary_1024.npz` ihre prospektive Fortsetzung für die sechs Dosis0,40-Bedingungen. `precision64_256.npz`/`precision64_1024.npz` sind dieselben Startzustände und tatsächlichen Pulse, exakt nach float64 übernommen, mit unveränderter Regel und lediglich höherer Rechenpräzision. Keine neuen unabhängigen Organismen.

In jedem Archiv:

- `h`: (3,8,K,T,16), Modus FROZEN/REPLAY/FULL, Organismus, Bedingung, gespeicherte Zeit, Kanal. `logits`: (3,8,K,T). Die Kontrolle ist Bedingung0. `condition_ids` benennt globale Task30-Bedingungsnummern; Basis K=13,T=257, Fortsetzung K=7,T=769 mit τ=256…1024. Der Anfang256 der Fortsetzung wiederholt den Endpunkt der Basis; bei Zusammenführung nur einmal verwenden.
- `central_step`: (3,8,K,T), 16D-L2-Schrittnorm. Der erste Eintrag eines Archivs ist nur Platzhalter0; bei Fortsetzung liefert die Basis den echten Schritt nach256. `whole_grid_step_RMS`: (8,K,T), nur FULL, pro9216 Komponenten.
- `central_to_original`: (3,8,K,T), absoluter Abstand zum ursprünglichen späten D. `whole_grid_to_original_RMS`: (8,K,T), FULL gegenüber ursprünglichem Gewebe, getrennt vom gepaarten Puls-Kontroll-Abstand.
- `whole_grid_pair_L2`: (3,8,K−1,T). Für FROZEN/REPLAY trägt definitionsgemäß nur D zur Paardifferenz bei. FULL wird über sämtliche576×16 Komponenten berechnet. RMS = L2/96.
- `packed_masks`: (3,8,K,T,72) uint8, `np.unpackbits(...,axis=-1)` ergibt alle576 binären Pixel row-major. Im Frozen-Modus bleibt die Außenmaske statisch, im Replay folgt sie der ungestörten Full-Kontrolle. Die tatsächliche Full-Dynamik wird gesondert geprüft; keine bloße Prüfung von D.
- `full_pair_L2_maps`: primär (8,K−1,T,24,24), float32-kompakt gespeicherte per-Zell16D-L2-Differenzen. In Präzisionsarchiven leer; dort bleiben zentrale und Ganzgitter-Normen sowie Snapshots in voller float64-Präzision erhalten. Ganzgitternormen selbst werden in beiden Präzisionen aus float64-Differenzen berechnet.
- `full_snapshot_h` und `full_snapshot_times`: Vollzustände bei0,1,16,64,255,256; Fortsetzung256,512,1023,1024. Achsen Zeit,8,K,24,24,16. Keine dichte Vollgitter-Zeitreihe erforderlich.
- `control_neighbors`: (8,T,4,16) ungestörte FULL-Werte, Eingang beiτ treibt Replay-Schrittτ→τ+1. `endpoint_full_h`, `endpoint_full_next`, `endpoint_next` dienen der Ein-Schritt-Punktdiagnostik am Ende; die zusätzliche Funktionsauswertung ist kein weiterer gespeicherter Trajektorienzeitpunkt.

Die `*_metrics.npz`-Dateien enthalten dazu vollständiges R und d mit Form(3,8,K−1,T), zentrale/Ganzgitter-Abstände, Zeit- und Bedingungsachsen, Fehlerzählungen und ΔLogits. R benutzt die tatsächliche initiale Pulsnorm, auch in der Fortsetzung; dort wird nicht neu durch den Abstand bei256 dividiert. Kontrollen erhalten keinen undefinierten R-Wert.

## Fixpunkt- und Präzisionsdateien

`fixed_analysis.npz`: unveränderte Referenzvollgitter, CPU-Ein-Schritt-Werte in32/64Bit, feste Nachbarwerte, lokale16×16-Jacobians32/64 und acht lokale numerische Rootnäherungen mit deren float64-Jacobians. Diese lokalen Punkte wurden nie in Pulsversuche eingesetzt. Sie sind keine globalen Gewebefixpunkte.

`fixed_analysis.json` ist die ursprüngliche CPU-Diagnostik. `fixed_point_results.tsv` ergänzt größte Singularzahlen, Nah-an-eins- und ReLU-Knickflags. `reference_precision.tsv` trennt ausdrücklich GPU32-, CPU32- und CPU64-Residuen. Maximalnorm und RMS der16D-Zellnormen unterscheiden sich vom Komponenten-RMS; Zellnorm-RMS ist viermal Komponenten-RMS. `local_eigenvalues.tsv` enthält alle komplexen Eigenwerte je Organismus, Punkt und Präzision. Nichtnormale Verstärkung ist trotz ρ<1 möglich.

## Tabellen, Kriterien und Abbildungen

`individual_results.tsv` enthält alle Modus×Organismus×Puls-Fälle je Präzision und berichtetem Horizont; `aggregate_results.tsv` je Gruppe n=8 mit Mittel/Median/SD/Spannweite und Erfolgszahlen. 96 Bedingungen sind keine96 unabhängigen Organismen. `time_summary.tsv` enthält vollständig abgetastete Gruppenmittel und Streuungen, individuelle Verläufe bleiben im h-Archiv. `paired_results.tsv`, `precision_comparison.tsv` und `control_results.tsv` behalten Rohwerte und Unterschiede.

Initialrate g=−ln(R16)/16, R1/R16 ebenfalls archiviert. Synchronisation: alle letzten64 R<0,01. Numerische D-Nähe: alle letzten32 absoluten Abstände≤10⁻⁵. Gekoppelte mikroskopische Nähe verlangt zusätzlich alle letzten32 Ganzgitter-RMS≤10⁻⁶. Diese Toleranzen sind keine Gleichheit letzter Bits und kein asymptotischer Stabilitätsbeweis. Einzelfall-Ruhe: letzte32 zentrale Schritte≤10⁻⁶; bei FULL zusätzlich alle Ganzgitter-Schritte pro Komponente≤10⁻⁷.

`extension_decision.json` dokumentiert die Regel und alle Auslöser. Nur die vorab benannten Bedingungen7…12 durften verlängert werden; alle lösten aus. Bedingungen1…6 enden bei256, ohne spätere absolute Rückkehrbehauptung. Endfenster in Fortsetzungsmetriken bezeichnen das entsprechende1024-Ende; Minima/Maxima/Nichtmonotonie dort beziehen sich auf den gespeicherten Abschnitt256…1024. Die Kurvenabbildung setzt die beiden Abschnitte korrekt zusammen. R-Anstieg>10⁻⁵ ist nur ein numerischer Nichtmonotonie-Deskriptor; Normextrema sind kein vollständiger16D-Oszillationstest.

Vier PNG-Figuren: alle zwölf Erholungskurven, Endabstände/Ganzgitterrückkehr, lokale Spektren/Residuen/Präzision, räumliche Restunterschiede/Vollmaskenprüfung. Die Skalierung nennt grafische Böden, Rohwerte werden nicht gekappt. FROZEN und REPLAY überlagern sich in der primären float32-Rechnung exakt; Orange ist zur Erkennbarkeit gestrichelt.

## Reproduzierbare Programme

`prepare.py` erzeugt den prospektiven Plan und prüft Quellen; `dynamics.py` enthält die genaue lokale Originalregel mit explizitem Broadcasting. `experiment.py` berechnet nur die geplanten Basen und ausgelösten Fortsetzungen, mit Startmarker gegen stilles Überschreiben und `failure.json` im Fehlerfall. Keine wissenschaftlichen Läufe fehlgeschlagen. `analysis.py` erzeugt ausschließlich aus gespeicherten Daten Metriken, Tabellen und Figuren; `report.py` erzeugt README und Ergebnisbericht.

`verify.py --read-only` prüft Quellen, Pulsidentität, Startzustände, Verlängerungsregel, alle lokalen gespeicherten Übergänge unabhängig in NumPy, Vollgitter-Snapshot-Nachbarzeiten und Endpunkt-Funktionswerte, analytische Jacobians, Rootresiduen, gepackte Masken und Ganzgitternormen. Keine neuen verketteten Rollouts. Übergangstoleranzen5×10⁻⁶ in32Bit und10⁻¹¹ in64Bit; die tatsächlichen Fehler stehen in `verification.json`. `source_audit.py --read-only` verifiziert alle unveränderten Originalmanifeste20…31. Ohne Flag werden Prüf-JSONs geschrieben. `python manifest.py --check` prüft das fertige Paket; ohne Flag nur bei bewusster Neupaketierung verwenden.

Originalrechnung auf physischer GPU1, `CUDA_VISIBLE_DEVICES=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, deterministische PyTorch-Algorithmen, TF32aus. Originalumgebung PyTorch2.5.1+cu118 auf GTX TITAN X. Keine SciPy-Abhängigkeit: lokale Verfeinerung über eigene gedämpfte Newton-Schritte mit NumPy16×16-Lösung und exaktem Autograd-Jacobian. Analyse benötigt NumPy/Matplotlib und CPU-PyTorch zum Gewichte-Lesen. `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2` genügen. Alle Quellen und ursprünglichen Experimente bleiben unverändert.

Audit und Laufmetadaten: `audit.json`, `run.json`, `experiment.log`, `verification.json`/`.log`, `source_manifest_audit.json`/`source_audit.log`. `manifest.sha256` schützt alle Dateien außer Caches und sich selbst. Serverkopie `/home/claus/projects/SymmetricMorpho/32_Late_Fixed_Points_and_Collective_Stabilization`, persistenter Start tmux `late32`, vollständig abgeschlossen. Keine automatische Folgeaufgabe.
