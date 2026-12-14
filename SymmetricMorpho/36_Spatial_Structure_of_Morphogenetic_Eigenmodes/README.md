# Task36 — Reproduktion und Daten

`Task36.md` enthält die unveränderte Aufgabe. Interpretation, Grenzen und englischer Ergebnisabsatz stehen in `ERGEBNISSE.md`; Kennzahlen in `summary.json`, unabhängiger Audit in `verification.json`.

## Quellen und Ressourcen

Unverändertes Task20-F-R1, Task35-W/F0/Jacobians. `plan.json` bindet Checkpoint, Task35-Archive, Task34-Referenz und frühere Manifeste. Keine neuen Eigenrechnungen: alle45 ausgewählten Eigenpaare stammen aus dem verifizierten128er-Arnoldi-Archiv; die alte dichte Eigenwertliste bestimmt die erwarteten Anzahlen11/45.

Server: `/data/claus/private/SymmetricMorpho/36_Spatial_Structure_of_Morphogenetic_Eigenmodes`. Der Projektpfad `/home/claus/projects/SymmetricMorpho/36_Spatial_Structure_of_Morphogenetic_Eigenmodes` ist ein Verzeichnis-Symlink dorthin. Alle neuen Dateien werden auf dem Datenmount geschrieben; keine großen Systempartitionsarchive. Reserve5GiB/5000 Inodes, geschätzter Spitzenplatz128MiB, maximale Ausgabe512MiB, geschätzter RAM2GiB. Tatsächlicher Start-/Abschlussstatus in `environment.json`, `resource_audit.json` und Startdateien. Vorab wurden Mounts, freie Bytes und Inodes geprüft. Python `/home/claus/projects/.venv-task35/bin/python`, ursprüngliches Torch2.5.1+cu118, NumPy2.5.4 und SciPy1.16.3; keine Paketänderungen nötig. Alle neuen CPU-Rechnungen zwei Threads, keine GPU-Belegung.

## Programme und Befehle

`prepare.py` erstellt vorab Plan und Quellenbindung. Nicht über den fertigen Plan schreiben. Neue ausdrücklich gewünschte Reproduktion in separatem Ausgabeordner. Startmarker verhindern unbemerkte Wiederholungen.

```sh
cd /home/claus/projects/SymmetricMorpho/36_Spatial_Structure_of_Morphogenetic_Eigenmodes
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/claus/projects/.venv-task35/bin/python analyze_modes.py > modes.log 2>&1
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/claus/projects/.venv-task35/bin/python dynamics.py > dynamics.log 2>&1
/home/claus/projects/.venv-task35/bin/python summarize.py > summary.log
/home/claus/projects/.venv-task35/bin/python figures.py > figures.log 2>&1
/home/claus/projects/.venv-task35/bin/python verify.py > verification.log
/home/claus/projects/.venv-task35/bin/python report.py
/home/claus/projects/.venv-task35/bin/python verify.py --final > verification.log
/home/claus/projects/.venv-task35/bin/python report.py
python manifest.py --check
```

Analyse in tmux `modes36`, Dynamik in `modes36demo`. Ein anfänglicher Prüfungsfehler vor jeder neuen Dynamik wird explizit erhalten: `dynamics_initial.py`, `dynamics_initial_check_failure.log/.json`. Die gespeicherten Task35-Startarrays waren bitgleich; die Rückrechnung der winzigen Störung durch Subtraktion überschritt wegen Rundung die Richtungsprüfung geringfügig. Korrigiert wurde der Vergleich der erzeugenden Richtungen. `dynamics.py --resume-start-check` darf nur dann fortsetzen, wenn noch kein Demo-Archiv existiert und der alte Prüfungsfehler gebunden ist; `DYNAMICS_RESUME.json` dokumentiert dies. Kein wissenschaftlicher Lauf wurde verworfen oder wiederholt.

`summarize.py`, `figures.py`, `report.py` arbeiten ausschließlich auf gespeicherten Daten. `verify.py --read-only` verändert keinen Prüfbericht; `--final` kontrolliert zusätzlich Berichte und alle17 PNG/10 SVG. `manifest.py` ohne Flag erstellt erst nach Abschluss die Prüfsummen. Lokale Darstellung ist möglich, bitweise Originalmodellprüfungen sollen die dokumentierte Server-Torch-Version verwenden.

## Koordinaten und Begriffe

H(row,col,channel), C-order mit channel schnellstens: `((row*24+col)*16+channel)`,9216 Zustandskomponenten. u=col, v=−row mod24, Seedbezug(0,0), θ=0 unveränderter Parameter. Karten werden ausschließlich für die Darstellung um12 Zeilen/Spalten gerollt. Periodische Manhattan-Distanz zum nächsten festen schwarzen F-Zielpixel. Regionen:20 schwarze,39 unmittelbar angrenzende weiße,517 übrige weiße Zellen.

Alle Eigenvektoren global komplexes L2=1, Phase über erste betragsmaximale Komponente reell positiv. Zellenergie e=Summe|v|² über16 Komponenten, Amplitude√e, Summe e=1. IPR=Summe e², N_eff=1/IPR; keine Zählung exakt nichtnuller Zellen. Reelle Störungsrichtungen globales Komponenten-RMS1 vor Skalierung. RMS=globales L2/96. Zeit in Originalupdates, Phase in rad, Abstände in Gittereinheiten. Logit ist die ursprüngliche Readout-Einheit.

Primär11 algebraische Eigenpaare mit Betrag≥0,98; Interpretation als neun reelle Moden/Paar-Einheiten. Sekundär45 algebraische Paare oberhalb des W-Spektralradius, vollständig gegen gespeicherte dichte Liste abgeglichen;35 reelle Einheiten. Konjugate sind keine unabhängigen biologischen Replikate.

## Archive und Tabellen

- `modes.npz`: eigenvalues(45,), vectors(45,9216) complex128; source_indices, primary, residuals, phase_pivots(45,). IDs M00…M44, nach Task35-Betragsreihenfolge.
- energy/amplitude/orthogonal_norm(45,24,24); readout_parallel(45,24,24) komplex, uᵀv mit normiertem Readout u. Echte Logitänderung = ||w||·readout_parallel. Daten werden für Logdarstellung nicht abgeschnitten.
- channel_energy(45,16), covariance/covariance_eigenvalues(45,16,16)/(45,16). C=Summe v_i v_iᴴ, Hermitesch, Spur1. Effektive innere Ränge in `modes.tsv`; keine biologische Benennung von Kanälen.
- unit_projector_energy(35,24,24), cluster_projector_energy(AnzahlCluster,24,24): normierte Diagonalen reeller orthonormaler Unterraumprojektoren, geteilt durch Rang. Nicht mit einer beliebigen Einzelvektorkarte gleichsetzen. `units.json` ordnet IDs, Mitglieder, Repräsentanten, reale Ränge und Hauptwinkel zu; `clusters.json` zusätzliche nahe Gruppen mit Konjugationsabschluss.
- W_vectors(2,24,24,16): dominante uniforme und langsamste nichtuniforme Fouriermode als komplexe Raumfelder. Energiehüllen konstant1/576; einzelne stehende Quadraturen nicht als Lokalisierung interpretieren.
- stationary_FW_energy, stationary_Task34_energy(24,24): normierte endliche Zustandsabweichung, kein Eigenvektor. Dazu target, distance_F, readout_w, F_root/W_root, dense_eigenvalues und W_all_eigenvalues als unveränderte Referenzen.
- `modes.tsv`: alle45 algebraischen Mitglieder mit Eigenwert, Phase, τ, Periode, Residuum, Matching, IPR/N_eff, Regionsenergien/Enrichments, kumulativen Massen, Distanzquantilen, inneren Rängen, Readoutkopplung, Überlappung und lokalen Richtungsmaßen.
- `spatial_profiles.tsv`: je Mitglied und Schale Abstand, Zellzahl, Gesamtenergie, mittlere Energie pro Zelle, kumulative Energie. `channels.tsv`: Komponentenenergie und geordnete Kovarianzeigenwerte getrennt beschriftet. `subspaces.tsv`: alle35 reellen Unterräume mit Projektor-Lokalisierung und Arnoldi64/128-Hauptwinkel.

## Minimale Dynamik

`demo_U00.npz`, `demo_U01.npz`, `demo_U02.npz`: zwei Amplituden und ein Kontrolllauf pro Einheit,512 Updates. U00 übernimmt Task35-positive Anfangszustände und dichte0…128-Zustände; danach Fortsetzung aus128, unabhängig gegen gespeicherte256/512-Checkpoints geprüft. Vier neue Störungen nur für U01/U02. Bei ausgelöster kleiner Zusatzamplitude gäbe es ein separates `_lower`-Archiv.

- initial_h(3,24,24,16), amplitudes(2,). Letzter Fall ungestört. RMS/paired_RMS/infinity/max_cell_L2/step_RMS/min_margin(513,3); Schrittresiduum ausgehendes G, paired Abstand zum zeitgleichen Kontrolllauf.
- packed_masks(513,3,72), mask_errors/ReLU_switches(513,3), alle576 Pixel in jedem Update. Standardbig-Bitorder, `np.unpackbits(...,axis=-1).reshape(513,3,24,24)`.
- snapshot_h(9,3,24,24,16), snapshot_linear(9,2,24,24,16), snapshot_times=[0,1,4,16,32,64,128,256,512]. Keine dichten neuen Felderarchive.
- linear_RMS/absolute_error_RMS/paired_error_RMS/relative_error/paired_relative_error/subspace_error_relative/analytic_subspace_relative(513,2). Volle lineare Vektoren werden in jedem Update propagiert, nur ausgewählte gespeichert. Relative Fehler nur oberhalb des dokumentierten Kontrollbodens interpretieren.
- basis(9216,r), dual(r,9216), coordinate_matrix(r,r), r=1 für reell oder2 für komplexes Paar. Pseudoinverse als validierter Dual; keine einfachen Skalarprodukte mit nichtorthogonalen rechten Eigenvektoren zur globalen Amplitudenrekonstruktion.
- coords_nonlinear/coords_linear/coords_theory(513,2,r), reelle angepasste Unterraumkoordinaten. Für komplex λ=a+ib gilt A=[[a,b],[-b,a]], Phase=unwrap(atan2(−c2,c1)). Phase der Zustandsmode, nicht der festgehaltene Orientierungswinkel θ.

`demonstrations.json` dokumentiert tatsächliche Herkunft, Startvergleiche, Wiederverwendung, Kontrollboden, Basisfehler, ReLU-/Maskenereignisse und Horizonte. Der englische Absatz steht direkt im deutschen Bericht.

## Abbildungen und Prüfung

`figure_index.json` listet zehn Hauptabbildungen als PNG und SVG sowie sieben vollständige Kopplungsatlasseiten. Globale und pro Mode normierte Energieskalen sind ausdrücklich beschriftet. Logboden1e−12 nur zur Darstellung; komplexe Readoutphasen bei Zellenergie<1e−8 des Modenmaximums oder Parallel-Amplitude<1e−12 maskiert. Die Hauptabbildungen enthalten alle elf langsamen Mitglieder, Konjugate teilen klar bezeichnete Hüllen. Der vollständige Atlas umfasst alle35 reellen Einheiten/45 algebraischen Paare.

`verification.json` prüft unabhängig Quelle, Root-/Eigenpaarreste, Vollständigkeit, Konjugate, Normierung, Readoutzerlegung, BFS-Distanzen, Regionszahlen, IPR und Kennzahlen, Projektoren, lineare Vektoren, tatsächliche Kontrollen und Snapshots; mit `--final` auch sämtliche Pflichtdateien. `manifest.sha256` sichert beide vollständigen Kopien.

Die Daten belegen endliche räumliche Konzentration auf diesem Torus. Eigenwerte allein beweisen keine Lokalisierung; Energiehüllen und Unterräume keine biologische Funktion oder Kausalnotwendigkeit. Kein unendlicher gebundener Zustand, keine globale Basin-Erkundung, keine automatische Task37. Nach dieser Aufgabe endet die Exploration vor der gesonderten Paperplanung.
