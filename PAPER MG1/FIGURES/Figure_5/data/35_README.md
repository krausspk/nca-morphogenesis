# Task35 — Reproduktion und Dateiübersicht

Interpretation: `ERGEBNISSE.md`. Kennzahlen: `summary.json`. Unabhängiger Audit: `verification.json`. Unveränderte Aufgabenbeschreibung: `Task35.md`. Ausschließlich Fixpunkt-, Ableitungs-, Spektral- und lokale Störungstests; kein Training oder Seed-Eingriff.

## Umgebung und Ausführung

Serverprojekt `/home/claus/projects/SymmetricMorpho`; Python `/home/claus/projects/.venv-task35/bin/python`. Die eigene virtuelle Umgebung enthält SciPy1.16.3 und bindet über `task35_base.pth` das Verzeichnis `/home/claus/projects/Morphogenesis/.venv/lib/python3.12/site-packages` ein. So bleiben Torch2.5.1+cu118 und NumPy2.5.4 unverändert. Das alte venv wurde nicht bearbeitet. Tatsächliche Versionen: `environment.json` und `analysis_environment.json`.

Neuaufbau bei Bedarf in einer separaten neuen Umgebung:

```sh
/home/claus/projects/Morphogenesis/.venv/bin/python -m venv --system-site-packages /home/claus/projects/.venv-task35
/home/claus/projects/.venv-task35/bin/python -m pip install --no-deps scipy==1.16.3
# task35_base.pth im neuen site-packages enthält eine Zeile mit dem obigen Basispaketpfad.
```

`prepare.py` erstellt Plan und Seeds einmalig vor neuen Tests und stellt die originale Zielmaske bereit. `spectral.py` führt Nullstellen, Ableitungen, Fouriermoden und getrennte Eigenprozesse aus und startet anschließend `relaxation.py`. Startdateien schützen vor unbeabsichtigter Wiederholung. Eine ausdrücklich gewünschte neue Reproduktion gehört in einen neuen Ausgabeordner, nicht über abgeschlossene Daten.

```sh
cd /home/claus/projects/SymmetricMorpho/35_Fixed_Point_Verification_and_Spectral_Stability
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/claus/projects/.venv-task35/bin/python -u spectral.py > spectral.log 2>&1
```

Persistent in tmux `fixed35`. Arnoldi-Konfigurationen32/64/128: je maximal300s, deterministic start vectors. Optionaler dichter LAPACK-Prozess: maximal600s, vier Threads,8GiB virtueller Adressraum. Der Elternprozess überwacht das Limit während der Nichtlinearrechnung.

Der archivierte Lauf benötigte eine explizite Fortsetzung: Nach den42 abgeschlossenen W-Proben fehlte die Zielmaskendatei, bevor die F-Proben begannen. `resume.py` erzeugt sie aus Task34, behält alle fertigen Ergebnisse und startet ausschließlich F; persistent in `fixed35resume`. `RECOVERY.json` bestätigt identischen W-Archivhash und erfolgreiche Behebung. Die ursprünglichen Fehlerdateien und Logs bleiben erhalten. Für künftige neue Reproduktionen erzeugt das ergänzte `prepare.py` die Datei bereits vorab.

Beim Speichern dieses ersten abgeschlossenen F-Laufs war die Systempartition voll. Deshalb wurde F einmal mit unveränderten Bedingungen wiederholt, keine neue Kohorte ausgewählt. Maßgeblich für diese zusätzliche Wiederholung sind `storage_recovery.py`, `STORAGE_RECOVERY.json` und `storage_recovery.log`, persistent in `fixed35storage`. Große eigene Archive liegen auf dem Server unter `/data/claus/private/SymmetricMorpho/35_Fixed_Point_Verification_and_Spectral_Stability`; im Projektordner zeigen Dateisymlinks dorthin. Das unvollständige erste F-Archiv bleibt dort separat mit `.partial` erhalten und ist kein gültiger Ergebnisdatensatz. Die lokale Kopie enthält vollständige reguläre Dateien. Der ursprüngliche W-Datensatz blieb bitgleich.

Auswertung aus fertigen Arrays, ohne neue Störungsversuche:

```sh
python analysis.py > analysis.log
python figures.py > figures.log 2>&1
# Bitweiser Audit auf dem Server mit ursprünglichem Torch:
/home/claus/projects/.venv-task35/bin/python verify.py > verification.log
# verification.json anschließend auch lokal bereitstellen:
python report.py
python manifest.py --check
```

`verify.py --read-only` verändert keinen Prüfbericht. `manifest.py` ohne Flag erstellt erst am Schluss die Prüfsummen. Geräte- und Torchwechsel garantieren keine Byteidentität. `report.py` verwendet diese Vorlage für README und erzeugt den deutschen Ergebnisbericht aus tatsächlichen Kennzahlen.

## Koordinaten und Einheiten

H(row,col,channel), schnellster Index channel, C-order: `((row*24+col)*16+channel)`, insgesamt9216 Freiheitsgrade. θ=0 fest und kein Jacobian-Freiheitsgrad. Seedbezug u=col, v=−row mod24. Karten werden nur zur Darstellung um12 Zeilen/Spalten verschoben. F:20 schwarze und556 weiße Zellen, ursprünglicher Seedort weiß.

Normen: global L2, Komponenten-RMS=global L2/96, maximale Komponente(∞), maximale Zell-L2 getrennt. Readoutmargen in Logit-Einheiten; Zeit in synchronen Updates; Eigenwerte dimensionslos; k in rad/Gitterabstand. Fourierkonvention `exp(i(kx*u+ky*v))`, Nachbaroffset als Quelle relativ zur Ausgabe. Norden ist source row−1.

## Nullstellen und Ableitungen

- `roots.npz`: W(24,24,16), F/F_starts(8,24,24,16), uniform_start/uniform_root(16,), representative_ids/cluster_representative sowie vier8×8-Matrizen paarweiser Normen. F-Starter aus Task34 `h_10000`, Zweig1. Keine Verschiebungsoptimierung vor dem Vergleich.
- `roots.json`: tatsächliche Methoden, Reste, Korrekturen, Masken/Margen, NumPy-Gegenupdate und float64-Hooks. `target.npz/target`: feste24×24-F-Maske.
- `W_blocks.npz`, `F0_blocks.npz`: blocks(24,24,5,16,16), Reihenfolge self,E,W,N,S; Ausgabe-Komponente vor Quell-Komponente. preactivation(24,24,64) enthält alle ReLU-Präwerte. Weitere unterscheidbare F-Gruppen hätten entsprechend eigene Namen.
- `W_jacobian.npz`, `F0_jacobian.npz`: SciPy-CSR9216×9216 mit737280 strukturellen Skalareinträgen. Es ist DG, nicht DG−I; Residualterm und Tanh-Ableitung sind enthalten.
- `derivative_checks.json`: AD und zentrale Differenzen mit vier Schrittweiten, tatsächliche Aktivierungswechsel und Rundungseffekte.
- `W_fourier.npz`: symbols(24,24,16,16), eigenvalues(24,24,16), eigenvectors(24,24,16,16), rho(24,24), kx/ky(24,). Zuerst ny, dann nx; Eigenvektoren sind Spalten, Eigenwertindex absteigend nach Betrag. Vollständig9216 Eigenwerte. `W_all_modes.tsv` beschriftet jede Mode, einschließlich signierter Indizes.
- `W_spectral.json`: Kontrollen einschließlich k=0, konjugierter Symmetrie, FFT/JVP und ausgewählter realer Sinusmoden.
- `F0_arnoldi32/64/128.npz`: eigenvalues(k,), eigenvectors(9216,k), residuals(k,), absteigend nach Betrag. JSON/Logs nennen Konvergenz, Seed, ncv und Laufzeit. `F_eigenpairs.tsv` enthält jeden zurückgegebenen Eigenpaarrest. Teilresultate würden explizit erhalten.
- `F0_dense.npz/eigenvalues`: alle9216 Eigenwerte des unabhängigen vollständigen LAPACK-Gegenchecks. JSON/Log nennt tatsächlichen Status. Numerisches Spektrum, kein rigoroses Intervallzertifikat. Ein Limitabbruch hätte eine separate Statusdatei.
- `F0_norm_bound.json`: positive Gewichtungsversuche für eine induzierte∞-Norm über abs(J). Ein Wert≥1 widerlegt keine spektrale Stabilität. Keine heuristische Potenziteration wird als Obergrenzenbeweis verwendet.

## Nichtlineare Archive

Je Root `W_relaxation.npz`, `F0_relaxation.npz`:

- `initial_h`, `final_h`: (N,24,24,16). `dense_h`: (129,N,24,24,16), tatsächliche vollständige float64-Zustände t0…128. Ungestörte Kontrolle ist der letzte Fall. Keine PCA oder Readout-Ersatzdarstellung.
- `horizon`: (N,), tatsächlich4096 oder10000. Nur Zeiten≤horizon[i] sind gültig. Danach: Maskenpadding0, Fehler/Counts−1, metrische Floats NaN. Dies sind keine beobachteten Zustände.
- `checkpoint_h`: (K,N,24,24,16), `checkpoint_times`:256,512,1024,2048,4096 und ggf10000. Bereits beendete Fälle NaN. `final_h` bezieht sich auf den individuellen Horizont.
- `RMS`, `infinity`, `max_cell_L2`, `paired_RMS`, `step_RMS`, `margin`: (T+1,N). Abstand zum selben ursprünglichen Root; paired zum zeitgleichen Kontrolllauf; step ausgehender Originalschritt; margin Minimum über sämtliche576 zielkorrekten Zeichenlogits.
- `packed_masks`: (T+1,N,72). `np.unpackbits(...,axis=-1).reshape(T+1,N,24,24)` nutzt Standard-Bitorder big. `mask_errors`: (T+1,N), alle576 Pixel. W-Ziel vollständig weiß.
- `changed_activations`: (T+1,N), tatsächlich rootrelativ geänderte ReLU-Schaltzustände. `ever_changed_counts`: (N,), verschiedene jemals gewechselte Stellen. `activation_min_abs`: (T+1,N), tatsächliche Knicknähe.
- `first_return`: (N,), Abschluss des ersten Fensters mit32 aufeinanderfolgenden RMS≤1e−10 UND∞≤1e−8. −1 bedeutet durch tatsächlichen Horizont zensiert. Unabhängig vom am Ende erfüllten Rückkehrstatus.
- `linear_RMS`, `linear_absolute_error_RMS`, `linear_paired_error_RMS`, `linear_relative_error`, `linear_paired_relative_error`: nur0…128 und nur Störungsfälle gültig; Kontrolle NaN. Anfangsdifferenz aus tatsächlich dargestelltem addiertem Zustand, nicht idealisierter Sollamplitude. Relative Fehler unter dem Präzisionsboden werden nicht interpretiert.
- `linear_h`: (9,N−1,9216), `linear_times`=[0,1,2,4,8,16,32,64,128]. Volle lineare Vektoren aus δH(t+1)=JδH(t).
- `*_trials.json`: Richtung, Seed, Eigenwert, Real-/Imaginärteil, Vorzeichen, Amplitude, tatsächliche Initialnormen, Kontrollindex und Laufzeit. Acht Gaußrichtungen haben globales Komponenten-RMS1. Für komplexe Vektoren wird die größte Komponente phasenreell gedreht; nichtverschwindende Real-/Imaginärteile und beide Vorzeichen separat.

`nonlinear_per_trial.tsv`: Rückkehr und Sensitivität, Masken/Margen, Knickwechsel, transiente Verstärkung und frühe Vektorfehler. `nonlinear_sampled_times.tsv`: kompakte Zeitreihe; vollständige Messwerte im NPZ. `small_signal_amplitude_comparison.tsv` aggregiert ausschließlich die acht Zufallsrichtungen je Amplitude; Modenproben sind keine weiteren unabhängigen Zufallsreplikate.

## Audit und Grenzen

`verification.json` kontrolliert unabhängig alte Manifeste20…34, Checkpoint, Gegenupdate, alle Fouriermoden/Eigenpaarreste, Sparsität/AD/Transponierte, Anfangsnormierung, vollständige Masken, aus Starts wiederholte erste Schritte, erneut propagierte lineare Vektoren und tatsächliche Horizonte. Python-Einrückung zwei Leerzeichen.

Die Aussage gilt für das feste24×24-Gitter bei festem θ. Ein vollständiges numerisches Spektrum ist ein unabhängiger Gegencheck, kein rigoroser Intervallbeweis. Kleine Reste beweisen allein keine exakte mathematische Existenz, acht Starts keine globale Einzigartigkeit und endliche lokale Proben keine globale Anziehungsbasis. Stopp nach Task35.
