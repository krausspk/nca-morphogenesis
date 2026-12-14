# Task 13: Gewebepolarität regularisieren

Vier gepaarte Nachtrainingsarme eines bereits erfolgreichen F-Modells. Dies ist ein Fine-Tuning-Vergleich von **einem** Ausgangsnetz, kein Training von Grund auf und keine Serie unabhängiger Trainingsreplikate. Ergebnisse und ausgeschlossene Stufen stehen in `ERGEBNISSE.md`.

## Unveränderte Ausgangslösung

`source.pt` ist die byteidentische Kopie von Task 12, `runs/F_r2/best.pt`, Update 3600, SHA-256 `ac67e37f662868b4f3e924b3d1d9b5b651b1fbd5896f07a788b6f05f456b6510`. `model.py`, `targets.py`, `protocol.py` und die Morphologie-Lossdefinition sind unverändert aus Task 12 übernommen. Ordner 1–12 wurden nicht bearbeitet. `baseline_train.py` enthält die ursprüngliche Task-12-Trainingsimplementierung als Referenz und gemeinsame Speicherhilfen.

24×24-Torus, 16 h-Komponenten plus θ, MLP 64–64–17, 5282 Parameter, Readout ausschließlich aus h. Anfangsrauschen σ=0,05, zufälliger Seedort, +2 in seinen ersten vier h-Kanälen. Alle θ starten mit derselben pro Organismus zufälligen Polarität φ∈{0,π/2,π,3π/2}. Die Winkelupdates bleiben aktiv. Keine zusätzliche Nachbarkopplung und keine Architekturänderung.

Die einzige Zielpose folgt aus φ. Seedposition, φ und Zielmaske werden ausschließlich für die Lossgewichtung bzw. Auswertung benutzt, niemals zusätzlich an das Netz übergeben. Die Diagnose aller vier Zielmasken dient allein der Erkennung einer falschen Pose. Es gibt keine Best-of-four-Erfolgswertung.

## Loss und Kalibrierung

Unveränderter Morphologie-Loss auf t=32,36,40,44,48: gemittelte Softplus/BCE, Vordergrundgewicht 4, genau eine vorgeschriebene Zielpose. Für den tatsächlichen MLP-Ausgang a gilt vor dem Modulo:

```text
delta_theta(t) = 0.2*tanh(a(t))
L_motion = mean_batch,time=1..48,all_cells [(delta_theta/0.2)^2]
L_anchor = mean_batch,time=1..48,cells_outside_target_F [1-cos(theta(t)-phi)]
K:  L_morph
M:  L_morph + 0.01 L_motion
A:  L_morph + 0.01 L_anchor
MA: L_morph + 0.01 L_motion + 0.01 L_anchor
```

Beide Zusatzterme werden durch die vollständigen 48 Rolloutschritte rückpropagiert. Der Hook beobachtet den unveränderten MLP-Ausgang; die Loss-Tensoren werden nicht detached. Die tatsächlichen entwickelten Winkel gehen in den Anchor-Loss ein. Die Figur ist vom absoluten Winkelanker ausgenommen; die Bewegungsstrafe gilt in M und MA auch dort. Die Normalisierung ist unabhängig von Zeitlänge und Batchgröße.

`calibration.json` enthält vier gepaarte Batches mit je acht Starts, getrennte rohe und gewichtete Gradienten, Losswerte und Gradientenrichtungen. Die gewichteten Zusatzgradienten betrugen im Mittel etwa 0,299 bzw. 0,203 des Morphologiegradienten. Deshalb blieben beide vorgeschlagenen Dosen 0,01 unverändert. Der skalare Zusatzloss ist deutlich größer als der bereits sehr kleine Morphologie-Loss; dies ist nicht gleichbedeutend mit einem entsprechend größeren Parametergradienten.

`audit.json` dokumentiert Periodizität, Modulo, Mittelwertnormalisierung, Gradientenfluss und verschwindenden Anchor-Gradienten innerhalb der Zielmaske. Gemeinsam gedrehte Zustände, Seedorte, φ und Masken werden für alle vier Vierteldrehungen geprüft, einschließlich Loss- und Parametergradienten und Trajektorien. K reproduziert vier Schritte der ursprünglichen Optimierung bitgenau. CUDA-Graph-Warmup und Capture setzen Gewichte und Adam-Zustände vollständig zurück. Wiederaufnahme wurde bitgenau geprüft. Der 30-Update-MA-Geschwindigkeitstest lief vor dem Haupttraining.

## Faire Budgets und Auswahl

Alle Arme beginnen mit identischen Gewichten und frischem identischem Adam-Zustand, Batch 8, LR 0,0001 konstant, Gradientennormlimit 1. Identische Trainingsdatenströme für h und Seedort (Seed 135720), separater Posestream (2135720). Vier unabhängige Optimizer; keine Übernahme der Task-12-Momente. Initiale Gleichheit wird in `initial.json` festgehalten, Zähler und Poseanzahlen in jeder Historie.

1. Audit, Kalibrierung und 30 Updates Geschwindigkeitstest.
2. Je 400 neue Updates für K, M, A und MA, GPU seriell. Validierung alle 100 Updates auf denselben 32 unabhängigen Starts (acht je φ, Seed 135730).
3. Alle vier ausgewählten Checkpoints: 64 neue Starts bis t=128, außerdem vier gepaarte Diagnostikstarts mit früher und später Dynamik.
4. Einmalige begründete Fortsetzung **aller vier** auf insgesamt 800 Updates; siehe `phase3_decision.json`. Gewichte, Adam und Zufallsstreams werden exakt aus Update 400 fortgesetzt. Das vollständige 400er-Ergebnis bleibt in `runs/ARM/budget_400/` erhalten; Zwischenzustände `state_400.pt` und `last_400.pt` bleiben im Laufordner.
5. Wiederholung von t=128 für die nach unverändertem Kriterium ausgewählten Checkpoints. Alle vier bestanden die Schwelle von 48/64 und wurden mit denselben Zuständen bis t=512 fortgesetzt.
6. Da mehr als zwei regulierte Kandidaten die 512er-Schwelle bestanden, zusätzliche unabhängige 512-Validierung (32 Starts, Seed 135735). `long_selection_plan.json` fixiert die Auswahl vor dieser Validierung und vor allen 4096er-Beobachtungen: mindestens 24/32 durchgehend exakt; danach geringste ferne Winkel-RMS im unabhängigen Diagnostikfenster 256…512, dann Ankerabweichung, dann Armname. Maximal zwei regulierte Kandidaten plus K. Der Plan wurde vor der unabhängigen Validierung und den Langzeittests festgehalten.

Checkpointwahl ausschließlich nach Anzahl durchgehend korrekter Starts t=32…48, danach mittlerem Soft-IoU in diesem Fenster. Auch Update 0 ist expliziter Kandidat und als Quelle gekennzeichnet. Gleiche Kriteriumsfolge und Validierungsdaten für beide Budgets. Ein Arm kann daher mit einem Checkpoint vor Update 800 ausgewertet werden, obwohl alle 800 Optimizerupdates ausgeführt wurden. Weder Ruhemetriken noch Testdaten entscheiden über `best.pt`. Ein späterer Testfehlschlag führt nicht zu einer erneuten Checkpointsuche.

`resume.pt`, `state_400.pt`, `state_800.pt` enthalten Modell, Adam-Momente, Updatezähler, Historie und Zufallszustände. `last_400.pt`/`last_800.pt` bezeichnen die jeweiligen Endgewichte, `best.pt` den ausgewählten Kandidaten. Das 400er-Archiv hat eine separate Prüfsummenliste. NumPy-RNG-Zustände werden portabel als primitive Werte gespeichert.

## Testdaten und Erfolgsdefinition

Testseed 135740: 64 Starts, 16 je φ, t=128 und Fortsetzung derselben Organismen bis512. Testseed 135741: 128 **neue** Starts, 32 je φ, für die vorab ausgewählten Langzeitmodelle bis4096. Gleiche Starts zwischen den Armen. Auswertungs-NPZ speichern initiale h/θ, Seedorte, Posen, jeden Schritt Fehlerpixel und Soft-IoU sowie erste Formation, ersten Fehler, Erholung und Endzustände.

Formation: wenigstens ein pixelgenaues F in der vorgeschriebenen Pose bis48. Durchgehende Erhaltung: ab diesem **ersten** exakten Schritt kein einziger späterer Fehlerpixel. Eine kurze Abweichung mit anschließender Erholung zählt als Ausfall der durchgehenden Erhaltung, auch wenn der Endzustand exakt ist. Quoten beziehen sich auf sämtliche Starts; die bedingte Erhaltungskurve nennt separat den Nenner der früh gebildeten Figuren. Falsche Posen sind Fehler, auch wenn eine andere Zielmaske exakt passt.

Keine ungeplanten Trainingsverlängerungen, kein Hyperparametergrid und keine umfangreichen Vollgittertrajektorien aller Teststarts.

## Regionale θ- und h-Diagnostik

Vier zusätzliche gepaarte Starts, einer je φ, Seed 135744, Posestream +2000000. Frühes Fenster h:0…48, Winkelinkremente:1…48; spätes Fenster 256…512; Langzeitfenster für die ausgewählten Modelle 1024…4096. Die vier Starts sind beschreibende Diagnostik und keine Trainingsreplikate. Exaktheit der Figur in jedem Diagnosefenster steht ausdrücklich in den JSON-Berichten.

Regionen nach Manhattan-Torusdistanz zur **vorgeschriebenen** F-Maske: Figur 20 Zellen, direkter Rand 39, Abstand 2–7:244, Fernbereich Abstand≥8:273. Kanonisierung: Seed zum Ursprung verschieben, Vierteldrehung rückgängig machen, φ von θ abziehen. Exemplarische Karten sind entsprechend gekennzeichnet.

Gemessen werden tatsächliche Winkelinkremente vor Modulo, ihre RMS, signiertes und absolutes Mittel, entfaltete Netto-Umdrehungen, kumulierte absolute Bewegung und maximale Peak-to-peak-Exkursion. Rotierender Anteil: mindestens eine absolute Netto-Umdrehung im jeweiligen Fenster; diese Schwelle ist fensterlängenabhängig. Ankermaße: mittleres 1−cos(θ−φ), mittlere absolute zirkuläre Abweichung, zeitliche Konzentration pro Zelle. Räumliche Resultante und Nachbar-PLV sind getrennt: PLV ist der Betrag der zeitmittleren relativen Phasoren. Auch gleich schnell rotierende Zellen mit konstantem Phasenversatz haben PLV=1. Zusätzlich `neighbor_cos` als zeit-/kantengemitteltes cos(θ_Nachbar−θ_Zelle), um tatsächliche Nachbarausrichtung von reinem Phasenlocking zu unterscheiden. Zwei positive Gitterachsen zählen jede ungerichtete Kante einmal; die Ursprungszelle ordnet die Kante einer Region zu. Das 400er-Archiv enthält die ursprüngliche PLV-Diagnostik, die ergänzende cos-Diagnostik steht bei den endgültigen Kandidaten.

Alle 16 h-Kanäle: zeitliche zentrierte RMS und Schritt-RMS pro Zelle/Kanal, zentrale räumliche Gradienten, lokale PCA-Participation-Ratio (nur aktive Zellen mit Gesamtvarianz>16×10⁻¹⁰), Logit-Streuung sowie Readout- und h-Sättigung (p<0,01 oder>0,99 bzw. |h|>3,8). Regionale h-RMS ist das Mittel zellweiser RMS über Zeit und 16 Kanäle. Für alle Kanalwerte siehe `channels.tsv`. Nahezu konstante Signale erhalten keine künstlich normalisierten Korrelationen/PCA-Ränge.

Spektren und zeitliche Korrelationen werden nur kompakt für ausgewählte Zellen gespeichert; h-/PC1-Kopplung mit cosθ, sinθ, Δθ hat Lags −38,−16,−8,0,8,16,38 und RMS-Schwelle 10⁻⁵. Winkelperioden nur bei sinθ-SD≥0,01 und mindestens zwei auflösbaren Zyklen. Vollständige 16D-Traces für 20 ausgewählte Zellen in vier Organismen; vollständige Gitterzustände nur für ein Beispiel, im langen Fenster mit Stride16.

## Ausführung und Dateien

Research-GPU, physische GPU1 UUID `GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4`, ausschließlich seriell. Serverpfad `/home/claus/projects/SymmetricMorpho/13_Tissue_Polarity_Regularization`, Python `/home/claus/projects/Morphogenesis/.venv/bin/python` (PyTorch2.5.1+cu118, NumPy2). Persistente tmux-Sitzungen; Rohlogs liegen neben den Skripten. CPU-Berichterstellung funktioniert auch lokal mit NumPy1 und Matplotlib3.4.

```bash
cd /home/claus/projects/SymmetricMorpho/13_Tissue_Polarity_Regularization
export CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4
python -Bu audit.py
python -Bu phase1.py
python -Bu phase2.py
# Erst nach Sichtung und dokumentierter einmaliger Fortsetzungsentscheidung:
python -Bu phase3.py
python -Bu phase2.py
# Erst nach Sichtung und dokumentierter 512-Entscheidung:
python -Bu phase4.py
python report.py
python verify.py
python manifest.py
python manifest.py --check
```

Die Entscheidungsdateien dokumentieren die hier tatsächlich getroffenen Entscheidungen. Bei neuen Experimenten müssen die jeweiligen Daten erneut beurteilt werden. Bestehende Ergebnisse werden durch das Auswertungsprogramm auf Checkpointhash, Seed und Stichprobengröße geprüft. Vollständige Float32-Reproduktion erfordert die ursprüngliche CUDA-/Bibliotheksumgebung.

Die abschließende Konsistenzprüfung fand einen Fehler ausschließlich im zusätzlichen Vier-Pose-Diagnosepuffer des CUDA-Observers. Nach dessen Korrektur wurden alle betroffenen Tests wiederholt und sämtliche übrigen Arrays bitgleich gegen die erhaltenen Originaldateien geprüft. Primäre Erfolgsmaße, Trajektorien und Auswahlentscheidungen blieben unverändert. `repair_diagnostics.py` und `diagnostic_correction.json` dokumentieren die Korrektur einschließlich Hashes und Aufwand; die Originale liegen in den jeweiligen `diagnostic_originals/`-Unterordnern. Ältere Aufgabenordner wurden auch für diese Korrektur nicht verändert. Historische grobe Prozesszeiten stehen zusätzlich in `timing.json` (Log-Erstellzeit bis Abschlussdatei, Startauflösung1s).

`formation.tsv`: alle Horizonte/Budgets und Posen. `history.tsv`: Validierung und geloggte Einzelbatchverluste je100 Updates. `regional.tsv`, `individual_regions.tsv`, `channels.tsv`: regionale bzw. kanalweise Messwerte und Morphologiestatus. `verification.json`: Konsistenzprüfungen. `manifest.sha256`: lokale SHA-256 aller gelieferten Dateien außer der Manifestdatei selbst und Python-Caches. `ERGEBNISSE.md` führt die tatsächlichen Kosten und Grenzen auf; Zeiten sind gemessene Trainings- bzw. Analyse-Walltime bei exklusiver Nutzung der zugewiesenen GPU, keine profilerbasierten reinen Kernelzeiten.
