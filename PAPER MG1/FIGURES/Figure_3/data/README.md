# Task24: Zeitliche Morphogenese-Karte des F

Reiner Diagnosepilot ohne Training, Probes oder Eingriffe. Vorab-Hypothese: (u=0,v=+1) wird bei t=2 die einzige erste schwarze Zelle. Ergebnisse: [ERGEBNISSE.md](ERGEBNISSE.md), eine kompakte Figur `activation_timing.png`. Danach STOPP; kein Task25 gestartet.

## Unveränderte Quelle

Nur `../20_Frozen_Robustness_From_Scratch/runs/R1/best.pt`, ausgewählt bei Update 2500, SHA-256:

```text
09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc
```

Hash und Task20/selection.json vor Berechnung geprüft. model.py, protocol.py, targets.py sind byteidentische Kopien der Originale, ihre SHA stehen in audit.json. SteerableNCA('B'), 24×24-Torus, 16D-h, unveränderte F-Maske mit 20 Pixeln. NCA-Parameter requires_grad=False, inference_mode für alle Schritte, Gewichte vor/nachher bitgleich. Statische Winkel nach jedem Schritt gegen den Startzustand bitgleich geprüft. Keine Gradienten, Optimizer, Probes, Ablationen, Sweeps oder neuen NCA-Gewichte.

## Geometrie und Schwarzdefinition

u nach rechts, v nach oben, Seed=(0,0); `(row,col)=(-v,u)` modulo 24. Unverändertes canonical_indices zum Zusammenführen jedes absoluten Readouts in seedrelative Null-Pose. Torus-Translation für alle 576 Seedorte und vier geometrische Maskenrotationen geprüft. Der mittlere Querbalken liegt bei v=+1 und u=−4…+1; die Zelle (0,+1) gehört dazu. Der Seed selbst gehört nicht zum F. Keine Konventionsänderung.

Kanonisches Vollgitter bleibt als 24×24-Flacharray gespeichert: row/col=0…23. Signed row/col=((index+12)%24)-12; u=signed_col, v=−signed_row. Der Torus-Antipode liegt dadurch bei row=−12 bzw. v=+12; die F-Maske liegt vollständig in u=−4…+3, v=−3…+4. 8×8-F-Karten haben oben v=+4, unten v=−3. Hintergrundkarte der Figur beschränkt sich auf [-6,6]², Rohzählungen umfassen alle 556 Hintergrundpositionen.

**Schwarz genau dann, wenn logit>0**, entsprechend Sigmoid>0,5. Null ist weiß. Alle Schritte t=0…128 werden erfasst; vor dem ersten Schritt h-Form und t=0-Readout separat auditiert. Keine andere Hauptschwelle. Logits und Sigmoid-Konfidenzen werden zusätzlich beschrieben; Nähe zur Schwelle ist keine Änderung der Schwarzdefinition.

## Vorab feste Kohorten und Seeds

plan.json wurde vor Simulation geschrieben und sein SHA im Audit/Ergebnis gespeichert. Ausschließlich φ=0°. Pro Organismus eigener CUDA-Generator, eindeutige feste Seedzuweisung; Datenstreams nicht aus Task20–23 wiederverwendet.

| Kohorte | n | h-/Seedpositions-RNG je Organismus i | z-RNG je Organismus i |
|---|---:|---|---|
| σ=0° |128|241000+i, i=0…127|242000+i|
| σ=10° |64|243000+i, i=0…63|244000+i|

`draw(1, ..., zero=True)` nutzt die originale initial()-Funktion: h-Normalrauschen SD0,05, zufällige Seedposition, Marker +2 in den ersten vier h-Kanälen. Kein zufälliger Poseverbrauch; der formal mitgegebene Pose-Generator ist ungenutzt. Pro Zelle unabhängiges z~N(0,1), einschließlich Seed; θ=(σz) mod2π, danach unverändert. Das z-Feld wird auch bei σ=0 gezogen, beeinflusst dort θ nicht. σ bezeichnet SD, keine maximale Abweichung. Organismen bleiben unabhängige Starts auch wenn zufällig Seedorte übereinstimmen; 192 unterschiedliche h0-Hashes geprüft. RNG-Seeds und tatsächliche Seedpositionen in organisms.json sowie in Roh-NPZ.

Genau ein Rollout pro Organismus, t=0…128. Zwölf Batches à16, strikt seriell; insgesamt **192 Rollouts**. Persistente Server-tmux-Sitzung activation24 auf zugewiesener physischer GPU1 (UUID GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4, GTX TITAN X). Vor Start freie GPU geprüft; bestehende Jobs nicht verändert. PyTorch 2.5.1+cu118. Keine 256er-/Langzeitläufe, zusätzlichen σ-/φ-Bedingungen oder Wiederholungen. RUN_STARTED.json verhindert Wiederholung auch nach einem Teilabbruch; bei technischem Fehler schreibt das Skript failure.json und stoppt.

## Exakte Ereignisdefinitionen

- first_on: frühestes schwarzes Sample unter t=0…128; fehlt, wenn nie schwarz (−1).
- stable_on: frühestes t, für das alle Samples t…128 schwarz sind. Bei weißem Endsample fehlt stable_on; sonst eins nach dem letzten weißen Sample, oder0, falls immer schwarz. **Nur bis Beobachtungsende128**, keine mathematische unbegrenzte Stabilität. Auch stable_on=128 wäre definitionsgemäß möglich.
- Wechsel: Zahl ungleicher aufeinanderfolgender binärer Samples (128 Vergleiche). Schon t=0 schwarz zählt nicht als zusätzlicher Weiß→Schwarz-Wechsel vor dem Messbeginn.
- Transiente Zielaktivierung: first_on beobachtet und first_on<stable_on oder stable_on fehlt.
- Hintergrunddauer: Anzahl schwarzer Beobachtungen unter129 Samples, einschließlich t=0/128; keine kontinuierliche Zeitdauer und keine gewünschte Zielaktivierung. Endstatus wird separat berichtet.
- Erste exakte F-Maske: alle 20 Zielzellen schwarz und alle 556 Hintergrundzellen weiß. Durchgehend exakt ab erster Bildung bedeutet null Fehler in jedem folgenden Schritt bis128. Eine spätere Rückkehr ersetzt dieses Kriterium nicht.

Für jede der 20 festen Zielpositionen: Median, Mittelwert, Stichproben-SD, interpolierte10-/90%-Quantile und Missingrate jeweils **über Organismen**. Fehlende Ereignisse werden weder als128 noch als0 eingesetzt; Statistiken bedingt auf beobachtete Ereignisse, Nenner separat. Keine Zellen als zusätzliche unabhängige Replikate. Bild-Sternchen markieren fehlende stable_on-Werte. Median-Karten können seltene Transienten verdecken; SD und vollständige Einzelwerte ergänzen sie.

Paarordnung: pro Paar first_on(A)<,=,>first_on(B), Nenner nur beide beobachtet; Missingzählung explizit. Alle400 geordneten Vergleiche einschließlich Diagonale gespeichert. Die Zusammenfassung nutzt190 ungeordnete verschiedene Paare. Gleichstände vollständig dokumentiert, kein erzwungenes Totalranking. Für den allerersten Zeitpunkt sowohl alle576 Zellen als auch nur20 Zielpixel gesondert vergleichen; sämtliche gleichzeitig frühesten Positionen als Koordinatenlisten in results.json, keine willkürlichen Gewinner.

## Dateien

- `raw_sigma0.npz`, `raw_sigma10.npz`: black_packed [N,129,72] mit np.packbits(...,bitorder='little'); Entpacken mit np.unpackbits(...,axis=-1,count=576,bitorder='little'). Alle576 Positionen seedrelativ. watch_logits [N,129,24] für die Vereinigung von20 Zielzellen mit Seed/vier direkten Nachbarn. watch_indices löst die Spalten auf; target_indices/target_rowcol beschreiben originale F-Pixelreihenfolge. Seeds, Seedorte, h0-/theta0-SHA und times zusätzlich. Sigmoid aus float32-Logits rekonstruierbar, keine16D-Zeitreihen.
- `target_organisms.tsv`, `target_summary.tsv`: vollständige Zielereignisse/Wechsel/Erstlogits und organismenweise Aggregation samt Fehlerraten.
- `background_organisms.tsv`, `background_summary.tsv`: alle556 Positionen je Organismus bzw. aggregiert, einschließlich nie schwarzer Positionen.
- `neighbors.tsv`: Seed/oben/unten/links/rechts für alle129 Zeiten; Logit-Mittel/SD/Median/10–90%/Min/Max, Schwarzquoten sowie Sigmoidwerte.
- `pair_order.tsv`, `activation_maps.npz`: Rohzählungen und Relationswahrscheinlichkeiten bzw. per-Organismus-Zielereignisse, Paarmatrizen, Hintergrundhäufigkeiten und Gesamtmasken-Exaktheit.
- `organism_events.tsv`, `time_summary.tsv`: Gesamtbildung/Erhaltung sowie zeitabhängige Hintergrund-/Zielzahlen. `results.json`: Kernergebnisse und vollständige erste Gleichstandslisten.
- `activation_timing.png`: einzige Figur, für beideσ dieselbe Zeit-/SD-/Hintergrundfarbskala sowie Logitachsen. F-Median-first/stable-Karten, stable_on-SD, Nachbar-Logitmittel/10–90%, Hintergrund-„jemals schwarz“-Häufigkeiten. Rot markiert(0,+1). F-Kontur im Hintergrundpanel dient nur der Orientierung.
- `audit.json`, `simulation.json`, `verification.json`, `plan.json`, `manifest.sha256`: Herkunft, Budget und Konsistenz. simulate.log und analyze.log dokumentieren die Prozesse.

## Ausführung und Reproduktion

Serverordner `/home/claus/projects/SymmetricMorpho/24_F_Activation_Timing`. In einer separaten neuen Ergebniskopie bei unverändertem Task20-Nachbarordner:

```text
CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4 python -Bu simulate.py
python analyze.py
python report.py
python verify_server.py
python manifest.py
python manifest.py --check
```

analyze.py/report.py/verify_server.py arbeiten nur mit gespeicherten Readouts und Checkpointhashes, führen keine NCA-Schritte aus. report.py prüft die Ereignisse unabhängig Sample für Sample und vergleicht Hintergrund-/Gesamtereignisse gegen Rohdaten. Frühest-Logits sind beobachtete Messwerte, keine mechanistische Zerlegung. Task1–23 unverändert, Task25 wird nicht automatisch begonnen.
