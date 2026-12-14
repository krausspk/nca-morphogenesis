# Task27: Frühe F-Morphogenese, t=0…6

Beobachtende Analyse des Anfangs, keine neue Intervention und kein NCA-Training. Genau32 neue unabhängige Starts, kanonische Pose0°,σ0°, Originalinitialisierung. Fünf interpretierte Hauptfiguren und [ERGEBNISSE.md](ERGEBNISSE.md). Neue Python-Dateien mit zwei Leerzeichen Einrückung. Kein Task28 automatisch gestartet.

## Quellen und festes Protokoll

Nur Task20/runs/R1/best.pt (Update2500), SHA-256:

```text
09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc
```

Unveränderte globale PCA aus Task25/pca_basis.npz, SHA-256:

```text
8a89a77e1ab523aacb755dbc43e0233eb1809d2099a6076a0d70478ebe5ffe69
```

Keine neue globale/Frühzeit-PCA. Modell/protocol/targets byteidentische Task20-Kopien; Orthonormalität, Readout-w/b und Geometrie geprüft. h-/Logit-Rekonstruktion mit allen16 PCs numerisch geprüft, ohne binäre Maskenänderungen. Ganze Hauptanalyse bleibt in derselben Basis mit demselben zeitübergreifenden Mittelwert μ und den Task25-Vorzeichen (größte absolute Ladung positiv). Keine Normalisierung/Standardisierung der h-Felder für PCA.

plan.json wurde vor Datenerhebung/Modellwahl geschrieben, Hash in Audit/Ergebnis. Neue individuelle CUDA-Seeds **271000+i**, i=0…31. Original draw(1,...,zero=True): h-Rauschen SD0,05, Marker+2 in Kanälen0…3 der zufälligen Seedzelle, θ=0. Formaler Pose-Generator1271000+i wird nicht konsumiert. Vier Batches à8 bis exakt6, einschließlich t=0. Alle32 gehen in Mittel/SD-Karten ein; kein Best-Case-Organismus gewählt. Kein Aufstocken auf64, keine10°-Kontrolle. θ jedes Schritts bitgleich, NCA-Gewichte vor/nachher bitgleich, requires_grad=False und inference_mode. Genau32 neue Rollouts, keine zusätzlichen langen Läufe.

Server: `/home/claus/projects/SymmetricMorpho/27_Early_PCA_Morphogenesis`. Freie physische GPU1 (UUID GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4) vor Start geprüft. Persistente tmux-Sitzung early27, PyTorch2.5.1+cu118; tatsächliche Zeit in simulation.json. Keine Jobs auf GPU0 verändert. Nach Datenerhebung ausschließlich CPU-Auswertung aus gespeicherten Zuständen.

## Seedrelative Geometrie und Felder

u nach rechts, v nach oben, Seed=(0,0), (row,col)=(-v,u) modulo24. canonical_indices unverändert, alle576 Seedtranslationen auditiert. F20 Zielzellen, lokaler13×13-Hintergrund149. A=(0,+1) liegt im mittleren Balken, Seed selbst außerhalb des F. raw_early.npz enthält vollständige kanonische24×24-h-/Logitgitter; negatives row/col modulo24 gewrappt. Lokale13×13-Karten in aufsteigendem v, origin='lower'.

z=(h−μ)E und c=z·a komponentenweise, a=wE; logit=b_eff+Σc, b_eff=b+wμ. Alle16 Beiträge für exakte Rekonstruktion, Darstellung hauptsächlich PC1–3. Δz(t)=z(t+1)−z(t) für t=0…5. Mittel über Organismen und Stichproben-SD (ddof1). Beiträge und Roh-Scores sind verschiedene Größen; Varianzanteile keine kausalen Gewichte.

Pro PC/View eine feste Skala über alle dargestellten Zeiten/Zellen: Score-/Inkrement-/Beitragsmittel symmetrisch um0, SD-Skala0…max über alle Zeiten. Keine individuelle Panelskalierung. Exakte Limits in figure_metadata.json. Kontur schwarz=spätere F-Maske; grün=momentan in mehr als50% der32 Starts schwarz. Dieses Mehrheits-Overlay ersetzt nicht individuelle Aktivierungszeiten. Markierungen: ○ Seed,★ A,◇ alle sechs mittleren Balkenzellen,× empfindliche obere Zelle(−1,+4).

Erste Schwarzzeit genau nach original logit>0, Gleichheit ist weiß; einschließlich t=0. first_on_to6=−1 bedeutet im neuen Beobachtungsfenster nicht gesehen, keinesfalls „nie“ oder künstlich6. Argmax/Argmin in0…6 sind Fensterstatistiken; Extremum am Rand ist kein nachgewiesener vollständiger Gipfel. Auch der kleinste positive Δz-Wert ist kein wirkliches Fallen. Diese Grenzen werden ausdrücklich im Bericht erklärt.

## Historische Brücke für alle20 späteren Aktivierungen

Die meisten F-Zellen werden nach6 schwarz. Deshalb werden **keine** neuen32er-Trajektorien verlängert. TeilB verwendet Task24/target_summary.tsv, σ0, first_on-Median pro fester Zielposition; SHA im Plan. Alle20 Referenzmediane sind hier ganzzahlig. Vorher/Referenzzeit/nachher werden in **Task25s8 gehaltenen Originalorganismen IDs24…31** ausgewertet, aus deren bereits vorhandenen raw_full.npz. Dessen SHA ebenfalls im Plan; keine alten Dateien geändert und keine historische h-Reproduktion nötig.

historical_reference_crossings.tsv enthält je altem Organismus/Pixel die feste Task24-Referenzzeit, dort z1–3/Logits vor/bei/nach Referenz sowie tatsächlichen eigenen first_on. historical_reference_summary.tsv mittelt über8 historische Organismen, mit SD. Fixe Referenzzeit und individueller Crossing-Zeitpunkt werden nicht gleichgesetzt.

historical_actual_crossings.tsv untersucht separat jedes wirkliche Crossing der20 F-Zellen und der transienten lokalen Hintergrundzellen. Transient: mindestens einmal schwarz0…48, bei48 weiß. Das beweist keine unbegrenzte Nichtstabilität nach48. Alle149 Hintergrundzellen sind im alten gehaltenen Datensatz bei48 weiß. Nie-on-Hintergrund (alle49 Samples weiß) wird an denselben **unterschiedlichen** Task24-Referenzzeiten untersucht; doppelt vorkommende Mediane nicht mehrfach gewichtet. Diese Vergleichsgruppe ist nicht exakt nach Position oder Crossing-Ereignis gematcht; entsprechende Einschränkung im Bericht.

Musteranteile erst über jeweilige Zell-/Zeit-Ereignisse je Organismus, danach Mittel/SD über8 Organismen. Vorzeichenwechsel bedeutet striktes Produkt z(t−1)z(t)<0, Null selbst kein Wechsel. Muster „z1 fällt“: Δz1<0. Keine Zellen als zusätzliche unabhängige Replikate.

## Kleine interpretierbare Vorhersageprüfung

Neue32er-Kohorte: IDs0…15 Fit,16…23 Validation,24…31 Test. Ein Organismus mit allen169 Zellen bleibt vollständig in einem Split. Ziel pro Zelle: ursprünglicher Logit bei t=2>0; Inputs ausschließlich derselben Zelle bei t=1. Keine Seedkoordinate, Position, Maske, Nachbarn, θ, Zeitindex oder spätere h-Werte als Inputs. Dass die globale Basis aus vergangenen Task25-Trajektorien stammt, wird offengelegt; keine Anpassung an neue Teststarts.

Vier vorab festgelegte Featuresätze: z1; z1+z2; z1+z2+z3; c1+c2+c3. Ein logistischer Fit je Satz mit freiem Interzept, L2=0,01 auf Steigungen, ohne Suche. Numerisch: höchstens50 Newton-Schritte, Gradiententoleranz1e−9, feste Backtracking-Regel bis20 Halbierungen; keine zusätzliche Modell-/LR-Suche. Objektiv:

```text
0.5*mean_positive(BCE) + 0.5*mean_negative(BCE) + 0.5*0.01*||beta_slopes||^2
```

Featuremittel/Populations-SD ausschließlich aus16 Fitorganismen (SD-Untergrenze1e−6). Diese Standardisierung gehört nur zu den vier Prädiktoren, verändert keine PCA-Karten. Validation wird ohne Auswahl/Tuning berichtet. Unveränderte Scoregrenze0,5. Klassengewichtete Scores sind nicht auf die seltene Ereignisprior kalibriert. Nach Test keine Schwellenanpassung oder Auswahl eines „besten“ Modells. c123 ist wegen nichtverschwindender a1/a2/a3 nach Standardisierung nur eine vorzeicheninvertierte Darstellung derselben drei z-Features; Gleichheit der Scores geprüft, keine zweite unabhängige Information.

Pro Organismus ROC-AUC (bei Bindungen0,5), Average Precision mit korrekt gruppierten Scorebindungen, balanced_accuracy, Precision/Recall/F1/gewöhnliche Accuracy und TP/FP/FN; dann Mittel und Stichproben-SD. Bei keiner positiven Vorhersage Precision/F1=0. Konstant-weiß-Baseline mit Score0: bei einem positiven Pixel unter169 AP=1/169, AUC0,5, Accuracy168/169. Positivzahl wird aus Originaldaten berechnet, nicht als Label angenommen. Keine Bewertung allein über durch weiße Klasse dominierte Accuracy. Kleiner Test mit8 Organismen betrifft nur die erste Schwarzstelle bei fester Pose/σ, nicht das ganze spätere F.

## Fünf Hauptfiguren und Dateien

1. early_field_mean_sd.png: PC1–3, jeweils Mittel/SD bei allen sieben Zeiten, eindeutige Skalen und Überlagerungen.
2. increments_readout_maps.png: Δz1–3 für alle sechs Übergänge, c1–3 bei allen sieben Zeiten. Nicht gezeigte Δz-SD dennoch im NPZ/TSV.
3. middle_bar_traces.png: alle sechs Balkenzellen (u=−4…+1,v=+1), z1/2/3 und Logit, Mittel±SD über32.
4. readout_asymmetry.png: vier Seednachbarn1→2, Beitragsebenen an A, individuelle frühe Crossings der Folge-Balkenzellen, historische Negativkontrolle.
5. simple_prediction.png: alle vorab festgelegten Modelle/Baseline, Test-Rangmetriken und feste Grenzwerte, vorab dargestellte z1/z123-Testscorekarten (kein Best-Test-Modell gewählt).

raw_early.npz: vollständige32×7×24×24×16 h und Original-Logits, Zeiten, Seed/RNG-Daten und h0-Hashes. early_fields.npz: alle16 lokalen Scores/Beiträge, volle24×24-PC1–3, alle Mittel/SD/Inkremente/Beitragskarten, Schwarzquoten. field_summary.tsv: räumliche Kartenwerte als Tabellen.

early_cell_series.tsv/early_cell_summary.tsv: Balken, Seed/vier Nachbarn und empfindliche obere Zelle, alle Zeiten mit h-Projektionen/Beiträgen/Logits. bar_first_on.tsv/bar_crossings.tsv: Beobachtungsnenner, argmax/argmin, erste Crossings und jeweilige Δc1/2/3/Rest. neighbors.tsv, neighbor_changes.tsv und zugehörige Summary-TSVs: vier Seednachbarn bei0/1/2 und Übergänge0→1/1→2.

historical_reference_*.tsv, historical_actual_crossings.tsv, pattern_organisms.tsv/pattern_summary.tsv: getrennte8er-Brücke zu Task24, keine Mischung mit neuen32. predictors.npz/prediction_probabilities.npz: gefittete Koeffizienten/Fitstandardisierung und alle Vorhersagen; prediction_organisms.tsv/prediction_summary.tsv und vollständige Optimierungsverläufe in results.json.

## Reproduktion und Stopp

In einer separaten neuen Ergebniskopie bei vorhandenen unveränderten Task20/24/25-Ordnern:

```text
python prepare.py
CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4 python -Bu simulate.py
python analyze.py
python report.py
python verify_server.py
python manifest.py
python manifest.py --check
```

Plan/Simulationsmarker/Ergebnisdatei verhindern automatische Wiederholung. Simulationsfehler erzeugt failure.json und Stopp. Report/Verifikation verwenden ausschließlich gespeicherte Daten, keine neuen NCA-Schritte oder Klassifikatorfits. Explizit getrennt: A beobachtete Feldmuster, B exakte algebraische Readoutzerlegung, C unbewiesene Hypothesen über den nichtlinearen Update-Prozess. Frühzeitige Vorhersagbarkeit ist kein kausaler Mechanismus. Nach Bericht vollständig STOPP.
