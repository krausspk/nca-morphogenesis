# Task26: Einmalige kausale Impulse in h

Begrenzter gepaarter Eingriffspilot:24 neue Organismen,18 Zweige je Start, maximal432 kurze Folge-Trajektorien bis48. Keine NCA-Gewichte geändert, keine Probes, keine PCA-Neufits oder adaptive Erweiterungen. Ergebnisinterpretation in [ERGEBNISSE.md](ERGEBNISSE.md).

## Unveränderte Quellen und vorher festgelegter Plan

Original Task20 F-R1 best.pt (Update2500), SHA-256:

```text
09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc
```

Task25/pca_basis.npz SHA-256:

```text
8a89a77e1ab523aacb755dbc43e0233eb1809d2099a6076a0d70478ebe5ffe69
```

Task25/raw_full.npz als ausschließliche Dosisquelle, SHA-256:

```text
b617c1b3cbc055ab02f301711055ecf3a7e5a0883e2f28adb1daca8ef78f16b7
```

prepare.py prüft die Dateien vor Berechnung der Dosis/Richtungen und schreibt plan.json, directions.npz und conditions.tsv **vor** einem neuen Start. Keine neuen Interventionsdaten werden zur Dosiswahl benutzt. Originale model.py/protocol.py/targets.py byteidentisch zu Task20. Checkpoint-/Basis-Hashes, w/b, Orthogonalität und die h-/Logit-Rekonstruktion auf bereits gespeicherten Task25-Zuständen werden vor dem ersten neuen NCA-Schritt erneut auditiert. Keine neue PCA.

## Dosis und Richtungen

ε=0,25·Median der48 Normen ||h_r(2)−h_r(1)||₂ aus24 Task25-Fitorganismen an A=(0,+1),S=(0,0). Numerisch **ε=0,374654125244112**; Median1,498616500976448. Referenznormen [24,2] in directions.npz, vollständige Verteilungszusammenfassung in plan.json/prepare.log. Es handelt sich um eine gemeinsame relative Dosis, nicht um eine Garantie eines linearen Wirkbereichs. Dieselbe absolute Norm an beiden Orten, obwohl deren natürliche Zustandsänderungen verschieden groß sind.

P=w/||w||. O2/O3 sind die orthogonal zu w projizierten und danach normierten originalen PC2/PC3 aus Task25. Sie sind **keine unveränderten PCs**. Ihre Projektionsnormen betragen0,988640 bzw.0,933624, also weit oberhalb1e−6. Originale signed Winkel zu w:98,64° bzw.110,99° (vorzeichenfreie Achsenwinkel81,36° bzw.69,01°); genaue Werte in plan.json. OR entsteht aus NumPy default_rng(260026), PCG64, standard_normal(16), danach identischer Orthogonalprojektion/Normierung. Eine feste OR für alle Starts, keine Richtungswahl anhand von Effekten.

Alle Richtungen Norm1; O2/O3/OR erfüllen |d·w|/||w||<1e−6. P·w=||w||. Gespeicherte Richtungen float64, angewandte Impulse in NCA-float32; Rundung explizit auditiert. Tatsächliche Impulsnorm weicht höchstens2e−6 von ε ab. P muss am gepulsten Pixel ±ε||w|| als Logitänderung innerhalb einer absoluten1e−5-Toleranz erzeugen. Bei O muss |ΔLogit|<1e−5 sein UND die vollständige binäre Maske bei1 unverändert bleiben. Kein Beschneiden des Impulses, keine nachfolgenden Projektionen oder erneuten Pulse.

## Kohorte, Orte und Timing

24 individuelle CUDA-Datengeneratoren mit Seeds **261000+i**, i=0…23, disjunkt zu bisherigen Starts. Original draw(1,...,zero=True): h-Normalrauschen SD0,05, zufälliger Seedort, +2 auf h-Kanälen0…3 am Seed. Pose0°, σ0°, θ=0 in allen Zellen und nach jedem Schritt bitgleich. Pose-RNG261000+i+1000000 formal mitgegeben, im zero-Modus ungenutzt. Modell eval(), requires_grad=False, inference_mode.

t=0 ist Initialzustand. **Ein** normaler Schritt nach1 je Organismus. Erst dann wird dieser Zustand samt θ in18 bitgleiche Zweige geklont. Bedingungen in fixierter Reihenfolge:

- Branch0 Kontrolle, kein Eingriff.
- Branch1 SHAM, eigener Zweig mit Δh=0.
- Branch2…9 an A=(0,+1): P+,P−,O2+,O2−,O3+,O3−,OR+,OR−.
- Branch10…17 dieselben acht Impulse an S=(0,0).

Einmalige Änderung ausschließlich der16 h-Werte einer Zelle **nach** dem normalen Update zu1, **vor**1→2. Nachträgliche t=1-Logits werden gemessen und in der first_on-Analyse berücksichtigt. Die t=0-Readouts sind identisch; der gemeinsame t=1-Zustand vor Puls ist gespeichert. Alle nachfolgenden Updates unverändert. Keine Änderung von θ, anderen Zellen oder Gewichten. SHAM und Kontrolle müssen bei jedem Zeitpunkt sämtliche h-/Logitwerte bitgleich liefern. Impulse außerhalb einer typischen Zustandsverteilung sind nicht durch eine nicht veränderte binäre Maske ausgeschlossen; min/max der h-Werte nach Puls und Größenbezug werden berichtet.

Geometrie unverändert: u rechts,v oben,(row,col)=(-v,u) modulo24, canonical_indices zur Seedzentrierung. Alle576 Seedtranslationen geprüft, A ist mittlere F-Querlinie, S ist Hintergrund. Vollständiges Grid24×24; F hat20, Hintergrund556 Zellen. Schwarz ausschließlich bei Logit>0. Die Erstzellennachbarn sind aus den tatsächlichen Koordinaten bestimmt, nicht aus Bildindices abgelesen.

## Endpunkte und organismenweise Statistik

Alle Zweigunterschiede beziehen sich auf **denselben Organismus und seine Kontrolle**. Ort/Richtung/Vorzeichen bleiben getrennt. Mittel, Median, Stichproben-SD und Min/Max über24 Organismen; Zellen und Zeiten sind keine zusätzlichen Replikate. Keine Signifikanztests oder adaptive Erweiterung bei kleinen/großen Effekten.

first_on der20 F-Pixel einschließlich t=0…48. Fehlend=−1; Δfirst nur berechnet, wenn beide Ereignisse beobachtet, sonst leeres TSV-Feld statt Einsetzen von48. Beide tatsächlichen Zeiten/Missingflags stehen in activation_shifts.tsv. Anzahl betroffener Organismen und Pixel-Organismus-Paare explizit. P-bedingte sofortige Schwellenänderung bei1 getrennt von späteren Effekten ab2.

Gesamtexaktheit: alle576 Zellen exakt zum vorgeschriebenen F. Endexaktheit48, erste vollständige Exaktheit und durchgehend exakt ab erster Bildung getrennt. Binäre Abweichung von Kontrolle: Maximalzahl und Summe über49 diskrete Samples, zusätzlich separat2…48 und bei48. Die Summe ist ein Pixel-Sample-Zähler, kein kontinuierliches Integral. Hintergrund: Anzahl verschiedener irgendwann schwarzer556 Nichtzielzellen und vorübergehend schwarzer Zellen (irgendwann schwarz, bei48 wieder weiß), letztere nicht als gewünschte Zielaktivierung bezeichnet.

Unmittelbar bei2: Logit und ||Δh||₂ am Eingriffsort/vier direkten Nachbarn; first_on und Einzigkeit von A als allererster Zelle im ganzen Grid separat. Logit-Zeitreihen der beobachteten A/S/A-links-Zellen für alle Zeiten und Zweige.

Verdeckte Antworten: Δh(Branche−Kontrolle) gespeichert bei2,3,5,8,16,32,48. Entfernung **toroidale Manhattan-L1-Distanz** um den gepulsten Ort, wegen vier Nachbarn natürliche Ausbreitungsgeometrie. Schalen0,1,2,3,4+ umfassen1,4,8,12,551 Zellen. RMS(||Δh||₂)=sqrt(Mean_cells Σ_channels Δh²), nicht zusätzlich durch16 dividiert. max Norm, Anzahl/Fraction exakt nicht identischer Zellen zusätzlich. Kontrolle/SHAM haben keine Interventionsposition; ihre Null-Schalenantwort ist formal um A verankert und nicht als räumlicher Eingriff interpretiert.

Support bei2 nur innerhalb Distanz1, bei3 innerhalb2 und bei5 innerhalb4 geprüft. Spätere Unterschiede können weit reichen oder trotz gleicher Binärmaske bestehen bleiben; aus binärer Gleichheit wird keine h-Gleichheit gefolgert. hidden_without_any_pixel_difference bedeutet: Δh an einem gespeicherten Zeitpunkt nicht null, vollständige Binärtrajektorie0…48 dennoch identisch.

## Rohdaten und Ausgaben

raw/organism_*.npz je Start enthält:

- logits [18,49,24,24], seedrelative Originalreadouts aller Zeiten/Zweige;
- control_h [49,24,24,16], vollständige Kontrollzustände;
- delta_h [18,7,24,24,16] zu hidden_times; damit alle Schalen-/t2-Werte ohne Rollout nachprüfbar;
- h0, gemeinsames h1_before, site_before/site_after/actual_impulses [18,16], Seed/RNG-ID und h0-Hash;
- Zeiten, Zielmaske und Zielindices. θ konstant0, laufend bitgleich geprüft, keine riesige zusätzliche θ-Zeitreihe nötig.

conditions.tsv/organisms.json legen Paarungen offen. organism_effects.tsv, activation_shifts.tsv, hidden_response.tsv, t2_neighbors.tsv, logit_series.tsv sind Einzelorganismusdaten. summary.tsv, condition_counts.tsv, activation_summary.tsv, hidden_summary.tsv, logit_summary.tsv und t2_neighbor_summary.tsv aggregieren paarweise Unterschiede mit expliziten Nennern. results.json/audit.json/simulation.json/verification.json/manifest.sha256 sichern Quellen, Budget und Konsistenz.

Maximal3 Figuren, stets alle24 Organismen statt ausgewählter Best-Cases: mittlere Δfirst_on-Karten für beide Orte, vier Richtungen und getrennte Vorzeichen; frühe gepaarte ΔLogitkurven; räumlich-zeitliche Schalenantworten. Ihre Inhalte und genauen Skalen im Bericht.

## Ausführung und Stopp

Research-PC war beim Vorbereiten vorübergehend nicht erreichbar; es wurden bis zur Wiederverbindung keine neuen NCA-Starts berechnet. Danach freie physische GPU1 geprüft, UUID GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4. Persistente tmux-Sitzung causal26,24 Organismen seriell, pro Organismus18 kleine Zweige gemeinsam gebatcht. Gemeinsamer Präfix bis1 nur einmal berechnet. PyTorch2.5.1+cu118; tatsächliche Zeit in simulation.json. Keine bestehenden Jobs verändert.

In einer **separaten neuen** Ergebniskopie mit unveränderten Task20-/Task25-Quellen:

```text
python prepare.py
CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4 python -Bu simulate.py
python analyze.py
python report.py
python verify_server.py
python manifest.py
python manifest.py --check
```

plan.json, RUN_STARTED.json und results.json verhindern automatische Wiederholung der jeweiligen Phase. Bei technischem Simulationsfehler failure.json und Stopp, keine Reparatur-/Suchserie mit neuen Starts. Analyse/Report/Verifikation nutzen nur gespeicherte Readouts/Zustände, keine NCA-Schritte und keine Neufits.

Ein Effekt einer O-Richtung bedeutet kausale Sensitivität gegenüber **diesem projizierten Impuls an diesem Ort/Zeitpunkt/Dosis**. Er beweist keine natürliche PCA-Eigenmode, keine interne Positionskarte und keine Notwendigkeit einer solchen Richtung für ungestörte Entwicklung. P unterscheidet sich trotz gleicher Impulsnorm im sofortigen Readout. Nach diesem Pilot vollständig STOPP.
