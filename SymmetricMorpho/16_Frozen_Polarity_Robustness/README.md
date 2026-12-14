# Task16 · Kurzes Nachtraining für eingefrorene Winkelunordnung

Ein Fine-Tuning-Lauf aus dem erfolgreichen Task11-B-Checkpoint, unveränderte Architektur und statische θ-Felder. Nach400 Updates wurde wegen Validierungsregression bei0° **nicht** auf800 fortgesetzt. Die vorab festgelegte Regel wählt Update200. Ein einziger neuer gepaarter Kurztest vergleicht genau diesen Kandidaten mit dem Original. Ergebnisse einschließlich sämtlicher Fehlschläge stehen in `ERGEBNISSE.md`; die Zwischenentscheidung in `PILOT.md` und `continuation.json`.

## Herkunft und eingefrorene Winkel

`source_B.pt` ist die byteidentische Task14-Kopie des Task11-B-Checkpoints von Update3600, SHA-256 `afa6ca847aa3172accb286702cf064fb65705a44d59ebc550216ce28eea81fcf`. `model.py` und `archived_b.py` sind byteidentische Kopien der Task14-B-Implementierung, `targets.py` und `protocol.py` die dort geprüften Ziel-/Poseimplementierungen aus Task12. Dateihashes und Quellpfade: `provenance.json`. Ordner1–15 bleiben unverändert.

Das Modell wird ausdrücklich als `SteerableNCA('B')` geladen: 24×24-Torus,16D-h, ursprüngliche64–64–17-MLP-/h-Update-/Readoutgleichungen. Die B-Rückgabe ist exakt `next_theta = theta`. Der im Originalcode zuvor berechnete Winkelvorschlag wird verworfen. Die Winkel werden weder durch Zellupdates noch durch den Optimizer angepasst; die unbenutzte Winkelausgangszeile erhält exakt null Gradienten. Keine neuen Parameter oder Kopplungen.

Pro Trajektorie: ursprüngliches h-Gaußrauschen SD0,05, zufälliger Seedort und +2 in seinen ersten vier h-Kanälen. φ wird über alle vier Vierteldrehungen gleichverteilt gezogen; pro Trainingsbatch sind die acht zufällig permutierten Posen exakt2 je φ. θᵢ=(φ+σzᵢ) mod2π mit unabhängigen zᵢ∼N(0,1), einschließlich Samenzelle, bleibt über alle48 Trainings- bzw.128 Auswertungsschritte unverändert. Die vorgegebene F-Pose folgt nur aus φ und Seedposition; beides ist kein zusätzlicher Netzeingang. Keine Best-of-four-Erfolgswertung.

## Training und Datenströme

Frischer Adam, LR0,0001 konstant, Batch8, Gradientennormlimit1. Die unveränderte Morphologie-BCE/Softplus hat Vordergrundgewicht4 und Supervision t=32,36,40,44,48. Keine zusätzlichen Loss-Terme. `engine.py` übernimmt die erprobte Task12-CUDA-Graph-Trainingsimplementierung und ergänzt lediglich einen Lernratenparameter sowie den θ-Endpuffer zur Kontrolle. Capture/Warmup werden vollständig auf Quellgewichte und Adam-Zustand0 zurückgesetzt. Alle regulären Trainingsstarts werden außerhalb des Graphs gezogen.

σ pro Trajektorie unabhängig aus der festen Mischung0°/5°/10° mit Wahrscheinlichkeiten25%/50%/25%. σ ist eine Standardabweichung; kein Abschneiden der Normalverteilung. Jedes Beispiel hat eigenes h, Seed, φ und z. Verwendete CUDA-Generatoren:

| Zweck | h/Seedort | Pose | z-Feld | Mischung |
|---|---:|---:|---:|---:|
| Audit/verworfener Smoke |165710|2165710|165712|165713|
| Training |165720|2165720|165722|165723|
| Feste Validierung |165730|2165730|165732|nicht verwendet|
| Einmaliger finaler Test |165740|2165740|165742|nicht verwendet|

Die vorherigen Task15-Testdaten werden weder zum Training noch zur Auswahl verwendet. Die Validierung zieht32 Starts (acht je φ) einmal und prüft dieselben h/Seed/φ/z-Werte für σ0°,5°,10° bei Updates0,100,200,300,400. Der neue finale Test zieht einmal64 Starts (16 je φ) und verwendet dieselben h/Seed/φ/z-Werte für beide Modelle und alle vier Stufen0°,5°,10°,15°. Die Eingaben sind in den JSON-Ergebnissen mit SHA-256 dokumentiert.15° ist nicht trainierte Extrapolation.

## Vorab festgelegte Checkpointregel und Stufen

`criteria.json` liegt vor dem GPU-Lauf vor. Ein Kandidat ist nur zulässig, wenn **Formation bis48 und durchgehende Erhaltung bis128 bei0° jeweils mindestens die Quellmodell-Validierungszahlen erreichen**. Hier bedeutet das streng32/32 in beiden Maßen. Unter den zulässigen Kandidaten lexikographisch maximieren: durchgehende5°-Erhaltung, frühe5°-Formation, durchgehende10°-Erhaltung, frühe10°-Formation, danach frühere Updates. Update0 ist verpflichtender und ausdrücklich markierter Quellenkandidat. Keine Auswahl anhand der finalen Tests oder des Task15-Testsets.

Phase0: kompakter Hash-/Masken-/Autograd-/Frozen-Winkel-Audit,48-Schritt-σ0-Abgleich mit separat importierter Archivimplementierung,20 verworfene Smoke-Updates. Phase1:400 reguläre neue Updates, dann Stopp und dokumentierte Bilanz. Der0°-Rückgang des aktuellen400er-Zustands verbietet die optionale Fortsetzung gemäß den Nutzerbedingungen; es wurde keine weitere Trainingsstufe gestartet. Phase2: ein gepaarter finaler Kurztest beider festgelegter Modelle, je vierσ×64 Starts nur bis128. Keine512er-/4096er-Tests, keine zusätzlichen Replikate, Dosen, Checkpointsuchen oder PCA-/Spektralprogramme. Optionale zusätzliche Beispieltrajektorien wurden zur Kostenbegrenzung ausgelassen.

`resume.pt` und `state_400.pt` enthalten Quellgewichtsidentität, Modell, vollständige Adam-Momente und Zähler, alle vier tatsächlich verwendeten Generatorzustände, Historie, Einzelbatchverluste und Datenhäufigkeiten. `last_400.pt` bezeichnet den400er-Endzustand, `best.pt` den gewählten200er-Kandidaten. Alle Checkpointhashes stehen in `hashes.json`. Bei einer autorisierten Fortsetzung werden Gewichte, Adam und die vier Datenstreams aus dem gespeicherten Zustand wiederhergestellt; eine solche Fortsetzung wurde hier ausdrücklich nicht gewählt.

## Erfolgsmaße, Laufzeit und Reproduktion

Formation verlangt eine erste pixelgenau korrekte vorgeschriebene F-Pose bis48. Durchgehende Erhaltung verlangt danach bis128 in **jedem** Schritt null Fehlerpixel. Wiedererholung, Endexaktheit, erste Bildung/Abweichung, Endfehler und Soft-IoU bleiben getrennt. Auch nur kurz exakte Formen mit späterem Fehler gelten nicht als durchgehend erhalten. In jeder Inferenz wird das vollständige θ-Feld nach jedem Schritt bitgenau verglichen; im Training garantiert die unveränderte B-Rückgabe die Identität aller Zwischenschritte, ergänzt durch Audit und Kontrolle des48er-Endpuffers.

Research-GPU, physische GPU1 UUID `GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4`, GTX TITAN X, PyTorch2.5.1+cu118. Alles seriell. Serverpfad `/home/claus/projects/SymmetricMorpho/16_Frozen_Polarity_Robustness`. Für den reinen CPU-Bericht werden NumPy und Matplotlib benötigt. Exakte Float32-Wiederholung erfordert dieselbe CUDA-/Bibliotheksumgebung.

```bash
export CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4
python -Bu experiment.py audit
python -Bu experiment.py train --end 400
# Pilot sichten; continuation.json dokumentiert hier continue=false.
python -Bu experiment.py test
python report.py
```

`experiment.py test` verweigert eine automatische Wiederholung, wenn `final_test.json` bereits existiert. Die gelieferten Daten müssen für einen unabhängigen Reproduktionslauf in eine separate Kopie übernommen werden; keine alten Ergebnisse überschreiben. `report.py` liest ausschließlich vorhandene Daten, kontrolliert Quellhash/Optimizer/Checkpointwahl und erstellt kompakte TSV-Dateien, genau eine Grafik sowie den Ergebnisbericht. Keine neuen GPU-Rechnungen bei der Berichterstellung.

Die gemessene Update-Walltime, Audit-/Smoke- und finale Testzeit stehen in JSON und Bericht. Die gesamte Trainingsprozessdauer wird zusätzlich aus den ursprünglichen serverseitigen Log-/Abschlusstimestamps mit etwa1s-Auflösung berichtet; sie enthält Initialisierung, Validierungen und Ausgabe. Dies sind Prozess-/Update-Walltimes bei Nutzung einer einzelnen GPU, keine profilerbasierten Kernelzeiten.
