# Task19: gezieltes Fine-Tuning für10° bei eingefrorenen Winkeln

Ein Lauf aus Task18 best.pt mit neuem Adam,400 neue Updates. Das Gate für weitere400 Updates wurde nicht erreicht; keine zweite Stufe. Die vorab festgelegte Auswahl wählt Update400. Im einmaligen neuen gepaarten Test verbessert sich die10°-Erhaltung bis128 von23/64 auf26/64, bis256 jedoch nicht (22/64→21/64).0° bleibt64/64,5° verbessert sich netto53/64→57/64 bis256. Details und einzelne Gegenverluste: `ERGEBNISSE.md`.

## Quellen und unverändertes Modell

`source_B.pt` ist die byteidentische Kopie von `18_Frozen_Robustness_Continuation/best.pt`, SHA-256 `abafe5c199996f5a7d5566732eb3d957cfc3d49827c76a34e13808df8722acb7`. Der Hash wurde vor Verwendung lokal und im Audit geprüft. Quelle ist Update0 dieses Tasks, nicht das ursprüngliche Task11-Modell. Ordner11–18 werden nicht verändert. `provenance.json` dokumentiert die tatsächlichen Quellpfade/Hashes für Modell, Archivimplementierung, Masken, Protokoll und Trainer.

`model.py`, `archived_b.py`, `protocol.py`, `targets.py`, `engine.py` sind byteidentische Task18-Kopien.24×24-Torus, vier direkte Nachbarn,16D-h,64–64–17-MLP, linearer h-Readout; ausdrücklich `SteerableNCA('B')`. Rückgabe `next_theta = theta` bitgenau, berechneter Winkelausgang verworfen. Keine neuen Parameter, Eingänge, Winkelkorrektur, Kopplung oder Zusatzverluste.

Start: h-Gaußrauschen SD0,05, zufälliger Seedort,+2 in dessen ersten vier h-Kanälen. φ aus vier Vierteldrehungen; Trainingsbatch zufällig permutiert exakt2 jeφ. θᵢ=(φ+σzᵢ) mod2π, zᵢ iid N(0,1), auch am Seed, danach statisch. σ ist eine **Standardabweichung**, keine Begrenzung. Ziel-F ausschließlich in der vorgegebenen seed-relativenφ-Pose; keine Best-of-four-Wertung oder zusätzlicheφ-/Koordinateneingabe.

## Einziger Trainingsarm und Auswahl

Frischer Adam (keine Task18-Momente), LR0,0001 unverändert, Batch8, Clip1. Feste Mischung σ0°/5°/10° mit20%/30%/50%, unabhängig je Beispiel. Kein15°-Training. Originaler Vordergrundfaktor4 und volles BPTT bis128:

```text
E = {32,36,40,44,48}; L = {64,80,96,112,128}
Loss = 0.5 * mean_E(MorphologieLoss) + 0.5 * mean_L(MorphologieLoss)
```

Beide Gruppen separat mitteln, keine Detaches oder No-Grad-Segmente, keine256er-Supervision. CUDA-Graph-Warmup/Capture setzt Gewichte und Adam vollständig zurück. Drei Dry-Updates werden verworfen. Freigabeschwellen vorab:≤0,2s/Update und≤1024MiB allocierter Peak (gegenüber ca.0,077s/397,5MiB in Task18). Tatsächlich ca.0,077s/Update und397,5MiB. Keine LR-/Batch-/Architektursuche.

`criteria.json` liegt vor der Optimierung vor. Quelle0 ist verpflichtender Kandidat. Zulässige neue Checkpoints:0°32/32 durchgehend bis128 und5° mindestens so viele wie Quelle0 auf **derselben neuen**32er-Validierung. Hier liegt die5°-Referenz bei30/32. Rangfolge:10°-Erhaltung,5°-Erhaltung,10°-Formation≤48, frühere Updates. Update200 und400 haben jeweils10°12/32 und5°30/32;400 gewinnt durch höhere frühe10°-Formation24 statt18.

Sicherheitsstopp bei200, wenn0°<28/32: trat nicht ein. PhaseII nur wenn letzter400er-Zustand0°≥31 und5°≥29 UND ein neuer zulässiger Kandidat10°≥16/32 erreicht. Der letzte Zustand besteht die0°-/5°-Bedingungen (32/30), aber kein Kandidat erreicht16 bei10°. `pilot_decision.json` verweigert deshalb PhaseII. Bei positiver Freigabe würde exakt der400er-Endzustand mit Adam/RNG fortgesetzt, nicht best.pt; dieser Pfad wurde hier nicht ausgeführt.

## Seeds und Testtrennung

| Zweck | h/Seedort | Pose | z | σ-Mischung |
|---|---:|---:|---:|---:|
|Audit/Dry|195710|2195710|195712|195713|
|Training|195720|2195720|195722|195723|
|Feste Validierung|195730|2195730|195732|nicht verwendet|
|Einmaliger Finaltest|195740|2195740|195742|nicht verwendet|

Validierung bei0,100,200,300,400:32 feste Starts, acht jeφ, σ0°,5°,10°, jeden Schritt bis128. Die Quelle erreicht auf dieser neuen Kohorte10°7/32; die älteren Task18-Validierungszahlen13/32 betreffen andere Starts. Das vorher festgelegte absolute Fortsetzungsgate16/32 bleibt unverändert.

`selection.json` fixiert Update und Hash vor dem Test. Einmal64 neue Starts (16 jeφ), gepaart über Quelle/Kandidat und σ0°,5°,10°,15°, jeweils bis256. Alle h-Felder, Seedorte,φ und standardnormalen z sind identisch; SHA-256 in den JSON-Berichten.128er-Zahlen sind Präfixe derselben256er-Trajektorien, keine zweite Kohorte. Quelle/Kandidat bekommen keine Test-basierte Nachauswahl. Alle576 Winkel werden in jedem Inferenzschritt bitgenau verglichen.

Erfolg: erste pixelgenaue vorgeschriebene Pose≤48 und danach null Fehlerpixel in jedem Schritt bis128 bzw.256. Quoten über sämtliche64 Starts. Erste Formation, Ausfall, Erholung, Endexaktheit/Endfehler/Soft-IoU sind getrennt. Erholung macht einen früheren Verlust nicht rückgängig.15° ist ausschließlich Extrapolation.

## Artefakte, Resume und Reproduktion

`state_0.pt`, `state_100.pt`…`state_400.pt`: vollständiger Modell-/Adam-/Vier-RNG-Zustand, Historie, Verluste und Häufigkeiten. Quelle0 enthält nachweislich Adam-Schritt0 und Nullmomente. `last_*.pt` sind die jeweiligen Gewichte, `resume.pt` der letzte Zustand, `best.pt` die Auswahl. `state_hashes.json` sichert jeden Zwischenzustand unmittelbar; beim Resume werden Dateihash, Modellwerte, Adam und RNG bitgenau geprüft. Abgeschlossene Phasen oder Sicherheitsstopps werden nicht automatisch wiederholt. Ein unterbrochener Prozess setzt am letzten gesicherten Update fort, ohne einen neuen regulären Lauf zu beginnen.

Research-GPU, zugewiesene physische GPU1 UUID `GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4`, GTX TITAN X, PyTorch2.5.1+cu118, NumPy2.5.4. Nur serielle GPU-Jobs; Trainingsprozess in tmux. Serverpfad `/home/claus/projects/SymmetricMorpho/19_Frozen_Robustness_10deg`. Reproduktion in einer separaten leeren Ergebniskopie:

```bash
export CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4
python -Bu experiment.py audit
python -Bu experiment.py train --end 400
python decision.py pilot
# Nur bei positivem Gate wäre train --end 800 erlaubt; hier NICHT ausgeführt.
python decision.py select
python -Bu experiment.py test
python report.py
python manifest.py
python manifest.py --check
```

`test` verweigert eine automatische Wiederholung bei vorhandener `final_test.json`. Der CPU-Bericht liest nur gespeicherte Daten: `history.tsv`, `validation.tsv`, `final_summary.tsv`, `paired_outcomes.tsv`, `late_losses.tsv`, `protected_regressions.tsv`, `test_organisms.tsv`, genau eine Grafik und `verification.json`. `timing.json` berichtet tatsächliche Audit-/Dry-/Trainings-/Test-Walltimes; keine reinen Kernelzeiten. `hashes.json` und `manifest.sha256` sichern Checkpoints bzw. Ein-/Ausgaben.

Nach400 Updates und einem gepaarten256er-Test wurde vollständig gestoppt. Kein Neutraining, weiterer Arm, Reparaturlauf, zusätzlicher Test oder512er-/4096er-Horizont. Der Versuch beantwortet die begrenzte Fortsetzungsfrage für ein gelerntes Netz, nicht eine allgemeine Notwendigkeit von Neutraining oder dynamischen Winkeln.
