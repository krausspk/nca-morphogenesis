# Task17: Frozen-Polarity-Nachtraining mit langem Supervisionsfenster

Ein Pilot mit **100 regulären Updates aus dem originalen B-Checkpoint**, danach genau ein unabhängiger gepaarter Test bis128. Keine Fortsetzung auf200, kein Neutraining und kein zweiter Trainingsarm. Die Winkel bleiben in sämtlichen Zellen einschließlich Seed konstant. Der gewählte100er-Kandidat verbessert die durchgehende5°-Erhaltung im neuen Test von41/64 auf52/64 und die10°-Erhaltung von3/64 auf17/64, bei unverändert64/64 für0°. Vollständige Tabellen und Einschränkungen: `ERGEBNISSE.md`.

## Quellen und einzige methodische Änderung

`source_B.pt` ist der unveränderte Task11-B-Checkpoint von Update3600, aus Task16/14 übernommen. SHA-256 `afa6ca847aa3172accb286702cf064fb65705a44d59ebc550216ce28eea81fcf`. `model.py`, `archived_b.py`, `targets.py`, `protocol.py` sind byteidentische Kopien der in Task16/14 verwendeten Dateien. `provenance.json` dokumentiert alle Quellpfade und Hashes. Die alten Aufgabenordner bleiben unverändert. Gestartet wird ausschließlich mit `SteerableNCA('B')`, niemals mit Task16-Update400 oder zufälligen Trainingsgewichten.

24×24-Torus, vier Nachbarn,16D-h, MLP64–64–17, linearer h-Readout und ursprüngliche h-Updategleichungen bleiben unverändert. B gibt exakt `next_theta = theta` zurück; der zuvor im Original berechnete Winkelvorschlag wird verworfen. Keine Winkelkorrektur, Kopplung, zusätzlichen Parameter oder Regularisierungsverluste. Vorhergesagte Winkelmuster sind kein Ziel.

Einzige Änderung des Trainingsziels gegenüber Task16 ist die zeitliche Supervision:

```text
E = {32,36,40,44,48}
L = {64,80,96,112,128}
Loss = 0.5 * mean(t in E) MorphologieLoss(t)
     + 0.5 * mean(t in L) MorphologieLoss(t)
```

Beide Gruppen werden ausdrücklich getrennt gemittelt. MorphologieLoss ist die unveränderte gewichtete BCE/Softplus mit Vordergrundfaktor4 und genau der durch φ vorgeschriebenen Zielmaske. **Alle128 Schritte werden vollständig rückpropagiert.** Keine Abtrennung von Zuständen, keine No-Grad-Segmente und keine Unterauswahl später Zeiten. Batch8 blieb möglich; es waren keine Speicher- oder Modellabweichungen nötig.

## Anfangszustände und Seeds

h-Rauschen SD0,05, zufälliger Seedort, Marker+2 in dessen ersten vier h-Kanälen. φ aus vier Vierteldrehungen, zufällig permutiert balanciert (Training2 je Pose im8er-Batch). Pro Organismus unabhängige Mischung σ0°/5°/10° mit Wahrscheinlichkeiten25%/50%/25%. θᵢ=(φ+σzᵢ) mod2π mit unabhängigen zᵢ∼N(0,1), einschließlich Samenzelle; danach vollständig eingefroren. σ ist eine Standardabweichung, kein Maximalwinkel. Das Netz erhält nur h und das vorhandene θ-Feld; Seedkoordinaten, φ und Zielmasken sind keine zusätzlichen Kanäle.

| Stream | h/Seed | Pose | z-Feld | Mischung |
|---|---:|---:|---:|---:|
| Audit / verworfener Dry-Run |175710|2175710|175712|175713|
| Reguläres Training |175720|2175720|175722|175723|
| Feste Validierung |175730|2175730|175732|nicht verwendet|
| Finaler Test |175740|2175740|175742|nicht verwendet|

Die Seeds sind von Task15/16 getrennt. Validierung: dieselben32 Starts, acht jeφ, beiσ0°,5°,10° und Updates0,50,100. Finaler Test: einmal64 neue Starts,16 jeφ, für Original und gewählten Kandidaten beiσ0°,5°,10°,15°. Innerhalb der jeweiligen Kohorte werden h, Seed, φ und dasselbe standardnormale z-Feld über alleσ und Modelle gepaart. SHA-256 dieser Eingaben steht in den JSON-Berichten.15° ist untrainierte Extrapolation.

## Audit, Auswahl und Budgets

Frischer Adam, LR10⁻⁴ konstant, Batch8, Clip1. Der vorhandene CUDA-Graph-Trainer aus Task16 wurde nur um die zusätzlichen Schritte und getrennten frühen/späten Lossmittel erweitert. Warmup/Capture werden vollständig auf Quellgewichte, Adam-Momente0 und Schritt0 zurückgesetzt. Drei zusätzliche Dry-Updates werden auf einem verworfenen Modell ausgeführt und zählen nicht zum Training.

Der Audit prüft Dateihashes, B-Variante, bitgleiche verrauschte Winkel über128 Schritte, den48-Schritt-σ0-Abgleich zur Archivimplementierung und gemeinsame C4-/Torusmaskengeometrie. Der **Loss bei128 allein** wird ausdrücklich rückpropagiert: h-Updateparameter erhalten Gradienten, die Winkelausgangszeile exakt keine. Ein Gradient bezüglich des anfänglichen h belegt den ununterbrochenen128er-Pfad. Der Dry-Run misst Peak-Speicher und Updatezeit. Vorab gesetzte Freigabeschwellen: <0,5s/Update und <9000MiB; tatsächlich ca.0,077s/Update und397,5MiB.

`criteria.json` wurde vor der Rechnung angelegt. Quelle0 ist verpflichtender Kandidat. Zulässig ist nur ein Checkpoint mit mindestens der0°-Erhaltung des Originals auf der festen Validierung. Rangfolge:5° durchgehend,10° durchgehend,5° frühe Formation,10° frühe Formation, frühere Updates. Kein Testwert geht in die Auswahl ein. Vorab definierter Sicherheitsstopp bei50: mehr als8/32 Verlust der0°-Erhaltung. Dieser trat nicht ein.

Der Pilot stoppt wie vorgesehen nach100 Updates. Die Validierung verbessert sich von21→27/32 bei5° und2→8/32 bei10°, ohne0°-Regression (jeweils32/32). Auswahl und Stopp wurden vor dem finalen Test in `pilot_decision.json` dokumentiert. Es gibt im Skript keine automatische200er-Fortsetzung. Die optionale zusätzliche Auswertung des alten Task16-Kandidaten wurde ausgelassen. Nach dem einmaligen neuen Test gilt vollständiger Stopp: keine weiteren Simulationen, Replikate, Dosen, Checkpointsuchen oder512er-/4096er-Tests.

## Dateien und Reproduktion

`best.pt`: gewählter100er-Kandidat. `last_100.pt`: Endgewichte. `state_100.pt`/`resume.pt`: Modell, vollständiger Adam-Zustand, vier verwendete RNG-Streams, Historie, Verluste und Datenhäufigkeiten. `initial.json` bescheinigt Quellgewichte und frischen Optimizer. `hashes.json`: Checkpointhashes; `manifest.sha256`: alle gelieferten Ein-/Ausgabedateien außer Caches und Manifest selbst. Die Prüfung des Manifests führt keine Simulation aus.

`history.tsv`: Trainings-/Auswahlverlauf; `validation.tsv`: alle32er-Ergebnisse jeσ undφ; `final_summary.tsv`: alle finalen aggregierten Ergebnisse; `test_organisms.tsv`: einzelne Formations-, Ausfall-, Erholungs- und Endwerte; `paired_outcomes.tsv`: gemeinsam erhaltene Starts und individuelle Gewinne/Verluste. Keine vollständigen16D-Zeitreihen, PCA oder Spektren. Genau eine kompakte Grafik: `paired_robustness.png`.

Auf Research-GPU, ausschließlich physische GPU1 UUID `GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4`, GTX TITAN X, PyTorch2.5.1+cu118, NumPy2.5.4. Serverpfad `/home/claus/projects/SymmetricMorpho/17_Long_Window_Frozen_Robustness`. Reproduktion in einer separaten, leeren Ergebniskopie mit den gelieferten Quellen:

```bash
export CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4
python -Bu experiment.py audit
python -Bu experiment.py train --end 100
# Pilot sichten und Auswahl festhalten; keine automatische Fortsetzung.
python -Bu experiment.py test
python report.py
python manifest.py
python manifest.py --check
```

`experiment.py test` verweigert eine automatische Wiederholung, sobald `final_test.json` existiert. Das CPU-Berichtsprogramm verwendet ausschließlich vorhandene Daten. Für exakte Float32-Reproduktion ist die ursprüngliche CUDA-/Bibliotheksumgebung erforderlich. Die bestehende Modellinitialisierung wird beim Laden vollständig durch die Quellgewichte überschrieben; keine zufällig initialisierten Gewichte werden trainiert.

`timing.json` und Ergebnisbericht enthalten Audit-, Dry-, Update-, Gesamtprozess- und finale Testzeiten. Gemessen wurden Prozess-/Update-Walltimes bei serieller GPU-Nutzung, keine reinen Profiler-Kernelzeiten. Der Vergleich betrifft ein Ausgangsnetz und einen Nachtrainingslauf bis128; er beweist keine allgemeine Replikationsrate oder Änderung eines langfristigen Attraktors.
