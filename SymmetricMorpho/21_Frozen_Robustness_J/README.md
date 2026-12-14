# Task21: Frozen-Polarity-Morphogenese des J

Abgeschlossen: Beide frischen Läufe erhielten je 4000 Updates. Die vor dem Test ausgewählten Checkpoints liegen bei R1/2000 und R2/3000. Auf jeweils 64 Teststarts (16 pro Orientierung) bleibt das J nach Formation bis t=48 durchgehend bis t=256 korrekt: bei σ=0°/5° jeweils **64/64**, bei 10° jeweils **63/64**, bei 15° **40/64 (R1)** bzw. **48/64 (R2)**. Die Winkel bleiben bitgenau eingefroren. Damit ist J in diesen beiden kontrollierten Versuchen mindestens ähnlich stabil wie F. Vollständiger Vergleich, einzelne Spätausfälle und Grenzen: [ERGEBNISSE.md](ERGEBNISSE.md).

Analogie zu Task20: zwei vollständige Neutrainingsläufe R1/R2, unveränderte Architektur und Trainingsregeln, diesmal die ursprüngliche21-Zellen-J-Zielmaske. Vier vorgegebene Orientierungen, statische räumliche Winkelunordnung und unabhängiger Kurztest bis256. Es werden keine gelernten F-Gewichte in die J-Modelle geladen. Ergebnisse: `ERGEBNISSE.md`.

## Kontrollierte Änderung von F zu J

Die Originalmaske aus `10_Angular_Regularization/j_targets.py` lautet:

```text
11111111
00000010
00000010
00000010
00000010
10000010
10000010
01111100
```

Der obere Balken hat acht Zellen. `targets.py` ist die Task20-Datei mit ausschließlich ausgetauschtem `GLYPH`; Maskenkonstruktion, seedrelative Offsets−4 und Rotation bleiben unverändert. Alle576 Seedorte, vier Posen und gemeinsame Vierteldrehungen werden einschließlich Torusrand auditiert; jede Maske hat21 Zellen. `model.py`, `archived_b.py`, `engine.py`, `protocol.py` sind byteidentische Task20-Kopien. Quellpfade, ursprüngliche und neue Hashes stehen in `provenance.json`. Alte Aufgabenordner bleiben unverändert.

Für einen kontrollierten F/J-Vergleich verwenden beide Versuche dieselben vorab festgelegten Initialisierungs- und Daten-Seeds. Die J-Netze entstehen dennoch vollständig durch den originalen Konstruktor mit frischem Adam; keine gelernten F- oder J-Gewichte werden übernommen. Innerhalb von J sind R1/R2 unabhängige Initialisierungen und Datenstreams; über die Buchstaben hinweg sind die entsprechenden Replikate bewusst gepaart. `reference_F_Task20.json` enthält nur archivierte F-Ergebnisse auf denselben Testfeldern, keinen als J-Kontrolle missinterpretierten F-Checkpoint.

## Unverändertes Modell und Protokoll

`SteerableNCA('B')`:24×24-Torus, vier orthogonale Nachbarn,16D-h,64–64–17-MLP, ursprünglicher begrenzter h-Update und linearer Readout. Nach jedem Schritt exakt `next_theta=theta`. Der unbenutzte Winkelausgang hat exakt null Gradienten. Keine Winkelupdates, lokale Angleichung, neuen Eingabekanäle, Koordinaten-/φ-Einspeisung oder Winkel-/h-Zusatzverluste.

h-Rauschen SD0,05, zufälliger Seedort, Marker+2 in den ersten vier h-Kanälen. Pro8er-Batch zwei zufällig permutierte Beispiele jeφ∈{0°,90°,180°,270°}. Einmaligθᵢ=(φ+σzᵢ) mod2π, zᵢ iid N(0,1), einschließlich Seed; danach starr. σ ist eine Standardabweichung, keine Grenze. Mischung25%0°,50%5°,25%10° während des gesamten Trainings.15° nur im Test.

Frischer Adam je Lauf, LR0,001 konstant, Batch8, Clip1. Originaler Softplus/BCE-Morphologie-Loss mit Vordergrundgewicht4, ausschließlich vorgeschriebene J-Pose:

```text
E={32,36,40,44,48}; L={64,80,96,112,128}
Loss=0.5*mean_E(MorphologieLoss)+0.5*mean_L(MorphologieLoss)
```

Beide Gruppen separat gemittelt, volles BPTT bis128 von Beginn an. Kein Detach, Teacher Forcing, Zeitcurriculum oder Best-of-four-Loss. Warmup/Capture setzt eigene Initialgewichte und Adam-Schritt/Momente vollständig zurück. Drei Dry-Updates auf einer verworfenen R1-Kopie; keine dritte Initialisierung. Grenzen analog Task20:0,25s/Update und2048MiB allocated Peak. Nicht-finite Werte führen zu Stopp ohne Reparatur.

## Seeds, Budgets und Auswahl vor dem Test

| Zweck | Gewichte | h/Seedort | Pose | z | Mischung |
|---|---:|---:|---:|---:|---:|
|R1|205700|205720|2205720|205722|205723|
|R2|206700|206720|2206720|206722|206723|
|Audit/Dry|205700|205710|2205710|205712|205713|
|Feste Validierung|—|205730|2205730|205732|nicht verwendet|
|Finaler Test|—|205740|2205740|205742|nicht verwendet|

Je Lauf zunächst2000 Updates, Validierung bei0/500/1000/1500/2000 auf denselben32 Starts (acht jeφ) bei0°/5°/10° bis128. Eine Fortsetzung bis4000 nur wenn beim selben Checkpoint≤2000 mindestens8/32 bei0° und1/32 bei5° bis48 exakt gebildet sind. Das ist ein Ressourcen-Gate, keine wissenschaftliche Erfolgsschwelle. Nur einmalige Fortsetzung aus dem2000er-Endzustand mit Adam und vollständigen RNG-Zuständen; keine neuen Seeds, Wiederholungen oder weiteren Arme.

Zieltauglich:0°32/32 durchgehend bis128. Auswahl darunter:10°-Erhaltung,5°-Erhaltung,10°-Formation≤48,5°-Formation≤48, frühere Updates, R1 vor R2. Falls keiner zieltauglich ist, deklarierter Fallback nach0°-Erhaltung,0°-Formation,10°-/5°-Erhaltung und früherem Update. `criteria.json` steht vor der Optimierung; `stage_decisions.json` vor Fortsetzung und `selection.json` vor dem finalen Test.

Final einmal64 neue J-Teststarts je0°/5°/10°/15°,16 jeφ, für beide ausgewählten J-Netze auf identischen h-/Seed-/φ-/z-Feldern bis256. Diese sind von J-Training und J-Validierung getrennt; dieselben Felder wurden in Task20 für F verwendet. Hashgleichheit der Eingaben wird ausdrücklich geprüft, bevor F/J-Zahlen als gepaarter Vergleich ausgegeben werden. Es wird kein F-Netz gegen die J-Maske bewertet und kein Testwert zur J-Checkpointwahl verwendet.

Erfolg: erste exakte vorgegebene Pose≤48 und danach null Fehlerpixel in **jedem** Schritt bis128 bzw.256. Die128er-Statistik ist ein Präfix derselben256er-Trajektorie. Quoten über alle64 Starts; bedingte Erhaltung nennt den frühen Nenner. Erstverlust, Erholung, Endexaktheit, Fehlpixel und Soft-IoU bleiben getrennt. Alle576 Winkel werden nach jedem Inferenzschritt bitgenau geprüft. Kein512er-/4096er-Test und keine nachträgliche Checkpointwahl.

## Dateien und Reproduktion

`runs/R1/`, `runs/R2/` enthalten frische `init.pt`, `best.pt`, vollständige500er-Zustände mit Adam, expliziten Daten-RNGs und globalen CPU-/CUDA-/Python-/portablen NumPy-Zuständen, Historie und Hashes. `final_summary.tsv` und `test_organisms.tsv`: alle J-Kennzahlen jeσ/φ bzw. Start. `paired_F_J.tsv`: gepaarte Gewinne/Verluste gegenüber dem entsprechenden F-Replikat. `late_losses.tsv`: Verluste nach128. Genau eine Vergleichsgrafik; keine Vollgitter-/16D-/Spektralanalyse.

Research-GPU, ausschließlich physische GPU1 UUID `GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4`, GTX TITAN X, PyTorch2.5.1+cu118, NumPy2.5.4. Serverpfad `/home/claus/projects/SymmetricMorpho/21_Frozen_Robustness_J`. Alles seriell in persistenten tmux-Prozessen. In einer separaten leeren Ergebniskopie:

```bash
export CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4
python -Bu experiment.py audit
python -Bu experiment.py stage1
# Ressourcen-Gates prüfen:
python -Bu experiment.py stage2
# Auswahl beider Läufe ist nun fixiert:
python -Bu experiment.py test
python report.py
python manifest.py
python manifest.py --check
```

Keine gelernten F-Gewichte werden gelesen. Fortsetzung lädt ausschließlich den jeweiligen eigenen J-Laufzustand und prüft Modell, Adam und RNGs bitgenau. `failure.json` sperrt weitere automatische Reparaturen; ein vorhandener Finaltest wird nicht wiederholt. Nach beiden vorgeschriebenen Budgets und einem Finaltest vollständig stoppen. Tatsächliche Updates, Walltime und Speicher stehen in Bericht/JSON; keine reinen Kernelzeiten behauptet.
