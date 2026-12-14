# Task15 · Frozen Polarity Noise

Ein kurzer, ausschließlich inferenzieller Robustheitstest des unveränderten Task11-B-Netzes aus Task14. `model.py`, `targets.py`, `source_B.pt` sind bytegleiche Kopien aus `14_Frozen_Polarity`. B gibt nach jedem Schritt exakt `next_theta = theta` zurück; sein zuvor berechneter Winkelvorschlag wird verworfen. h-Updates,16D-Zustand,MLP und Readout bleiben unverändert. Quellcheckpoint von Update3600: SHA-256 `afa6ca847aa3172accb286702cf064fb65705a44d59ebc550216ce28eea81fcf`. Herkunft, Dateihashes und archivierte Task14-Erfolgszahlen stehen in `provenance.json`. Ältere Aufgabenordner werden nicht verändert.

## Festes Protokoll

- Genau64 neue Organismen,16 je φ∈{0°,90°,180°,270°}; unabhängig zufällig permutierte Posenzuordnung.
- h: ursprüngliches unabhängiges Gaußrauschen mit SD0,05, zufälliger Seedort, Marker+2 in seinen ersten vier h-Kanälen.
- Winkel: θᵢ(0)=(φ+σθzᵢ) mod2π mit zᵢ iid N(0,1), einschließlich Seedzelle. Nur σθ=0°,5°,15°,30°; dies sind **Standardabweichungen**, keine Grenzen oder Gleichverteilungen.
- h-Felder, Seedorte, φ-Zuordnung und z-Feld werden einmal gezogen und über alle vier Stufen wiederverwendet. Eigene Generatoren: **h/Seed155740**, **Pose2155740**, **Winkel155742**. Die gemeinsamen Eingaben sind per SHA-256 in jeder Stufe dokumentiert; es wird nur σθ verändert.
- Genau256 Trajektorien bis t=128. Vier Stufen seriell, je ein64er-Batch, `torch.inference_mode`, unveränderte Variante B. Kein Training, keine Gradienten und kein CUDA-Graph-Setup.
- Ziele folgen ausschließlich aus φ und Seedposition. Keine Best-of-four-Erfolgswertung, keine zusätzlichen NCA-Eingaben. Alternative Posen werden separat als Fehldiagnose erfasst.
- Nach jedem Schritt bitgenauer Vergleich aller576 Winkel mit dem gestörten Anfangsfeld. Keine Winkeldynamik, Nachbarkopplung oder Regularisierung.

Der kompakte Audit prüft alle übernommenen Dateihashes, striktes Laden der B-Gewichte und Maskenrotation für vier Torusecken, vier Ausgangsposen und vier gemeinsame Vierteldrehungen. Der0°-Störtest ist der neue Basistest und wird mit den archivierten Task14-Quoten verglichen; alte Teststarts werden nicht erneut simuliert. Ungeplante Fehler schreiben `failure.json` und stoppen ohne automatische Wiederholung. Eine zusätzliche15s-Notbremse gilt innerhalb der gesamten vierstufigen Inferenzschleife.

Formation: erste exakte vorgeschriebene Pose bis48. Durchgehende Erhaltung: seit dieser allerersten Exaktheit kein späterer Fehlerpixel bis128. Endexaktheit, erste Formation/Abweichung, Endfehler Mittel/Maximum und Soft-IoU werden getrennt berichtet. Initiales R ist der Betrag des mittleren Zellphasors pro Organismus. Das Modell bleibt auch bei gestörten Winkeln stationär in θ; h darf sich entwickeln.

## Einmalige Reproduktion

Auf Research-GPU aus `/home/claus/projects/SymmetricMorpho/15_Frozen_Polarity_Noise`:

```bash
CUDA_VISIBLE_DEVICES=GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4 \
  /home/claus/projects/Morphogenesis/.venv/bin/python -Bu experiment.py > experiment.log 2>&1
```

Zugewiesene physische GPU1,GTX TITAN X, PyTorch2.5.1+cu118. Benötigt nur PyTorch und NumPy. Genaue Float32-Reproduktion setzt dieselbe CUDA-/Bibliotheksumgebung voraus. Das Skript schreibt selbst `audit.json`, `results.json`, `summary.tsv`, `organisms.tsv`, `timing.json`, `completion.json` und den knappen `ERGEBNISSE.md`-Bericht. Es erzeugt keine Abbildung und keine Zustands- oder Trajektorienarchive. Die Ergebnisdateien enthalten skalare Statistiken und Ereignisse der256 Organismen, keine h-/θ-Zeitreihen.

`timing.json` enthält die gemessene Audit- und Test-Walltime; CUDA wird vor den Zeitmarken synchronisiert. Prozessimport, Übertragung und Markdown-Bericht sind nicht Teil der Testzeit. Nach dem einmaligen Versuch gilt ausdrücklich Stopp: keine weiteren Stufen, Prüfketten, Trainings oder Langzeitsimulationen.
