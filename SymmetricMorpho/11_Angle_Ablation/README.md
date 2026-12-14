# Task 11 · Kontrollierte A/B/C-Ablation

Der Versuch beginnt mit F und setzt jede weitere Stufe erst nach Prüfung der vorherigen fort. Die Auswahl einzelner Checkpoints verwendet frühe Validierungsstarts. Teststarts dienen zur anschließenden Messung von Formation und Erhaltung.

Ausgeführt wurden sechs F-Trainings mit je 4000 Updates, insgesamt 24.000 reguläre Adam-Updates und 750,3 Sekunden reine Updatezeit. Alle sechs Modelle wurden mit 64 Starts bis 128 geprüft, vier davon mit denselben Zuständen bis 512 weiterverfolgt. Ausschließlich B mit Seed 1 erhielt den Test mit 128 neuen Starts bis 4096. Alle 128 bildeten das F und erhielten es durchgehend. Die Stufe bis 6000, optionales Langzeit-Finetuning und J wurden nach dokumentierter Entscheidung ausgelassen. Die drei Hauptabbildungen werden durch eine vierte Abbildung der räumlichen Karten ergänzt.

Der erfolgreiche Checkpoint ist `runs/F_B_r1/best_comparison.pt`, ausgewählt bei Update 3600. Er muss mit `SteerableNCA("B")` geladen werden, damit seine Winkel auch bei der Anwendung fest bleiben. Sein SHA-256 lautet `afa6ca847aa3172accb286702cf064fb65705a44d59ebc550216ce28eea81fcf`.

## Architektur und Initialzustände

`reference_model.py` und `targets.py` sind bytegleiche Kopien aus `8_F_Test`. `model.py` ergänzt ausschließlich die Variantenwahl im Konstruktor und diese Rückgaberegel am Ende von `step`.

```python
if self.variant in ("B","C"):
  next_theta = theta
return next_h, next_theta
```

A verwendet exakt das ursprüngliche Winkelupdate. B beginnt mit θ=0. C zieht einmal pro Trajektorie für jede Zelle θ iid uniform aus [0,2π). Die Nachbarschaftswahrnehmung verwendet in jedem Update das aktuelle Eingabefeld. Bei B/C ist es identisch zum anfänglichen Feld. Der h-Updatecode, die vier direkten Torusnachbarn, die Begrenzung auf (−4,4), die 16 h-Kanäle, MLP 64→64→17 und der lineare 16→1-Readout bleiben die Referenzgleichungen.

Alle Varianten besitzen 5282 nominelle Parameter. Für A sind alle funktionell trainierbar. Bei B/C beeinflussen die 64 Gewichte und der Bias der Winkel-Ausgangszeile den Verlauf nicht und erhalten exakt null Gradienten. Ihre funktionell trainierbare Parameterzahl beträgt 5217. Der Rest des Netzwerks erhält weiterhin Morphologiegradienten.

Jeder Start verwendet Gaußrauschen σ=0,05 in h, den ursprünglichen Seedmarker und einen zufälligen Seedort. Initialgewichte sind je Replikat für A/B/C identisch. Eigene Generatoren für h/Seed und C-Winkel garantieren gleiche h-Felder und Seedpositionen über die Varianten hinweg. Das NCA erhält weder Zielmasken noch Seedkoordinaten als Eingaben. Der h-RNG wird durch das C-Winkelfeld nicht weitergeschaltet.

## Training, Validierung und Wiederaufnahme

Morphologie-Loss ist direkt `targets.loss` aus der Referenz, mit Vordergrundgewicht 4 und Supervision bei t=32, 36, 40, 44 und 48. Adam verwendet Lernrate 0,001, Batch 8 und Gradientennormbegrenzung 1. Alle Varianten laufen auf derselben zugewiesenen GPU in sequentiellen Trainingsprozessen. Die CUDA-Graph-Schleife enthält ausschließlich den deterministischen Trainingsschritt. Neue Zustände werden vor jedem Schritt in feste Eingabepuffer kopiert.

Aufwärm- und Capture-Updates werden vollständig zurückgesetzt und zählen nicht zum regulären Budget. Beim Reset werden Gewichte und Adam-Zustände in den bestehenden Puffern wiederhergestellt. Der graphfreie Prüflauf verwendet dieselbe Adam-Einstellung `capturable=True` auf CUDA, sodass er dieselben Rechenoperationen wie der Capture-Lauf ausführt.

Trainingsseeds sind 115720 und 115721. Die h-/Seed-Generatoren verwenden jeweils Seed+1.000.000, die C-Winkel Seed+2.000.000. Die Pilotvalidierung nutzt 115731 mit 32 Starts alle 300 Updates, die Vergleichsvalidierung 115730 mit 64 Starts alle 400 Updates. Beide erzeugen C-Felder unabhängig vom Trainingsstream. Das Auswahlkriterium maximiert zuerst den Anteil durchgehend exakter Zielpose von t=32 bis 48 und danach den mittleren Soft-IoU desselben Fensters.

`resume.pt` und `state_<Update>.pt` enthalten Gewichte, Adam-Momente und Schrittzähler, beide Generatorzustände, CPU-/CUDA-/NumPy-/Python-RNG-Zustände, Updatezähler, Historie und gemessene Trainingszeit. `state_1500.pt` bleibt beim Fortsetzen erhalten. Unterbrechungen werden ab der letzten gesicherten Validierung fortgesetzt. Dieselben nachfolgenden Daten werden neu gezogen. Ein Wiederstart aus zufälligen Gewichten erfolgt ausschließlich bei einem neuen Replikat.

NumPy-RNG-Zustände sind als primitive Werte gespeichert, damit die Checkpointdateien zwischen NumPy 1 und 2 lesbar bleiben. Bitgleiche Trainingsreproduktion bezieht sich auf die geprüfte CUDA-Umgebung mit PyTorch 2.5.1+cu118. Aggregierte Gleitkommametriken werden bei der archivierten Prüfung mit absoluter Toleranz 10⁻⁶ über Bibliotheksversionen verglichen. Ganzzahlige Formereignisse und feste Winkel werden exakt geprüft. Am Wechsel von der Pilot- zur Vergleichsvalidierung wurden die Loss-Metadaten bei Update 1500 aus dem gesicherten realen Trainingsschritt übernommen. `transition_logging.json` dokumentiert diese Metadatenkorrektur.

## Stufen und Entscheidungskriterien

1. `audit.py` prüft Gleichheit der A-Trajektorie und des Loss zur Referenz, statische Winkel und Gradienten bei B/C, Datenpaarung, Uniformität von C, Graph-/Eager-Gleichheit und Wiederaufnahme. Der separate 50-Update-Smoke-Test misst Updatezeit und GPU-Peak. Über 0,2 Sekunden pro Update sperrt das Skript größere Trainings bis zur Prüfung.
2. `pilot.py` führt ausschließlich die drei F-Varianten mit Seed 1 bis 1500 Updates aus und stoppt. Die schriftliche Bewertung liegt in `PHASE1.md`.
3. Erst die ausgewertete `phase1_decision.json` erlaubt `comparison.py --end 4000`. Das setzt die Piloten fort und ergänzt maximal einen zweiten gepaarten Seed. Die Stufe endet bei 4000.
4. Weitere 2000 Updates werden ausschließlich bei dokumentierter `phase2_decision.json` freigeschaltet. Sie müssen dann für beide Seeds aller Varianten dasselbe Zusatzbudget verwenden. Die Entscheidung berücksichtigt noch sinkenden Loss, annähernd vollständige Formen und die bereits erreichte Antwort auf die B-Machbarkeitsfrage.
5. `test_stage.py` führt jeweils nur den explizit angegebenen Testhorizont aus. Jede Zwischenstufe wird vor der nächsten gesichtet. Alle Modelle erhalten 64 frische Starts bis 128 (Seed 115740). Mindestens eine exakte Formation oder eine Endform mit ≤3 Pixelfehlern und Soft-IoU ≥0,9 erlaubt die Fortsetzung derselben Zustände bis 512. Mindestens 32/64 bis t=48 exakt gebildete und seither durchgehend exakte Starts bis 512 erlauben den Langzeittest mit 128 neuen Starts bis 4096 (Seed 115741). Schlechte Modelle erhalten diesen Langzeittest nicht.
6. `dynamics.py` charakterisiert vier gepaarte Beispielstarts je ausgewähltem Netzwerk im Fenster 256…512. Erfolgreiche Langzeitkandidaten erhalten zusätzlich das Fenster 1024…4096. C verwendet auch dort frische Uniformfelder (h-Seed 115744, Winkel-Seed +2.000.000). Die Zahl durchgehend exakter Beispiele wird pro Netzwerk angegeben. Eine volle Gittertrajektorie wird nur für jeweils ein Beispiel gespeichert, im langen Fenster mit Zeitstride 16. Die Statistik selbst verwendet jeden Update im Fenster.
7. Der optionale J-Vergleich und optionales Langzeittraining benötigen nach dem F-Vergleich eine weitere dokumentierte Entscheidung. Sie werden durch die Skripte nicht automatisch gestartet.

Erfolgreiche Bildung bedeutet mindestens eine exakte Form bis t=48. Durchgehende Erhaltung zählt nur Starts, die seit ihrer ersten exakten Formation bis zum betrachteten Horizont kein Fehlerpixel hatten. Die Rohdaten enthalten auch verspätete Formation, Ausfallzeit, Erholung, Endexaktheit, Fehlpixel und Soft-IoU jedes Schritts. Bedingte Erhaltungskurven beziehen sich auf die Starts mit Formation bis t=48. Der Nenner wird in den Ergebnissen explizit angegeben.

## Dynamische Messgrößen

Regionen verwenden die seed-relative Manhattan-Torusdistanz zur F-Maske. Figur und direkter Rand haben 20 bzw. 39 Zellen. Umgebung ist Abstand 2–7, Ferne Abstand ≥8. Die frühen Validierungslogs fassen Umgebung und Ferne als Hintergrund zusammen.

Gemessen werden zirkuläre Winkelinkremente, RMS, Mittelbetrag, signierte Geschwindigkeit, entfaltete Exkursion und räumliche Winkelverteilung. B/C müssen in allen Messungen exakt null Inkremente haben. θ=0 und ein räumlich gestreutes festes θ-Feld sind dabei verschiedene Zustandsverteilungen.

h-Messungen umfassen zeitliche RMS über 16 Kanäle, RMS der Schrittänderung, Logitmittel und -streuung, Readout-Sättigung (p<0,01 oder p>0,99), h-Sättigung (|h|>3,8), zentrale Viernachbargradienten, lokale 16D-PCA und Participation Ratio. Hann-Spektren und lineare Autokorrelationen der h-Kanäle werden nach linearer Detrendierung ausgewertet. Signale mit RMS unter 10⁻⁵ sind für die Spektralanalyse als nahezu konstant markiert. Frequenzpeaks erfordern mindestens vier FFT-Bins und mindestens 15 % der Leistung im Peakband. Die 9216D-PCA untersucht die zeitliche Bewegung des gesamten h-Gitters für ein Beispiel.

Die Abbildung zeigt die normierte Autokovarianz nur bis maximal einem Viertel der jeweiligen Fensterlänge, um die sehr unsicheren Randwerte großer Lags zu vermeiden. Die Rohdateien enthalten alle berechneten Lags. Für die gemeinsame Darstellung sind die ersten drei Zeit-PC-Scores jedes Modells auf ihre gemeinsame RMS normiert. Jede Kurve hat ihre eigene PCA-Basis. Physikalische h-Amplituden sind separat angegeben.

B mit θ=0 ist als Gesamtverfahren nicht C4-äquivariant. A besitzt die ursprüngliche Äquivarianz bei gemeinsamer Transformation von Gitter und θ. C kann mit dem zufälligen Feld mittransformiert werden, behält aber dessen lokale Orientierungsrahmen. Getestet wird für alle Varianten dieselbe F-Zielpose relativ zum Seed.

## Ausführung

Aus diesem Ordner mit CUDA-PyTorch, NumPy und Matplotlib ausführen. Auf Research-GPU wurde ausschließlich die für Claus vorgesehene GPU 1 verwendet. Nach jeder Stufe ist ihre Bewertung erforderlich.

```text
python -Bu audit.py
python -Bu pilot.py
# Phase 1 sichten und phase1_decision.json erstellen
python -Bu comparison.py --end 4000
# Validierung sichten, Trainingsende festlegen
python -Bu test_stage.py --end 128
# Test128 sichten
python -Bu test_stage.py --end 512
# Test512 sichten
python -Bu test_stage.py --end 4096
python -Bu dynamics.py runs/F_B_r1
python -Bu dynamics.py runs/F_B_r1 --start 1024 --end 4096
python -B report.py
python -B verify_results.py
```

Konfigurationen, RNG-Stände und Gewichte liegen unter `runs/F_<A|B|C>_r<1|2>`. `history.json` enthält jedes Validierungsereignis samt Loss, Zeit und GPU-RAM. `best_pilot.pt` und `best_comparison.pt` sind getrennte Auswahlstufen. Checkpoint-SHA-256 stehen in `hashes.json` und im jeweiligen Testbericht. `test_<Horizont>.npz` speichert kompakte Messkurven, finale h-/θ-Zustände für die Fortsetzung und zwei Bildbeispiele. Die Endmarkierung `completion.json` benennt die ausgeführten Budgets und die übersprungenen optionalen Stufen.
