# Räumliche Phasenorganisation und lokale Phasenstörung

Das Experiment verwendet ohne Training die archivierte Regel aus
`4_Orientation_Dynamics` und ihren Phase-B-Checkpoint. Die Kopie
`phase_b.pt` hat SHA-256
`9f1a45a1cd764ba993639db087adc08d2e87638f5cc95f50d4dec6bcbeb5844f`.
Es werden ausschließlich die Winkel bei einem einmaligen Eingriff
manipuliert. Danach evolvieren h und θ mit der unveränderten Regel.

## Kontrolle und Phasenkarten

256 unabhängige Seed-Starts mit gemeinsamem Winkel 0, Seed 55740,
werden bis Schritt 4.096 simuliert. Die 21 Zielzellen sind relativ
zum Seed definiert. Abstände sind der kürzeste Vierergraphabstand
auf dem 24×24-Torus, jeweils zur nächstgelegenen Zielzelle.
Die drei Auswertungsregionen sind J (Abstand 0), Rand (Abstand 1)
und ferner Hintergrund (Abstand ≥8).

Die Phasenreferenz ist die seed-relative Zelle mit dem größten
Abstand zum Ziel. Bei Gleichstand entscheidet der erste
Zeilenindex in zeilenweiser Ordnung. Über t=1.024–4.096 wird
`mean(exp(i(θ−θ_ref)))` pro Zelle berechnet. Sein Argument ist
φ und sein Betrag R. Die Abbildung maskiert φ bei R<0,5. Sie
verwendet vorab den ersten Kontrolllauf. Die regionalen Zahlen
mittlen die Metriken aus allen 256 Läufen. Nachbarpaare zählen
jede horizontale und vertikale Kante einmal, wobei beide Enden
zur jeweiligen Region gehören. Der Betrag des zirkulären Mittels
ihrer relativen Phase misst die zeitliche Bindung auch dann,
wenn die mittlere Phase von null abweicht.

Die kürzeste Winkeldifferenz pro Update entfaltet den Winkel
eindeutig, da der Betrag des Modellinkrements auf 0,2 rad
beschränkt ist. Gemessen werden die signierte mittlere
Geschwindigkeit, ihre zeitliche Streuung, die Nettozahl der
Umdrehungen und die entfaltete Spannweite. Die Karte unterscheidet
positive und negative Netto-Umläufe ab einem vollen Umlauf,
einen Zeitraum mit weniger als einem Umlauf Spannweite und
größere Auslenkungen mit weniger als einem Nettoumlauf.

## Gepaarte Eingriffe

Der vollständige Ankerzustand bei t=512 wird für jeden Start
abgelegt. Für die Intervention zählt ein Organismus, wenn
er spätestens bis zum Anker ein exaktes J gebildet und bis dahin
durchgehend gehalten hat. Die Kontrollauswertung bis 4.096
enthält sämtliche Starts. Der Eingriff simuliert bis t=2.560
(2.048 Updates nach dem Anker).

Pro Organismus werden zwei seed-relative 2×2-Gruppen je Lage
und zwei Winkelimpulse (+π/2 oder +π) getestet.

- Fern: alle Zellen mindestens acht Kanten vom J entfernt,
  nach größtem Mindestabstand geordnet, zwei disjunkte Gruppen.
- Am J: eine Gruppe berührt mit mindestens zwei ihrer Zellen
  den direkten Rand. Alle vier Zellen liegen außerhalb des J.
  Vorrang haben Gruppen mit mehr Randzellen. Die zwei Gruppen
  sind disjunkt.
- Zufälliger Hintergrund: zwei verschiedene Gruppenursprünge
  gleichverteilt je Organismus aus Kandidaten mit Mindestabstand
  vier. Zufallsgenerator NumPy PCG64, Seed 55741.

Die unveränderte Kontrolle wird über dasselbe Zeitfenster gepaart.
Für jede Auswahl wurde bitgenau geprüft, dass die SHAM-Operation
`(θ+0) mod 2π` den vollständigen Winkelzustand unverändert lässt.
Für die erste ferne Gruppe wurde die SHAM-Fortsetzung zusätzlich
ausgerollt und gegen Kontrolle winkel- und bildmetrisch bitgenau
geprüft. Innerhalb eines Startzustands teilen alle Bedingungen
dieselben 16D-Zustände und dieselbe Zielpose. Auch für die aktiven
Eingriffe bleibt die sichtbare Form im Moment des Eingriffs gleich.

### Rückkehrkriterium

Für jede Zeit wird der zirkuläre Unterschied zum gepaarten
Kontrollwinkel berechnet. Sein zirkuläres Mittel über den
fernen Hintergrund (Abstand zum J ≥8, zusätzlich Abstand zum
gestörten Patch ≥3) ist der gemeinsame Offset. Der absolute
Fehler des Patches ist der mittlere Betrag des Winkelunterschieds
in seinen vier Zellen. Der korrigierte Fehler verwendet den
Winkelunterschied nach Abzug des Offsets. Der Kantenfehler ist
die mittlere absolute Änderung der relativen Phase über die
Kanten, die den Patch mit seinem direkten Umfeld verbinden.

Relative Rückkehr verlangt korrigierten Patch- und Kantenfehler
je ≤0,10 rad in 64 aufeinanderfolgenden Schritten. Absolute
Rückkehr verwendet dieselbe Regel mit dem absoluten Patchfehler.
Gezählt wird der Anfang des ersten solchen Fensters. Separat
zählt die Erfüllung im letzten 64er-Fenster. Ein kohärenter
Endversatz zählt nur, wenn das relative Kriterium erfüllt ist,
das absolute verfehlt wird, der Offset im Betrag >0,10 rad
mit zirkulärer Zeitbindung ≥0,99 ist und auch der Hintergrund
nach Korrektur im letzten Fenster stabil ist (R ≥0,99 und
mittlerer Restfehler ≤0,10 rad zu jeder Zeit).
Die Frequenzdiagnostik vergleicht die signierten Winkelinkremente
mit den gepaarten Kontrollen. Die späte Abweichung ist der Betrag
nach zeitlicher Mittelung über die letzten 64 Schritte.

Exakt bedeutet null falsche Pixel, annähernd exakt bedeutet
höchstens zwei. Endexaktheit und durchgehende Exaktheit werden
getrennt gezählt. Alle Bedingungen speichern Fehler und Soft-IoU
zu jedem Schritt. Zwei Gruppenplatzierungen pro Organismus
ergeben gepoolte deskriptive Kurven mit 512 Fortsetzungen pro
Lage und Impuls.

## Reproduktion und Rohdaten

```sh
python experiment.py runs/main_v1 --capture
python diagnostics.py runs/main_v1
python plot_results.py runs/main_v1
```

Research-GPU, physische GPU 1, PyTorch 2.5.1+cu118 und 32 Starts
pro Batch. Die CUDA-Graph-Ausführung wird gegen Eager geprüft.
Alle Vollgitter-Winkelverläufe bleiben nur während der Auswertung
eines Batches im Speicher. Lokal gesichert werden:

- `config.json` und `results.json` für Einstellungen und Ergebnisse.
- `control.npz` für vollständige Fehlerkurven, Phasen-/Frequenzkarten
  und regionale Zahlen je Start.
- `anchors.npz` für h, θ und Seedposition aller 256 Anker.
- `relative_patches.npz` und `indices` in den Bedingungsdateien
  für die relativen und absoluten Indizes, nullbasiert und zeilenweise.
- `{far,rim,random}_{1,2}_{90,180}.npz` für alle Zeitreihen
  der Form- und Phasendiagnostik, die radialen Mittelwerte und je
  Bedingung das zellaufgelöste korrigierte Phasenfehlerfeld des
  ersten geeigneten Starts. Die Beispielkarte zeigt den Beginn
  des letzten ununterbrochenen Zeitabschnitts mit Fehler ≤0,10 rad
  je Zelle. Ein Abschnitt muss mindestens 64 Schritte umfassen.

`diagnostics.json` enthält ergänzend die RMS-Stärke der beiden
zentralen h-Gradienten im Patch bei Schritt 512 und die radiale
Fehlerdiagnostik. Radiale Werte mitteln pro Start zuerst über die
Zellen in einer Abstandsschale und dann über die vorhandenen Starts.
