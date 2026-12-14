# Task41: Dynamik untrainierter zellulärer Medien

## Beobachtungen

Alle 256 primären untrainierten Verläufe (16 Gewichtsinitialisierungen × vier gemeinsame Felder × vier Bedingungen), 16 trainierten Referenzverläufe und 16 zusätzlichen R1-Anfangsgewichtsverläufe wurden bis t=4096 in float64 ausgewertet. Es gab keine Optimierung.

| Bedingung | Stationäre untrainierte Verläufe /64 | Modelle mit 4/4 stationären Feldern /16 | Trainierte Felder stationär /4 | Exaktes F irgendwann, untrainiert /64 |
|---|---:|---:|---:|---:|
| A: σ=.05, ohne Organizer | 0 | 0 | 4 | 0 |
| B: σ=.05, mit Organizer | 0 | 0 | 4 | 0 |
| C: σ=.5, ohne Organizer | 0 | 0 | 3 | 0 |
| D: σ=2, ohne Organizer | 0 | 0 | 4 | 0 |

Stationarität bedeutet ausschließlich: alle 32 letzten ausgehenden Updates mit Komponenten-RMS ≤1e−10 und maximaler Komponente ≤1e−8. Die F-Zählung verlangt die vollständige 576-Pixel-Zielmaske am gemeinsamen festen Bezugspunkt; sie ist keine Suche nach beliebigen F-Fragmenten.

Die vier trainierten Felder erreichen die exakte F-Maske je Bedingung in [0, 4, 0, 0] Fällen. Die separate historische R1-Initialisierung hat Stationaritätszahlen [0, 0, 0, 0] und F-Trefferzahlen [0, 0, 0, 0].

Endaktivität: Median der zunächst über vier Felder gemittelten Modellwerte, A–D: [0.0007070766697716841, 0.0006961601753067401, 0.0007280118300824453, 0.0007322532416285759].
Endheterogenität: entsprechende Mediane A–D: [0.15437720592519316, 0.15521065720260263, 0.16378189973524204, 0.16267484219114303].

Ausgewählte Beispiele (regelgebunden, keine Kohortenauswahl): [{"model": 16, "id": "m16", "kind": "trained", "field": 0, "role": "trained", "B_all4_stationary": true}, {"model": 1, "id": "m01", "kind": "untrained", "field": 3, "role": "typical", "B_all4_stationary": false}].

## Interpretation und Grenzen

Die Kontrolle untersucht, welche Relaxation, räumliche Heterogenität und Organizerantwort die ursprüngliche Architektur mit zufälligen Gewichten zulässt. Ein Organizer-Effekt ist zunächst eine Zustandsdifferenz und wird nicht automatisch als Morphogenese gewertet. Die zufälligen Originalreadouts haben keine mit dem trainierten Readout gleichwertige semantische Bedeutung. Hauptaussagen beruhen deshalb auf Aktivität, Varianz und gepaarten Zustandsdistanzen.

Nur die 16 unabhängigen Gewichteseeds bilden die primäre Modellkohorte. Vier Felder je Modell werden zuerst innerhalb dieses Modells gemittelt. Die trainierte Referenz und die historische R1-Initialisierung sind jeweils ein einzelnes Modell; ihre vier Felder sind keine vier unabhängigen Modelle. Kein p-Wert oder allgemeiner kausaler Trainingseffekt wird aus diesem Vergleich abgeleitet. Numerische Stationarität beweist keine lokale Stabilität; nichtstationäre Verläufe beweisen weder Chaos noch einen Grenzzyklus. Die Aussagen sind auf 4096 Updates begrenzt.

## Ressourcen und Prüfung

Physische GPU 1, NVIDIA GeForce GTX TITAN X, Torch 2.5.1+cu118. Privater Datenmount: /data/claus/private/SymmetricMorpho/41_Dynamics_of_Untrained_Cellular_Media. Hauptlauf 287.4 Sekunden einschließlich Speicherung; maximal belegter CUDA-Speicher 0.524 GiB. Freier Platz vor Start: 1373.0 GiB. Persistente Sitzung task41; experiment.log und progress.json dokumentieren den Verlauf.

verification.json prüft unabhängig Originalinitialisierung, Feldpaarung, alle gespeicherten Schnappschuss-Messgrößen, Originalreadouts, alle letzten 32 Aktivitätsschritte und Endfeld-Abstände. Eine unabhängig formulierte NumPy-Regel kontrolliert die Originalupdates an gespeicherten Feldern. Ein-Schritt-Vergleiche zwischen vmap und direktem Originalaufruf waren vor Beginn für alle 18 Modelle bitgleich. Keine frühere Aufgabe wurde verändert.

Die PDF-Vorgabe untersagt standardmäßig automatische Manuskriptintegration. Der ausdrückliche Nutzerauftrag verlangt hier die Umsetzung im Supplemental; daher werden nur dort Methoden und die nächste Supplemental Figure ergänzt.

## Räumliche Kohärenz und Reproduzierbarkeit

Die vollständige Tabelle per_model_condition.csv enthält Aktivität, Varianz, Nachbardifferenzen, Nachbarkorrelationen und Endfeld-Abstände für jedes der 18 Modelle und jede Bedingung. Alle Korrelationen der trainierten homogenen A-Endfelder sind wegen Varianz unter 1e−24 als undefiniert markiert.

| Bedingung | Untrainierte Median-Nachbarkorrelation x/y (Modellmittel) | Untrainierter Median des mittleren Endfeld-Abstands | Trainierter mittlerer Endfeld-Abstand |
|---|---|---:|---:|
| A | -0.3712 / -0.4075 | 0.555829 | 4.53776e-16 |
| B | -0.371 / -0.4085 | 0.548012 | 3.65114e-16 |
| C | -0.3805 / -0.4057 | 0.573206 | 3.96685 |
| D | -0.3875 / -0.4075 | 0.566869 | 2.22268 |
