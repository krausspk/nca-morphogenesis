# F-Pilot nach 1500 Updates je Variante

Die Prüfung vor dem Pilot bestätigte die bitgenaue A-Trajektorie und denselben Morphologie-Loss wie im Referenzmodell. Alle Varianten besitzen 5282 nominelle Parameter. Bei B/C haben die 65 Parameter der ungenutzten Winkel-Ausgangszeile exakt keinen Gradienten. Eager- und Graph-Training sowie eine Wiederaufnahme mit Optimizer und beiden Daten-RNGs waren bitgleich.

Der 50-Update-Smoke-Test benötigte 1,667 Sekunden, entsprechend 0,03334 Sekunden pro Update. Der belegte Peak betrug 316,77 MiB, der reservierte Peak 832 MiB. Die drei Piloten benötigten zusammen 138,92 Sekunden für 4500 Optimiererupdates, zuzüglich Validierung und Setup.

| Variante | Beste frühe Validierung | Update | Soft-IoU t=32…48 | Befund am Pilotende |
|---|---:|---:|---:|---|
| A dynamisch | 32/32 exakt t=32…48 | 900 | 0,99189 | Der Trainingszustand bei 1500 fiel auf IoU 0,3962 zurück. Der beste Checkpoint ist gesichert. |
| B fixiert null | 32/32 exakt t=32…48 | 1200 | 0,99902 | Auch bei 1500 sind 32/32 exakt. |
| C fixiert zufällig | 0/32 exakt | 1500 | 0,37204 | Verbesserung gegenüber 0,03172 am Anfang. Vollständige Figuren fehlen. |

Damit ist vollständige frühe F-Morphogenese mit θ=0 bereits im Pilot möglich. Die Formerhaltung nach dem frühen Supervisionsfenster wird separat geprüft.

Die normale GPU-Leistung und der Lernfortschritt rechtfertigen Phase 2 mit Fortsetzung der drei gespeicherten Pilotzustände bis 4000 und einem zweiten unabhängigen gepaarten Trainingsseed. C bleibt im vorgegebenen Vergleich, weil seine zufälligen festen lokalen Koordinatenrahmen eine schwerere Lernaufgabe erzeugen können. Die Entscheidung liegt in `phase1_decision.json`. Eine Fortsetzung bis 6000 oder ein J-Training wird dadurch nicht ausgelöst.
