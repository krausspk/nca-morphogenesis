# Task 14: vier F-Posen bei exakt eingefrorenen Winkeln

**Ohne Nachtraining bestanden 64/64 neue Starts den vollständigen Test bis t=128**, jeweils16/16 je φ. Alle64 bildeten die vorgeschriebene seed-relative F-Pose bis t=48 und blieben seit ihrer ersten exakten Formation in jedem Schritt pixelgenau korrekt. Die Stoppregel ≥60/64 ist erfüllt. Es wurden kein Training, kein 4096er-Test und keine weiteren Analyseprogramme gestartet.

| φ | Formation ≤48 | Durchgehend bis128 | Exakt bei128 | Endfehler max | Soft-IoU Ende |
|---|---|---|---|---|---|
| 0° | 16/16 | 16/16 | 16/16 | 0 | 0.99984279 |
| 90° | 16/16 | 16/16 | 16/16 | 0 | 0.99984271 |
| 180° | 16/16 | 16/16 | 16/16 | 0 | 0.99984273 |
| 270° | 16/16 | 16/16 | 16/16 | 0 | 0.99984290 |

Median der ersten exakten Formation: t=28; keine spätere Abweichung oder Erholung nötig. Falsche exakte Orientierung zu irgendeinem Zeitpunkt: 0/64. Die Prüfung nutzt ausschließlich die vorgeschriebene Pose; die vier Alternativmasken dienen nur der Diagnose.

## Audit und eingefrorene Winkel

Quellhash und striktes state_dict-Laden bestanden. Modellcode ist byteidentisch zu Task11; ausdrücklich Variante B. Bei θ=0 stimmen die 48-Schritt-h-/Logit-Trajektorien bitgenau mit der separat importierten archivierten B-Implementierung überein. Alle576 Seedorte, alle vier Ausgangsposen und alle vier gemeinsamen Vierteldrehungen der Zielmasken wurden einschließlich Torusrand exakt geprüft. Für vier konkrete Anfangszustände wurde die gemeinsame Transformation von h-Gitter, Seed, θ und Ziel über48 Schritte geprüft. Die zufälligen Teststarts sind davon getrennt; bloßes Ändern von φ bei gleichem Rauschen wäre kein punktweise gedrehter Anfangszustand.

| Drehung | Maximaler h-Absolutfehler | Maximaler Logit-Absolutfehler |
|---|---|---|
| 0° | 0 | 0 |
| 90° | 5.96e-06 | 7.15e-06 |
| 180° | 1.28e-05 | 1.19e-05 |
| 270° | 1.55e-06 | 3.81e-06 |

In sämtlichen64 Tests wurden alle576 Winkel nach jedem der128 Schritte bitgenau mit ihrem anfänglichen φ verglichen. Maximale Winkeländerung: **exakt0**. Es wird keine Winkelrauschkomponente hinzugefügt. Die unveränderte B-Implementierung gibt `next_theta = theta` zurück; der im Originalcode zuvor berechnete Winkelvorschlag wird verworfen und nie auf den Zustand angewendet.

## Kompakte16D-Schrittdynamik

Vier vorab deterministisch gewählte Beispiele, eines je φ. RMS über sämtliche16 Kanäle, die Zellen der vorgeschriebenen F-Maske (20) bzw. ihres direkten Außenrands (39) und alle Schritte des angegebenen Fensters. Die Normierung erfolgt pro Kanal. Keine Vollgitter-Zustandszeitreihe gespeichert.

| Fenster | φ | Organismus | RMS Δh: F | RMS Δh: Rand |
|---|---|---|---|---|
| 1..48 | 0 | 1 | 0.192533 | 0.124974 |
| 1..48 | 90 | 2 | 0.192514 | 0.124905 |
| 1..48 | 180 | 13 | 0.194849 | 0.125808 |
| 1..48 | 270 | 0 | 0.19163 | 0.124632 |
| 49..128 | 0 | 1 | 0.00871017 | 0.00680346 |
| 49..128 | 90 | 2 | 0.00842172 | 0.0071873 |
| 49..128 | 180 | 13 | 0.00944401 | 0.00724703 |
| 49..128 | 270 | 0 | 0.00948359 | 0.00725331 |

Die Winkel sind vollständig stationär; h entwickelt die Form weiter und besitzt auch nach der Bildung eine kleine Schrittbewegung. Pixelgenaue Formerhaltung verlangt hier keine vollständig stationären16D-Zellzustände.

## Seeds, Zeit und Grenzen

Auditseed 145710; neuer h-/Seedort-Teststream 145740; separater Posestream 2145740. Genau16 Starts je φ, unabhängig zufällig permutierte Zuordnung; h-Rauschen σ=0,05 und Seedmarker +2 in den ersten vier Kanälen. Alle Anfangszustände entstehen unabhängig auf der GPU, die Beispiele sind keine nachträglich ausgewählten Bestfälle. Quellmodell: Task11-B, Update3600, SHA-256 `afa6ca847aa3172accb286702cf064fb65705a44d59ebc550216ce28eea81fcf`.

Research-GPU, physische GPU1 (GTX TITAN X), seriell, 2.5.1+cu118. Audit: **0.456s**, 64er-Test bis128: **0.285s** synchronisierte Prozess-Walltime. Training: **0s /0 Updates**. Eager-Inferenz ohne CUDA-Graph-Setup. Python-Prozessstart, SSH, Übertragung und CPU-Berichterstellung sind darin nicht enthalten; die beim Audit anfallende CUDA-Initialisierung ist enthalten. Alle zusätzlichen Stufen gemäß Stoppregel ausgelassen.

Damit ist die zentrale Machbarkeit dieses einfachen Basismodells auf den geprüften64 Starts demonstriert: zufälliger Seed bestimmt die Position, gemeinsame feste Polarität die Orientierung, h-Dynamik die Form. Die gemeinsame C4-Äquivarianz betrifft die gleichzeitige Drehung des Gitters **und** Winkelfelds. Ein Verfahren, das θ auch beim Drehen des Gitters stets auf0 belässt, erfüllt diese Aussage nicht.

Der Test belegt keine Erhaltung der neuen vierpoligen Startverteilung bis4096, keine allgemeine Stabilitätsgarantie und keine Entbehrlichkeit lokaler Winkelumorientierung bei Regeneration. Das ist ein bereits trainiertes B-Netz, kein neuer Trainingserfolg. Ein separater Langzeittest wäre eine spätere, ausdrücklich freizugebende Aufgabe.

![Vier eingefrorene Posen](four_frozen_poses.png)
