# Task23: Frühe Ortsinformation und Hintergrunddekodierung

**Ja: Bereits bei t=16 ist Ortsinformation mit einer eigens dafür trainierten Probe auslesbar.** Der Testfehler fällt gegenüber dem alten rückwärts angewandten MLP stark. Ein kleiner Vorteil gegenüber der Nullbaseline ist bereits bei t=8 sichtbar, dem frühesten hier getesteten Zeitpunkt. Auch ausschließlich auf Hintergrundzellen trainierte Probes dekodieren Positionen außerhalb des F. Die Rekonstruktion bleibt räumlich ungleichmäßig und deutlich von einer exakten Karte entfernt.

## 1. Zeitliche Dekodierbarkeit

Alle Distanzwerte in Zellabständen, Mittel ± Stichproben-SD über 16 Testorganismen. Zuerst werden die 169 Zellen pro Organismus zusammengefasst. Die Testorganismen entsprechen exakt Task22 und wurden dort bereits ausgewertet; sie sind von Probe-Train/Validation getrennt, aber keine neue externe Testpopulation.

| σ | t | Nullbaseline | Ridge | MLP | MLP R² u/v |
|---|---|---|---|---|---|
| 0 | 8 | 4.961 ± 0.000 | 4.857 ± 0.011 | 4.718 ± 0.022 | 0.023 / 0.025 |
| 0 | 16 | 4.961 ± 0.000 | 4.602 ± 0.020 | 3.960 ± 0.079 | 0.149 / 0.211 |
| 0 | 24 | 4.961 ± 0.000 | 4.146 ± 0.029 | 3.270 ± 0.043 | 0.316 / 0.435 |
| 0 | 32 | 4.961 ± 0.000 | 3.905 ± 0.016 | 2.692 ± 0.037 | 0.485 / 0.601 |
| 0 | 48 | 4.961 ± 0.000 | 3.883 ± 0.015 | 2.436 ± 0.025 | 0.628 / 0.665 |
| 0 | 128 | 4.961 ± 0.000 | 3.845 ± 0.001 | 2.653 ± 0.001 | 0.575 / 0.641 |
| 10 | 8 | 4.961 ± 0.000 | 4.868 ± 0.007 | 4.732 ± 0.027 | 0.023 / 0.025 |
| 10 | 16 | 4.961 ± 0.000 | 4.632 ± 0.037 | 4.078 ± 0.080 | 0.134 / 0.194 |
| 10 | 24 | 4.961 ± 0.000 | 4.205 ± 0.055 | 3.478 ± 0.066 | 0.274 / 0.408 |
| 10 | 32 | 4.961 ± 0.000 | 3.983 ± 0.066 | 2.939 ± 0.082 | 0.454 / 0.559 |
| 10 | 48 | 4.961 ± 0.000 | 3.910 ± 0.050 | 2.607 ± 0.080 | 0.599 / 0.630 |
| 10 | 128 | 4.961 ± 0.000 | 3.931 ± 0.041 | 2.721 ± 0.055 | 0.617 / 0.601 |

**t=16 direkt gegenüber Task22:**

| σ | Task22: Cross-Time-MLP bei16 | Task23: eigenes16er-MLP | Eigenes16er-Ridge |
|---|---|---|---|
| 0 | 15.337 | 3.960 | 4.602 |
| 10 | 12.919 | 4.078 | 4.632 |

Task22 trainierte ein gemeinsames MLP auf32/48/128. Sein Versagen bei16 war daher kein Beleg für fehlende frühe Information. Die jetzigen 16er-Probes werden dagegen ausschließlich mit h16 trainiert. Es ändern sich nicht nur die Trainingszeitverteilung, sondern auch Stichprobenmenge, Optimierungsweg und Probe-Seed; der Vergleich isoliert keinen einzelnen dieser Faktoren.

**Erstes beobachtetes Signal:** Bei t=8 verbessert sich das MLP von4,961 auf etwa4,72 Zellen; R²_u/v liegen nur um0,02. Das ist schwache, grobe Information, keine präzise Koordinatenkarte. t<8 wurde nicht getestet. Ohne weitere Kontrollen wird kein exakter Entstehungszeitpunkt und keine statistisch abgesicherte Schwelle behauptet. Bei16 und24 nimmt der Vorteil deutlich zu.

Die Fehlerentwicklung ist nicht strikt monoton: Die separat und begrenzt trainierte128er-Probe ist teilweise schlechter als die48er-Probe. Dies belegt keine spätere Löschung der Ortsinformation. Alle 16 MLPs erreichen das100-Epochen-Limit; viele beste Zustände liegen am Ende. Verschiedene Probes/Seeds, begrenzte Optimierung und unterschiedlich auslesbare Repräsentationen verhindern eine solche Schlussfolgerung. Es wurde nicht nachtrainiert.

## 2. Hintergrund-only-Kontrolle

Gleiche149 vorgeschriebene Hintergrund-Testzellen pro Organismus für jeden Vergleich. Die Hintergrundprobes sehen auch beim Training/der Validierung ausschließlich Hintergrundzellen; die Alle-Zellen-MLPs stammen vom identischen Zeitpunkt aus TeilA.

| σ | t | Nullbaseline | Alle-Zellen-MLP | Hintergrund-only-MLP | Hintergrund-MLP R² u/v |
|---|---|---|---|---|---|
| 0 | 32 | 5.108 ± 0.000 | 2.895 ± 0.040 | 2.570 ± 0.045 | 0.572 / 0.588 |
| 0 | 128 | 5.108 ± 0.000 | 2.832 ± 0.001 | 2.157 ± 0.001 | 0.766 / 0.674 |
| 10 | 32 | 5.108 ± 0.000 | 3.132 ± 0.089 | 2.949 ± 0.088 | 0.491 / 0.544 |
| 10 | 128 | 5.108 ± 0.000 | 2.894 ± 0.065 | 2.370 ± 0.063 | 0.731 / 0.648 |

Die Hintergrund-only-Probes bleiben bei beidenσ deutlich besser als die konstante Nullbaseline. Hier schlagen sie sogar die auf allen Zellen trainierten Zeitprobes im Hintergrundtest. Dies ist ein diagnostischer Vergleich unterschiedlicher Probe-Trainingsverteilungen, kein allgemeiner Optimalitätsbeweis. Eine bloße F/Background-Klassifikation genügt nicht als Erklärung, weil die gesamte Trainings-/Testhauptregion außerhalb des F liegt. Regionale Zustandskorrelationen bleiben als Quelle der Ortsinformation möglich.

**Rein diagnostischer OOD-Test auf den20 F-Zellen:**

| σ | t | Alle-Zellen-MLP innen | Hintergrund-MLP innen |
|---|---|---|---|
| 0 | 32 | 1.179 | 10.565 |
| 0 | 128 | 1.317 | 41.264 |
| 10 | 32 | 1.497 | 8.002 |
| 10 | 128 | 1.433 | 23.622 |

Die F-Zellen waren nicht in der Trainings-/Validierungsverteilung der Hintergrundprobe. Diese Zahlen dürfen deren Hintergrunddekodierung weder ersetzen noch als gleichartige Generalisierung interpretiert werden.

## 3. Winkelunordnung

10° verschlechtert die Rekonstruktion meist moderat, hebt den Effekt aber nicht auf. Bereits das16er-MLP schlägt die Nullbaseline bei beidenσ. Bei128 bleibt die Hintergrund-only-Probe mit rund2,37 Zellen gegenüber2,16 bei0° klar auslesbar. Dieσ-Kohorten sind verschiedene Organismen, und jede Probe wird eigenständig trainiert; keine gepaarte Signifikanzbehauptung zwischenσ.

## 4. Räumliche Fehlerstruktur

Die Fehler sind weder homogen noch nur auf F-Abschnitte begrenzt: Sie wachsen überwiegend mit dem Seedabstand und enthalten zusätzlich regionale Asymmetrien. Die Hintergrund-Korrelation von mittlerem Fehler und maximalem Seedabstand liegt bei t=16 um 0,88–0,89 und bei t=32/128 um 0,59–0,64. Besonders die äußeren Ecken bleiben schlecht rekonstruiert; nahe dem Seed ist die Vorhersage meist genauer. Die u/v-Karten zeigen regionale Gradienten, aber auch Zusammenziehungen, Sättigung und lokale Verzerrungen statt einer überall präzisen Koordinatenkarte. Mittlere Fehlerkarten werden aus denselben kanonischen Positionen über 16 Testorganismen gebildet. Zur Prüfung radialer Struktur dient die folgende, auf tatsächlich vorhandene Hintergrundzellen begrenzte Ringdiagnostik (maximale Koordinatennorm):

| σ | t | Probe | Ring | Zellen/Organismus | Fehler ± SD |
|---|---|---|---|---|---|
| 0 | 128 | MLP | 0-2 | 21 | 1.011 ± 0.004 |
| 0 | 128 | MLP | 3-4 | 40 | 1.779 ± 0.003 |
| 0 | 128 | MLP | 5-6 | 88 | 3.745 ± 0.002 |
| 0 | 128 | MLP_background | 0-2 | 21 | 0.878 ± 0.007 |
| 0 | 128 | MLP_background | 3-4 | 40 | 1.364 ± 0.004 |
| 0 | 128 | MLP_background | 5-6 | 88 | 2.822 ± 0.003 |
| 0 | 32 | MLP | 0-2 | 21 | 0.929 ± 0.051 |
| 0 | 32 | MLP | 3-4 | 40 | 1.627 ± 0.068 |
| 0 | 32 | MLP | 5-6 | 88 | 3.940 ± 0.058 |
| 0 | 32 | MLP_background | 0-2 | 21 | 0.793 ± 0.049 |
| 0 | 32 | MLP_background | 3-4 | 40 | 1.435 ± 0.068 |
| 0 | 32 | MLP_background | 5-6 | 88 | 3.510 ± 0.072 |
| 10 | 128 | MLP | 0-2 | 21 | 1.338 ± 0.170 |
| 10 | 128 | MLP | 3-4 | 40 | 1.981 ± 0.109 |
| 10 | 128 | MLP | 5-6 | 88 | 3.680 ± 0.076 |
| 10 | 128 | MLP_background | 0-2 | 21 | 1.114 ± 0.134 |
| 10 | 128 | MLP_background | 3-4 | 40 | 1.780 ± 0.108 |
| 10 | 128 | MLP_background | 5-6 | 88 | 2.938 ± 0.070 |
| 10 | 32 | MLP | 0-2 | 21 | 1.410 ± 0.129 |
| 10 | 32 | MLP | 3-4 | 40 | 1.955 ± 0.118 |
| 10 | 32 | MLP | 5-6 | 88 | 4.078 ± 0.106 |
| 10 | 32 | MLP_background | 0-2 | 21 | 1.228 ± 0.154 |
| 10 | 32 | MLP_background | 3-4 | 40 | 1.768 ± 0.105 |
| 10 | 32 | MLP_background | 5-6 | 88 | 3.896 ± 0.104 |

Die Nullbaseline ist auf denselben Ringen in metrics_radius.tsv enthalten: Größere Rohfehler außen sind teilweise schon geometrisch zu erwarten. Eine radiale Fehlerzunahme allein beweist deshalb keine radiale Kodierung. metrics_spatial.tsv nennt ergänzend die deskriptive Korrelation zwischen mittlerem Fehler und maximalem Seedabstand. Lokale Abweichungen von diesem Muster sind anhand der gemittelten Karten sichtbar. Weder eine nur grobe Seed-Richtung noch regionale Domänen oder kontinuierliche Positionskodierung lassen sich durch diese Probes eindeutig als interner Mechanismus identifizieren. Teilweise Koordinateninformation ist auslesbar; eine exakte oder kausal verwendete Karte ist nicht nachgewiesen.

spatial_error_maps.npz und spatial_maps.tsv liefern Karten für alle sechs Zeiten und beideσ, einschließlich Ridge/Nullbaseline sowie Hintergrundprobes. Die zweite Figur beschränkt sich wie vorab festgelegt auf16/32/128, ID0 jeσ, Pose0°. F ist ausschließlich eine Kontur, kein Input.

## 5. Orientierung, Cross-Time und F-Korrektheit

| σ | t | MLP φ0° | 90° | 180° | 270° |
|---|---|---|---|---|---|
| 0 | 8 | 4.714 | 4.710 | 4.718 | 4.731 |
| 0 | 16 | 3.955 | 3.998 | 3.927 | 3.962 |
| 0 | 24 | 3.258 | 3.275 | 3.259 | 3.288 |
| 0 | 32 | 2.676 | 2.687 | 2.695 | 2.708 |
| 0 | 48 | 2.429 | 2.435 | 2.437 | 2.441 |
| 0 | 128 | 2.653 | 2.651 | 2.653 | 2.654 |
| 10 | 8 | 4.728 | 4.740 | 4.739 | 4.723 |
| 10 | 16 | 4.107 | 4.077 | 4.098 | 4.029 |
| 10 | 24 | 3.498 | 3.496 | 3.472 | 3.445 |
| 10 | 32 | 2.942 | 2.995 | 2.960 | 2.858 |
| 10 | 48 | 2.587 | 2.653 | 2.642 | 2.544 |
| 10 | 128 | 2.712 | 2.726 | 2.768 | 2.678 |

Vier Testorganismen pro Pose erlauben nur eine grobe Orientierungskontrolle. Alle16/16 Testorganismen bilden bei beidenσ sowohl bei48 als auch128 exakt das vorgeschriebene F, jede Pose4/4. Dies sind die gespeicherten Einzelzeitprüfungen aus Task22, kein neuer Vollrollout und kein Nachweis durchgehender Erhaltung.

Die kostenfreie Cross-Time-Auswertung steht als6×6-Zahlentabelle jeσ in metrics_cross_time.tsv; Einzelorganismen in cross_time.tsv. Diagonalen sind zeitpunktspezifische Auslesbarkeit, Nebendiagonalen Generalisierung über Repräsentationsveränderungen. Gute/schlechte Nebendiagonalen ersetzen nicht die separat trainierte Zeitprobe.

## Reproduktion, Budget und Grenzen

Exakt96 kurze lokale CPU-Rollouts bis24, keine neuen128er-Rollouts. Vollständige h16-/Seed-/Pose-/Masken-Reproduktion bitgleich zu Task22. Frühdatenerhebung 0.660s, PyTorch 2.8.0+cpu; sämtliche12 Ridge-,12 Zeit-MLP- und4 Hintergrund-MLP-Fits seriell auf Server-CPU mit PyTorch 2.5.1+cu118 in 15.782s. Maximal100 Epochen, unveränderte Trainingsregeln, keine zusätzliche Shuffle-Serie, keine NCA-Parameteränderung. Checkpoint-SHA in audit.json; plan.json vorab festgelegt. Geschlossene Daten-/Split-/Budgetprüfung und Reproduktion gespeicherter Vorhersagen ohne neue Fits/Rollouts in verification.json.

Historische Task22-Werte sind gepaart nach denselben Organismen, aber die Analyseprobes verwenden hier die Server-CPU/PyTorch-Version und andere vorab festgelegte Probe-Seeds. Deshalb sind Optimierungsunterschiede, etwa ein schlechterer zeitpunktspezifischer Decoder gegenüber dem alten gepoolten Decoder bei128, keine direkte Aussage über den Informationsgehalt der NCA-Zustände.

Die historische Shuffle-Kontrolle liefert ab32 etwa triviale Testleistung. Die jetzigen frühen Effekte sind klein, die späteren Rekonstruktionen keineswegs nahezu perfekt; keine neue Shuffle-Kontrolle wurde hinzugefügt. Keine Konfidenzintervalle über Zellen, keine Hypothesentests oder nachträgliche Auswahl besonders guter Beispiele. **Statistische Auslesbarkeit, Cross-Time-Generalisation und Hintergrund-only-Dekodierung bleiben getrennte Aussagen; keine davon belegt kausale Verwendung durch das NCA.**

![Zeitkurven und Hintergrundkontrolle](time_background.png)

![Positions- und Fehlerkarten](position_error_maps.png)

**Pilot vollständig abgeschlossen. Keine weitere Trainingsrunde, Intervention oder automatische Folgeaufgabe.**
