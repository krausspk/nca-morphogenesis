# Task30 — Kollektive Stabilisierung der Kreuzungszelle D

**Die Reaktion des umgebenden Gewebes reduziert die verbliebenen 16D-Unterschiede an D deutlich, führt im festgelegten Fenster aber nicht zur starken Synchronisation.** Bei τ=64 ist FULL in allen **96/96 gepaarten Pulstests kleiner als REPLAY**, und in **95/96 kleiner als FROZEN**. Über die zwölf Bedingungen pro Organismus liegt das geometrische Endwertverhältnis FULL/REPLAY bei 0.434…0.448, FULL/FROZEN bei 0.393…0.513. Die verbleibenden Abstände betragen somit bei diesem organismusweisen Maß etwa 43–45 % des Replay-Werts und 39–51 % des Frozen-Werts.

**Keiner der drei Modi erfüllt bei irgendeinem Puls das strenge Task29-Kriterium** R(τ)<0,01 für jeden Zeitpunkt τ=49…64. Jede einzelne der 36 Modus×Bedingung-Gruppen hat **0/8 Erfolge**. Die Aussage betrifft acht unabhängige Ausgangsorganismen mit zwölf gepaarten Bedingungen; 96 Pulstests sind keine unabhängige Stichprobe von 96 Organismen.

Das sichtbare vollständige F bleibt im FULL-Modus in allen acht Kontrollen und allen 96 Pulsläufen **an allen 65 Zeitpunkten exakt richtig: kein einziger fehlerhafter Pixel**. Gleichzeitig verbleiben verborgene 16D-Unterschiede. Alle schwarzen und weißen Zielpixel gehören zu diesem vollständigen F-Muster.

## Design und Quellen

Nur originales Task20-F-R1, `SteerableNCA('B')`, Update 2500; keine Änderung an Gewichten, Architektur, Update-Regel oder Orientierungen. Acht Task25-Organismen IDs 24…31, Start jeweils beim fertigen globalen t=48-Gitter, danach lokale Zeit τ=0…64, also global t=48…112. Die vollen 576-Pixel-Masken aller acht Starts sind exakt die Originalzielmaske. Die Gitter sind bereits seedrelativ; keine erneute Verschiebung/Rotation. Untersucht wird ausschließlich D=(-4,+1), row=23, col=20. Die optionale A-Kontrolle wurde vorab ausgelassen.

| Quelle | SHA-256 |
|---|---|
| Task20 `runs/R1/best.pt` | `09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc` |
| Task25 `raw_full.npz` | `b617c1b3cbc055ab02f301711055ecf3a7e5a0883e2f28adb1daca8ef78f16b7` |
| Task29 `local_trajectories.npz` | `9ef06b0d99d756b3032f4b34fd226ec1fee2b6bbf008f9774aeb82d77a7771eb` |
| Task29 `metrics.npz` | `595f1c892c115b1add6d4bb2c1e3e1717ac47ca11f0cbf364722656beeb9a7c3` |
| Task29 `directions.npz` | `b7a9625f0e8cfa9c61b373191a85183c6f802c723bc9e8bbf4f0be9def7ee56b` |

Die drei Störrichtungen P, O2 und OR wurden direkt aus Task29 übernommen; es gibt keine Neugenerierung oder Neunormierung. Dosen 0,10 und 0,40, jeweils ±, alle zwölf Bedingungen unverändert. Die tatsächlichen initialen Zustände und Pulsdifferenzen sind **byteidentisch** zu Task29. Die maximale Abweichung der tatsächlichen Pulsnorm von der nominalen Dosis beträgt 9.97e-08. Größtes sofortiges |ΔLogit| für O2/OR: 9.54e-07; größter Fehler gegenüber ±ε||w|| bei P: 1.16e-06. Vorab bestimmte Toleranz jeweils 10⁻⁵. Es gibt genau einen Puls bei τ=0, danach keinen Reset, Clamp oder erneuten Eingriff in D.

### Drei unterschiedliche Randbedingungen

- **FROZEN:** Die bereits berechneten Task29-D-Zeitreihen und R-Werte werden unverändert übernommen; keine neue Frozen-Simulation. Die acht ursprünglichen Nachbarzustände bleiben statisch.
- **REPLAY:** Nur D entwickelt sich frei. Seine vier kardinalen Nachbarn werden bei jedem Eingangsschritt τ→τ+1 aus der ungestörten Full-Kontrolle zur Zeit τ vorgegeben. Sie reagieren nicht auf den Puls. Die primäre Kontrolle ist Full-Kontroll-D. Zusätzlich wurden acht redundante lokale Kontrollen frei fortgeschrieben, um die Gleichheit unabhängig über alle Zeitpunkte zu prüfen.
- **FULL:** Acht vollständige ungestörte Kontrollen und 96 vollständige Pulsläufe. Nur D unterscheidet sich beim Start; danach aktualisiert das unveränderte deterministische `model.step` alle 576 Zellen. Keine stochastischen Masken. Winkel bleiben in Variante B bitweise Null.

![Drei Kopplungsmodi](01_coupling_modes.png)

Alle Vergleiche verwenden **die zeitgleiche Kontrolle desselben Modus**. FROZEN-Kontrolle und FULL-Puls werden niemals als Erholungsmaß gegeneinander gesetzt. d_M(τ)=||h_M,pulse,D(τ)−h_M,control,D(τ)||₂, R_M=d_M/||actual_impulse||₂. Für FROZEN ist der gespeicherte Task29-R-Wert die verbindliche Referenz. Normen werden in float64 ausgewertet; die Dynamik selbst läuft wie im Original in float32.

Vor Ergebnissichtung festgelegt: mittleres R im Fenster 49…64 als sekundäres Flächenmaß; gepaarte log₁₀-Quotienten mit δ=10⁻⁸; Mittel dieser Logquotienten über zwölf Bedingungen je Organismus. Rohendwerte und untransformierte Differenzen bleiben in `paired_results.tsv` erhalten. Keine p-Werte, keine Signifikanztests, keine nachträgliche Auswahl von Bedingungen oder Zeitfenstern.

## Endwerte und vollständiges Zeitfenster

Jede Tabellenzelle zeigt **Mittel R(64) [Minimum…Maximum] über acht Organismen**. Für jede Zelle gilt separat 0/8 starke Synchronisation. Mediane, Stichproben-SD und das späte Flächenmaß stehen zusätzlich vollständig in `aggregate_results.tsv`; sämtliche 288 Einzelwerte in `individual_results.tsv`.

| Bedingung | FROZEN | REPLAY | FULL |
|---|---:|---:|---:|
| P 0.10 plus | 0.0752 [0.0596…0.0901] | 0.0471 [0.0427…0.0523] | 0.0275 [0.0227…0.0309] |
| P 0.10 minus | 0.0719 [0.0577…0.0841] | 0.0487 [0.0448…0.0526] | 0.0290 [0.0253…0.0314] |
| O2 0.10 plus | 0.1189 [0.1030…0.1362] | 0.3204 [0.3144…0.3258] | 0.0953 [0.0928…0.0976] |
| O2 0.10 minus | 0.1247 [0.1022…0.1438] | 0.3137 [0.3105…0.3150] | 0.0943 [0.0925…0.0962] |
| OR 0.10 plus | 0.5994 [0.5249…0.6688] | 0.3392 [0.3125…0.3680] | 0.1640 [0.1447…0.1849] |
| OR 0.10 minus | 0.5498 [0.4590…0.6277] | 0.2914 [0.2685…0.3182] | 0.1511 [0.1340…0.1693] |
| P 0.40 plus | 0.0767 [0.0607…0.0910] | 0.0452 [0.0401…0.0512] | 0.0246 [0.0198…0.0293] |
| P 0.40 minus | 0.0689 [0.0550…0.0817] | 0.0503 [0.0478…0.0534] | 0.0309 [0.0281…0.0335] |
| O2 0.40 plus | 0.1063 [0.0919…0.1234] | 0.3255 [0.3179…0.3349] | 0.0946 [0.0907…0.0973] |
| O2 0.40 minus | 0.1264 [0.1058…0.1426] | 0.3058 [0.3001…0.3147] | 0.0930 [0.0899…0.0961] |
| OR 0.40 plus | 0.6459 [0.6189…0.6948] | 0.4370 [0.4059…0.4717] | 0.1853 [0.1619…0.2097] |
| OR 0.40 minus | 0.4693 [0.3730…0.5660] | 0.2348 [0.2152…0.2590] | 0.1323 [0.1175…0.1480] |

![Verläufe für festgelegte Bedingungen](02_D_curves.png)

Die Kurvenauswahl stand vor dem Versuch fest: alle sechs vorzeichengetrennten Bedingungen mit ε=0,40 und P+ mit ε=0,10. Dünne Linien zeigen die acht Organismen, dicke Linien den Mittelwert. Die logarithmische Darstellung hat einen expliziten grafischen Boden von 10⁻⁸; keine Rohwerte werden abgeschnitten. Alle zwölf Bedingungen sind in den Tabellen und der folgenden Vergleichsabbildung enthalten.

![Gepaarter Vergleich aller Bedingungen](03_condition_comparison.png)

Die einzige Ausnahme von einem kleineren FULL-Endwert gegenüber FROZEN ist Organismus **29**, O2+ bei ε=0,40: R_FROZEN=0,091879, R_REPLAY=0,331821, R_FULL=0,097306, untransformierte Differenz FULL−FROZEN=+0,005428. Der Fall wird vollständig mitberichtet; auch hier ist FULL deutlich kleiner als REPLAY. Alle zwölf Mittelwerte über acht Organismen sind für FULL kleiner als für FROZEN und REPLAY. Das erlaubt keine Aussage, FULL sei für jede Bedingung zu jedem Zeitpunkt strikt besser.

### Acht gepaarte Organismuszusammenfassungen

Vorab festgelegtes Maß: erst je Organismus Mittel über zwölf log₁₀((R_Zähler(64)+δ)/(R_Nenner(64)+δ)), anschließend hier als 10 hoch diesem Mittel dargestellt. Werte <1 bedeuten kleineren Zähler-Endabstand. Das ist ein deskriptives geometrisches Verhältnis über Bedingungen, kein Anteil erfolgreicher Zellen.

| Organismus | FULL/FROZEN | FULL/REPLAY | REPLAY/FROZEN |
|---|---:|---:|---:|
| 24 | 0.4562 | 0.4458 | 1.0233 |
| 25 | 0.4669 | 0.4461 | 1.0466 |
| 26 | 0.4885 | 0.4336 | 1.1266 |
| 27 | 0.3981 | 0.4407 | 0.9032 |
| 28 | 0.4272 | 0.4479 | 0.9537 |
| 29 | 0.5133 | 0.4414 | 1.1629 |
| 30 | 0.3980 | 0.4336 | 0.9179 |
| 31 | 0.3932 | 0.4394 | 0.8948 |

**Zeitabhängige Nachbarn allein haben keine einheitliche Wirkung.** REPLAY ist bei τ=64 in 64/96 Paaren kleiner als FROZEN: P und OR werden begünstigt, O2 wird bei allen 32 O2-Paaren verschlechtert. Die organismusweise Aggregation REPLAY/FROZEN liegt entsprechend beidseits von 1 (0.895…1.163). Die zusätzliche Gewebereaktion im FULL-Modus verringert dagegen in allen 96 Paaren den Replay-Endabstand. Sie ist somit nicht durch die bloße Verwendung einer zeitabhängigen ungestörten Nachbarzeitreihe ersetzbar.

Das über alle festgelegten Bedingungen beschreibend gemittelte späte R(49…64) beträgt FROZEN=0.236245, REPLAY=0.256927, FULL=0.102144. Dies ist eine Protokollzusammenfassung, keine zusätzliche unabhängige Stichprobe. Nichtmonotone Verläufe (mindestens ein R-Anstieg >10⁻⁵) treten in FROZEN/REPLAY/FULL bei 96/96/83 von jeweils 96 Pulstests auf; schwächere Endabstände implizieren keine monotone Erholung.

## Kontrolldrift und sichtbare Robustheit

| Kontrolle | mittlerer Abstand zu ursprünglichem h*(48)_D bei τ=64 | mittlere Schrittnorm τ=48…63 |
|---|---:|---:|
| FROZEN | 3.180309 | 0.026916 |
| REPLAY | 2.863919 | 0.030707 |
| FULL | 2.863919 | 0.030707 |

REPLAY- und FULL-Kontrolle stimmen bei D an **allen 65 Zeitpunkten bitgenau überein** (maximale Abweichung 0.0). Auch die ersten Updates aller 13 Zweige je Organismus stimmen für REPLAY, FULL und Task29-FROZEN exakt überein. Erst danach ändern zeitabhängige Randbedingungen und störungsabhängige Rückkopplung die Verläufe. Die Kontrolle läuft im Full-Modus intern weiter: die späte Schrittnorm pro Organismus liegt bei 0.030300…0.030944. Der ursprüngliche h*(48)-Zustand ist damit kein bereits erreichter stationärer Zustand der vollständigen Dynamik. R<0,01 wäre außerdem selbst im Erfolgsfall nur eine Annäherung an die zeitgleiche bewegte Kontrolle, kein Fixpunktbeweis.

Bei D bleiben sämtliche Kontroll- und Pulsreadouts aller drei Modi an allen Zeitpunkten schwarz. Bei τ=64 haben **96/96 Paare pro Modus** denselben binären Readout, obwohl jedes Paar noch R(64)≥0,01 aufweist. Im Full-Modus liegen die individuellen R(64)-Werte bei 0.019766…0.209681. Das ist phänotypische Robustheit bei weiterhin verschiedenen internen Trajektorien.

Die Prüfung des vollständigen 24×24-Gitters ergibt mehr als nur „D bleibt schwarz“: **sämtliche 104 Full-Läufe haben bei allen 65 gespeicherten Zeiten exakt die Originalzielmaske** und damit auch genau die Maske ihrer ungestörten Kontrolle. Maximale Fehlerpixelzahl=0, Fehlerdauer=0 gespeicherte Zeitpunkte, erster/letzter Fehlerzeitpunkt in der TSV mit −1 kodiert. Fehlerdauer bezeichnet eine diskrete Anzahl gespeicherter Zeiten, keine interpolierte kontinuierliche Dauer. Es werden keine sichtbaren Schäden ausgeblendet.

## Ausbreitung der verborgenen Störung

Das Full-Gewebe reagiert intern auf den einmaligen zentralen Puls, obwohl die Maske unverändert bleibt. Die vier direkten Nachbarn starten byteidentisch zur Kontrolle und entwickeln danach Unterschiede; der größte einzelne Nachbarabstand beträgt 0.117132. Die Abbildung zeigt für alle zwölf Bedingungen D und N/S/E/W gegen ihre jeweils ungestörte Full-Kontrolle. Die gemessene Kausalwirkung der Kopplung folgt aus dem experimentellen FULL/REPLAY-Vergleich; aus der Ähnlichkeit einzelner Kurven wird keine zusätzliche unbekannte Kausalrichtung abgeleitet.

![Nachbarreaktion und sichtbare Fehler](04_neighbors_and_visible_errors.png)

Ganzgitter-L2 ist die euklidische Norm über alle 576×16 Komponenten und ergänzt die reine D-Distanz, weil eine kleinere D-Differenz auch mit Ausbreitung ins Gewebe einhergehen kann. RMS pro Komponente = L2/√(576×16)=L2/96 macht unterschiedlich große Regionen vergleichbar. Der Ganzgitterabstand bei τ=64 beträgt 0.0028524…0.117196; RMS=2.97125e-05…0.00122079. Relativ zur ursprünglichen tatsächlichen Pulsnorm liegt der Ganzgitter-L2-Endwert bei 0.025930…0.292990; das ist ein anderes Maß als der zentrale R-Wert.

Distanzschalen verwenden den kürzesten **toroidalen Chebyshev-Abstand** zu D; die Ring-1-Schale enthält alle acht Nachbarn ohne D. Die Schalen partitionieren das gesamte Gitter. Folgende deskriptive Übersicht mittelt den RMS-Endwert über alle festgelegten Organismen und Bedingungen; alle individuellen Zeitreihen sind in `full_spatial_time.tsv` gespeichert.

| Schale | Zellen | mittleres Komponenten-RMS bei 64 | größtes Komponenten-RMS über alle Fälle und Zeiten |
|---|---:|---:|---:|
| D (Radius 0) | 1 | 0.00584184 | 0.1 |
| 3×3-Ring (Radius 1) | 8 | 0.00173304 | 0.0122935 |
| Radius 2…3 | 40 | 0.000203557 | 0.00127497 |
| Radius 4…6 | 120 | 7.07466e-06 | 7.22721e-05 |
| Radius 7…12 | 407 | 3.73177e-07 | 9.91104e-07 |

Die Unterschiede sind im Mittel räumlich konzentriert, reichen aber auch über den unmittelbaren Ring hinaus. Sehr kleine ferne Unterschiede im Bereich der float32-Auflösung werden nicht als eigenständiger biologischer Effekt interpretiert. Die erhaltene sichtbare Maske beweist weder identische verborgene Zustände noch eine vollständige interne Regeneration.

## Einordnung der geforderten Möglichkeiten A–E

**A — Stabilisierender Rückkopplungsbeitrag:** Für den endlichen Endpunktvergleich gestützt: FULL ist in allen 96 Paaren kleiner als REPLAY und bis auf eine offengelegte Ausnahme kleiner als FROZEN; alle acht organismusweisen Mittel der Logverhältnisse sind für beide Vergleiche negativ. Das ist Evidenz für einen operational definierten stabilisierenden Beitrag der störungsabhängigen Gewebereaktion. Es ist kein Nachweis eines asymptotischen kollektiven Attraktors und keine vollständige Rückkehr nach dem primären Kriterium.

**B — Bewegte Nachbarn genügen ohne deutlichen zusätzlichen Feedbackeffekt:** Die bloße zeitabhängige Umgebung reicht hier als Erklärung nicht. Der zusätzliche Unterschied FULL/REPLAY ist konsistent und richtungsübergreifend; REPLAY selbst begünstigt P/OR, verschlechtert aber O2 gegenüber FROZEN.

**C — Feedback hemmt gegenüber Replay:** Für R(64) in diesem Design nicht beobachtet: kein Paar hat einen kleineren Replay- als Full-Endabstand. Daraus folgt keine universelle Ordnung aller Zwischenzeitpunkte oder anderer Interventionen.

**D — Keine Unterstützung / stärkere Frozen-Erholung:** Als allgemeines Ergebnis nicht zutreffend, als individueller Gegenfall bei Organismus29/O2+/0,40 vorhanden. Ebenso wichtig: Das primäre strenge Erfolgskriterium unterscheidet die Modi überhaupt nicht, weil alle bei 0/8 pro Bedingung bleiben. Die Unterstützung für H1 betrifft deshalb die Stärke verbleibender Unterschiede und das vorab festgelegte späte Flächenmaß, nicht eine neu erreichte starke Synchronisation.

**E — Gleiche Ausgabe bei unterschiedlichem Innenzustand:** Durchgehend beobachtet. Das gesamte Full-F bleibt sichtbar exakt, D und Gewebe unterscheiden sich intern weiter von ihrer ungestörten Trajektorie. Weiße und schwarze Zielzellen werden bei der Maskenprüfung gleichermaßen als Bestandteil der vollständigen Figur behandelt.

**Antwort auf die Kernfrage:** Das Einfrieren überschätzt die verbleibende D-Differenz überwiegend, erklärt aber nicht allein das Ausbleiben starker Synchronisation: Auch bei voller Kopplung erreicht kein Test das 1%-Kriterium. Zeitabhängigkeit der ungestörten Nachbarn hat richtungsabhängige Effekte. Die darüber hinausgehende Reaktion des gestörten Gewebes verringert den Endabstand konsistent. Behauptungen über vollständige 16D-Regeneration, Fixpunkte, „Reparaturabsicht“ oder beliebig lange Stabilität werden dadurch nicht begründet.

## Audit, Abbruch und ausdrücklich freigegebener Neustart

`plan.json` wurde vor dem ersten Versuch geschrieben und blieb unverändert. Der erste Versuch berechnete die 8 Full-Kontrollen und 96 Full-Pulse bis64, brach anschließend jedoch vor dem ersten Replay-Update ab: Im lokalen `torch.cat` hatten die Nachbargradienten eine Bedingungsachse der Länge1 statt13. Die Full-Arrays waren zu diesem Zeitpunkt noch nicht gespeichert und gingen beim Prozessende verloren. Es lagen keine wissenschaftlichen Ergebniszusammenfassungen vor. Dieser vermeidbare Implementierungsfehler und der ursprüngliche Code, Plan, Startmarker und Traceback sind vollständig unter `attempt1/` erhalten.

Gemäß Wiederholungsverbot wurde zunächst gestoppt. Claus gab im Chat explizit **„Einmaligen Neustart freigeben“** frei; `restart_authorization.json` dokumentiert diese Ausnahme. Die Korrektur erweitert ausschließlich die konstanten Gradienten auf die zentrale Batchform; Regel, Dosen, Richtungen, Kohorte und Zeitfenster bleiben unverändert. Ein synthetischer Tensorformcheck ohne trainierte Zustände wurde vor dem Neustart durchgeführt. Full-Arrays werden nun vor Beginn von Replay gesichert.

Der genau einmal freigegebene Neustart ist der hier analysierte abgeschlossene Versuch. Rechenaufwand transparent: insgesamt wurden wegen des verworfenen ersten Laufs zweimal je8 Full-Kontrollen und96 Full-Pulse berechnet; nur der zweite Satz wurde gespeichert und ausgewertet. Hinzu kommen im abgeschlossenen Lauf96 Replay-Pulse und8 redundante Replay-Kontrollvalidierungen. **Keine neuen Frozen-Rollouts**, keine neuen Orte, kein Training, kein PCA-Fit, keine weitere Wiederholung.

Die vollständigen Zeitreihen wurden auf dem Research-PC mit CPU und zwei PyTorch-Threads berechnet; GPU wurde nicht benutzt. Abgeschlossener Versuch einschließlich Quellenprüfung und Speicherung: 16.018 s. Gewichte und Winkel blieben bitweise unverändert, alle Parametergradienten leer. Originaldateien wurden ausschließlich gelesen; die SHA-Manifeste von Task20,25 und29 sind vollständig geprüft.

Die unabhängige NumPy-Verifikation wertete jeden gespeicherten Eingang separat aus, ohne neue verkettete Rollouts: 3833856 Full-Zellübergänge, maximaler Fehler 4.039e-07; Replay-Übergänge maximal 3.236e-07. Readout-Fehler maximal 2.746e-06. Task29-Pulse und Frozen-R-Metriken sind byteidentisch übernommen. Initial nur D verändert, korrekte zeitgleiche Replay-Nachbarn, Vollmasken an jedem Zeitpunkt, Schalenmetriken und Tabellen wurden geprüft. Vier Abbildungen wurden visuell kontrolliert.

Bereitstellung lokal/Dropbox und unter `/home/claus/projects/SymmetricMorpho/30_Collective_Stabilization_D`. Vollständige Paketintegrität über `manifest.sha256`; Quellenprüfung über `source_manifest_audit.json`. Anschließend Stopp ohne automatische Folgeaufgabe.
