# Task32 — Späte lokale Fixpunkte und Gewebekopplung

**epistemic_status: observation**

Im späten F-Zustand bei global **t=10.000** liegen bei der Kreuzungszelle **D in allen acht untersuchten Organismen sämtliche lokalen Jacobian-Eigenwerte innerhalb des Einheitskreises, auch bei eingefrorenen Nachbarn**: maximaler Eigenwertbetrag in float64 **0.980672465…0.980672749**. Acht nahe lokale Fixpunktnäherungen wurden numerisch gefunden und unabhängig geprüft. Für die sechs vorab ausgewählten Bedingungen mit ε=0,40 kehren bei τ=1.024 **alle48 Pulstests pro Modus** in die festgelegte numerische Nähe der zugehörigen Kontrolle zurück, auch im FROZEN-Modus. Die zusätzliche float64-Auswertung bestätigt die Rückkehr mit deutlich kleineren Restabständen.

**epistemic_status: inference**

Die Ergebnisse stützen **InterpretationA: lokale Stabilität von D ohne erforderliche dynamische Nachbarantwort**. FULL beschleunigt die Erholung deutlich. Eine im späten Zustand ausschließlich kollektiv erzeugte Stabilität einer lokal instabilen Zelle wird dagegen nicht gefunden. Dies ist keine allgemeine Aussage über alle Zellen, andere Zustände oder eine mathematisch bewiesene asymptotische Stabilität des gesamten F-Gewebes.

Die acht unabhängig initialisierten Organismen sind im späten Zustand numerisch bereits sehr ähnlich. Ihre unabhängige Herkunft bedeutet deshalb keine breite Abdeckung verschiedener später Einzugsbereiche oder beliebiger Nachbarumgebungen.

## 1. Unveränderte Referenz und vorab festgelegte Kohorte

**epistemic_status: observation**

Task20-F-R1, `SteerableNCA('B')`, ausgewähltes Update2500, SHA-256:

`09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`

Originalarchitektur, Gewichte und Updategleichungen bleiben unverändert. Gitter24×24 periodisch,16 Kanäle, homogene0°-Orientierung zeitlich konstant, deterministisches `model.step` ohne Update-Masken. D=(-4,+1) entspricht row23,col20. Die acht Organismen wurden **vor Ergebnissichtung als erste acht Task31-IDs0…7** bestimmt, Datenseeds310000…310007. Ihre ursprünglichen Seedpositionen und Anfangshashes sind in `organisms.json` archiviert.

Die vollständigen Zustände wurden ohne Neusimulation aus Task31 `checkpoints/state_0010000.npz` übernommen. Alle576 Zielpixel, einschließlich556 korrekt weißer Zellen, sind an allen acht Starts exakt richtig. Die kleinste korrekte vorzeichenbezogene Logit-Marge beträgt **3.51511979**. Keine erneute Verschiebung oder Rotation der bereits kanonischen Daten; keine veränderten Anfangszustände für die Hauptversuche.

P, O2 und OR sowie Dosen0,10/0,40 und beide Vorzeichen sind bytegleich aus den Task30-Definitionsdateien übernommen. P=w/||w||; O2 ist der orthogonalisierte damalige PC2-Anteil; OR ist die damals einmalig erzeugte orthogonale Zufallsrichtung. Es wird keine Richtung neu gezogen, angepasst oder neu normiert. Der einmalige float32-Puls wird aus diesen Definitionen auf den neuen späten Zustand angewandt und seine **tatsächliche Differenz** archiviert. Wegen des anderen Grundzustands kann die float32-Subtraktionsrundung gegenüber den alten Task30-Pulsen minimal abweichen; innerhalb aller drei aktuellen Modi ist jeder angewandte Puls exakt identisch. Die float64-Validierung startet von denselben float32-Zuständen einschließlich Puls, lediglich exakt in64Bit dargestellt.

## 2. Drei passende Kontrollen und prospektive Zeitfenster

**epistemic_status: observation**

- **FROZEN:** Nur D entwickelt sich frei; die ursprünglichen Nachbarwerte bleiben fest. Die unveränderte Regel verwendet N/S/E/W, nicht die Diagonalen. Der übrige sichtbare Zustand bleibt die ursprüngliche späte Referenz.
- **REPLAY:** D läuft frei mit den vier Nachbarwerten der **ungestörten FULL-Kontrolle zur Eingangszeitτ**, ohne Rückwirkung des Pulses. Der übrige sichtbare Zustand folgt der FULL-Kontrolle.
- **FULL:** Alle576 Zellen reagieren auf den einmaligen Puls an D. Die ungestörte Kontrolle läuft separat als einmal berechneter Zweig pro Organismus und wird für die zwölf Vergleiche wiederverwendet.

Kontrollen und Pulse werden nie auf den Startwert zurückgesetzt. Jeder Puls wird nur mit seiner eigenen zeitgleichen Moduskontrolle verglichen. Die REPLAY-Kontrolle stimmt über die gesamten gespeicherten Zeitreihen mit FULL-D überein; auch der erste Schritt stimmt zwischen allen Modi überein. Prüfwerte: `audit.json`.

Alle zwölf Bedingungen liefen zunächst bis **τ=256**. Vorab wurden ausschließlich die sechs ε=0,40-Bedingungen als Kandidaten für eine Verlängerung festgelegt. Auslöser: irgendein Organismus oder Modus überschreitet in den letzten32 Schritten die zentrale Schrittnorm10⁻⁶; FULL zusätzlich Ganzgitter-Schritt-RMS10⁻⁷. Alle sechs Kandidaten lösten aus und wurden zusammen mit ihren Kontrollen und allen acht Organismen **aus dem gespeicherten Zustand bei256 bis1.024 fortgesetzt**. Dieselbe Auswahl gilt für float64. Die sechs ε=0,10-Bedingungen wurden nicht verlängert; auch sie waren bei256 nach dem strengen Ruhe-Kriterium nicht in allen Modi fertig. Ihr späteres Verhalten wird nicht als beobachtet ausgegeben.

R_D(τ)=||h_pulse,D(τ)−h_control,D(τ)||₂ / ||actual_impulse||₂. Absolute Abstände werden gleichberechtigt berichtet. „Starke Synchronisation“ ist ein zusätzlicher prospektiver Deskriptor: R<0,01 an **jedem** der letzten64 Schritte des jeweils berichteten Horizonts. Er ist keine Gleichheit der Zustände.

Numerische Rückkehrnähe: D-Abstand≤10⁻⁵ in sämtlichen letzten32 Schritten. Für das vollständige mikroskopische FULL-Gitter wird zusätzlich gepaartes Komponenten-RMS≤10⁻⁶ verlangt. Diese praktischen Toleranzen sind keine mathematische Fixpunktdefinition. Ganzgitter-L2 umfasst9216 Komponenten, Komponenten-RMS=L2/96.

## 3. Ein-Schritt-Residuen und Präzisionsabhängigkeit

**epistemic_status: observation**

Der unveränderte späte Zustand wirkt in der ursprünglichen GPU-float32-Arithmetik fast stationär. An D ist der erste Kontrollschritt bei allen acht Organismen **bitgleich zum Startzustand**. Eine unabhängige CPU-Auswertung und die float64-Auswertung ergeben jedoch kleine, nicht verschwindende Residuen. Dies ist ein unmittelbares Beispiel dafür, dass float32-Stagnation kein mathematischer Fixpunktbeweis ist.

| ID | D-Residuum GPU32 | D-Residuum CPU32 | D-Residuum CPU64 | maximaler Zell-L2 CPU64 | RMS der Zell-L2 CPU64 |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 4.7684e-07 | 3.7829e-07 | 7.827e-07 | 4.8065e-07 |
| 1 | 0 | 5.3727e-07 | 3.978e-07 | 8.1281e-07 | 4.821e-07 |
| 2 | 0 | 4.183e-07 | 4.1152e-07 | 7.5468e-07 | 4.8281e-07 |
| 3 | 0 | 5.8476e-07 | 4.8233e-07 | 7.4475e-07 | 4.8245e-07 |
| 4 | 0 | 6.3361e-07 | 4.7471e-07 | 7.929e-07 | 4.8125e-07 |
| 5 | 0 | 5.3727e-07 | 3.3446e-07 | 7.2446e-07 | 4.812e-07 |
| 6 | 0 | 4.7684e-07 | 4.1318e-07 | 8.371e-07 | 4.8202e-07 |
| 7 | 0 | 4.8055e-07 | 4.7319e-07 | 7.708e-07 | 4.8351e-07 |

Das RMS der16D-Zellnormen ist hier ausdrücklich √(Mittel über576 Zell-L2²), also viermal das Komponenten-RMS über9216 Werte. `reference_precision.tsv` enthält beide Normierungen und zusätzlich Maximalnormen für GPU32/CPU32/CPU64. CPU und GPU können sich durch Reihenfolge von Matrixmultiplikationen und Summen im Rundungsbereich unterscheiden; keine Regel wurde geändert. Die Referenzresiduen der entsprechenden Grafik sind klar als **CPU**-Auswertungen markiert.

Die GPU32-FULL-Kontrolle driftet bis256 über das ganze Gitter nur um höchstens **9.338e-10** Komponenten-RMS vom ursprünglichen Zustand. In GPU64 beträgt diese kleine Kontrollverschiebung **5.686e-07…5.879e-07**. Deshalb bleibt der gepaarte Kontrollbezug auch im späten Zustand wichtig.

## 4. Lokaler16×16-Jacobian und numerische Fixpunktnäherungen

**epistemic_status: observation**

Die Ableitung ist der vollständige diskrete lokale Update-Jacobian ∂f_D/∂h_D bei festen ursprünglichen Nachbarwerten, einschließlich Identitätsanteil und Tanh. Er wurde mit Autograd sowohl in float32 als auch float64 berechnet und unabhängig analytisch aus den Originalgewichten geprüft. Alle16 komplexen Eigenwerte je Organismus und Analysepunkt stehen in `local_eigenvalues.tsv`.

Eine ausschließlich lokale float64-Newton-Verfeinerung löst f_D(x)−x=0 mit denselben eingefrorenen Nachbarn. Keine dieser Näherungen ersetzt den ursprünglichen D-Zustand in einem Pulsversuch; es wird auch kein vollständiger9216D-Gewebefixpunkt gelöst.

| ID | ρ(J64) am ursprünglichen D | ρ(J64) an lokaler Näherung | σmax am ursprünglichen D | Entfernung Näherung zum Original | Residuum der Näherung |
|---|---:|---:|---:|---:|---:|
| 0 | 0.980672671 | 0.980672681 | 1.04461965 | 1.20562564e-06 | 2.95796835e-14 |
| 1 | 0.980672545 | 0.980672664 | 1.04461953 | 2.61003445e-06 | 1.59406725e-13 |
| 2 | 0.98067256 | 0.980672733 | 1.04461951 | 5.2059551e-06 | 7.34194255e-13 |
| 3 | 0.980672749 | 0.980672736 | 1.04461972 | 1.40638947e-06 | 5.68172022e-14 |
| 4 | 0.980672724 | 0.980672749 | 1.04461969 | 2.23076032e-06 | 1.14025688e-13 |
| 5 | 0.980672639 | 0.980672684 | 1.04461961 | 1.25417431e-06 | 3.31265324e-14 |
| 6 | 0.980672723 | 0.980672734 | 1.04461973 | 1.06338679e-06 | 3.24282538e-14 |
| 7 | 0.980672465 | 0.980672735 | 1.04461942 | 6.91327821e-06 | 6.40185826e-16 |

Alle8 Näherungen erfüllen das vorab festgelegte Kriterium Residuum<10⁻¹⁰ und Abstand<10⁻³ zum Original. Tatsächlich liegen die Abstände bei 1.063e-06…6.913e-06, die Residuen bei 6.402e-16…7.342e-13. Die größten Eigenwertbeträge liegen auch an den verfeinerten Punkten strikt unter1. Nach dem vorab gewählten Nah-an-eins-Kriterium |ρ−1|<10⁻⁴ ist keiner der acht Punkte grenzwertig. Es gibt auch keine ReLU-Knicknähe: das kleinste absolute erste MLP-Preaktivierungselement am Referenzpunkt ist mindestens 0.071767, weit oberhalb10⁻⁸.

**epistemic_status: inference**

Für einen tatsächlichen differenzierbaren lokalen Fixpunkt würde ρ<1 lokale lineare asymptotische Stabilität implizieren. Hier sind sehr nahe numerische lokale Lösungen mit klar innerhalb des Einheitskreises liegenden Eigenwerten nachgewiesen, aber keine exakte Existenz durch Intervallarithmetik oder symbolische Rechnung. Die Kombination aus kleinem unabhängig verifiziertem Residuum, spektralem Abstand zur1 und nichtlinearer Rückkehr der getesteten Pulse stützt lokale Stabilität stark. Diese Evidenz ist präziser als „GPU32 bewegt sich nicht mehr“.

σmax liegt bei etwa1,04462>1, obwohl ρ≈0,98067<1. Nichtnormale transiente Verstärkung bleibt damit für passende Richtungen möglich. Die drei vorgegebenen Pulsrichtungen sind keine vollständige Suche über alle Richtungen; aus ihrer Rückkehr folgt weder globale Kontraktion in jedem Schritt noch ein beliebig großer stabiler Einzugsbereich.

![Lokale Spektren, Residuen und Präzisionsvergleich](03_spectra_roots_and_precision.png)

## 5. Erholung nach256 Updates

**epistemic_status: observation**

Jede Zelle zeigt das **mittlere R_D(256) über acht Organismen**; in Klammern die Anzahl mit starker Synchronisation über193…256, Nenner8. Mediane, SD, Spannweiten und absolute Abstände sind vollständig in den Einzel- und Aggregat-TSVs enthalten.

| Bedingung | FROZEN | REPLAY | FULL |
|---|---:|---:|---:|
| P 0.10 plus | 0.000471737 (8/8) | 0.000471737 (8/8) | 2.84604e-05 (8/8) |
| P 0.10 minus | 0.000487271 (8/8) | 0.000487271 (8/8) | 3.15003e-05 (8/8) |
| O2 0.10 plus | 0.0033689 (0/8) | 0.0033689 (0/8) | 0.000129756 (8/8) |
| O2 0.10 minus | 0.00297305 (0/8) | 0.00297305 (0/8) | 9.81304e-05 (8/8) |
| OR 0.10 plus | 0.00357552 (8/8) | 0.00357552 (8/8) | 6.69205e-05 (8/8) |
| OR 0.10 minus | 0.00379077 (8/8) | 0.00379077 (8/8) | 7.82229e-05 (8/8) |
| P 0.40 plus | 0.000460996 (8/8) | 0.000460996 (8/8) | 5.95477e-06 (8/8) |
| P 0.40 minus | 0.000502998 (8/8) | 0.000502998 (8/8) | 6.99701e-06 (8/8) |
| O2 0.40 plus | 0.00407244 (0/8) | 0.00407244 (0/8) | 0.000151238 (8/8) |
| O2 0.40 minus | 0.0024447 (0/8) | 0.0024447 (0/8) | 9.33094e-05 (8/8) |
| OR 0.40 plus | 0.00326711 (8/8) | 0.00326711 (8/8) | 6.3488e-05 (8/8) |
| OR 0.40 minus | 0.00407896 (8/8) | 0.00407896 (8/8) | 9.60756e-05 (8/8) |

Bei256 synchronisieren nach diesem Fensterkriterium FROZEN64/96, REPLAY64/96, FULL96/96 Pulstests. **Alle96 Endwerte** jedes Modus liegen zwar bereits unter0,01; bei O2-FROZEN/REPLAY lagen jedoch frühere Werte des vorgeschriebenen Endfensters noch darüber. Keines dieser Verhältnisse darf als96 unabhängige Organismen interpretiert werden: Die Stichprobe umfasst acht Ausgangsorganismen, Bedingungen sind innerhalb jedes Organismus gepaart.

Der Anfangsabfall wurde vorab als g=−ln(R16)/16 definiert; er ist positiv bei anfänglicher Abnahme. In GPU32 reichen die individuellen Werte über alle Modi und Bedingungen von 0.044850 bis 0.238964 pro Update. Das ist ein deskriptives Intervall, keine allgemeine Lyapunov-Exponentenschätzung. R1,R16 und g sind für jeden Einzelfall archiviert.

FROZEN und REPLAY sind in der gesamten GPU32-Basismessung und Verlängerung **bitgleich**. Die vier Kontrollnachbarn liefern dort numerisch dieselben Werte. In float64 muss das nicht exakt gelten: der größte absolute Unterschied der beiden zentralen Zeitreihen bis256 ist 6.076e-06, weil die ungestörte mathematische Referenz geringfügig nachrelaxiert. Die gepaarten Antwortkurven und die Schlussfolgerung bleiben praktisch gleich; Gleichheit wurde gemessen, nicht vorausgesetzt.

![Alle zwölf Erholungsverläufe](01_recovery_curves.png)

![256-Schritt-Endwerte und vollständige Geweberückkehr](02_residuals_and_whole_tissue.png)

Bei256 ist die starke relative Synchronisation noch nicht dasselbe wie absolute mikroskopische Rückkehr. Nur21/96 FULL-Paare in float32 erfüllen bereits **gleichzeitig** den D-Abstand≤10⁻⁵ und das Ganzgitter-RMS≤10⁻⁶ im gesamten letzten32er-Fenster; in float64 sind es16/96. Diese Differenz liegt nahe einer festgelegten numerischen Grenze und wird nicht als mechanistischer Präzisionseffekt interpretiert. FROZEN/REPLAY erfüllen die strengere zentrale Nähe bei256 noch in keinem Fall.

## 6. Vorab ausgewählte Verlängerungen und absolute Residuen

**epistemic_status: observation**

Für jede der sechs ε=0,40-Bedingungen erfüllt bei1.024 jeder Modus bei **8/8 Organismen** das Synchronisations-, zentrale Nähe- und Ruhe-Kriterium. FULL erfüllt zusätzlich die vollständige Gewebenähe in sämtlichen48 Fällen. Die folgende Tabelle zeigt die Endwertspannweiten über die48 verlängerten Fälle, nicht über nachträglich ausgewählte Bestfälle.

| Präzision | Modus | absolute D-Distanz min…max | normiertes R_D min…max | größtes Ganzgitter-RMS am Ende |
|---|---|---:|---:|---:|
| float32 | FROZEN | 7.2021e-07…7.3708e-06 | 1.8005e-06…1.8427e-05 | 7.6779e-08 |
| float32 | REPLAY | 7.2021e-07…7.3708e-06 | 1.8005e-06…1.8427e-05 | 7.6779e-08 |
| float32 | FULL | 1.1071e-06…7.7702e-06 | 2.7678e-06…1.9425e-05 | 3.2504e-07 |
| float64 | FROZEN | 5.9566e-11…5.4922e-10 | 1.4891e-10…1.373e-09 | 5.721e-12 |
| float64 | REPLAY | 5.9566e-11…5.4912e-10 | 1.4892e-10…1.3728e-09 | 5.72e-12 |
| float64 | FULL | 4.1039e-13…6.1164e-12 | 1.026e-12…1.5291e-11 | 1.0344e-11 |

Bei FROZEN und REPLAY ist die außerhalb von D vorgeschriebene Umgebung innerhalb eines Puls-Kontroll-Paares identisch; die gesamte Paardifferenz liegt definitionsgemäß in D. Bei FULL können auch andere Zellen Unterschiede tragen, weshalb dessen vollständiges Gitter separat geprüft wird. Eine kleine D-Distanz alleine hätte dafür nicht genügt.

Die float32-Endwerte zeigen kleine Plateaus und Fluktuationen, die in float64 weitgehend verschwinden. Bei den vorab definierten Abstandsdeskriptoren wird in der Basismessung kein R-Anstieg>10⁻⁵ registriert; kleine sichtbare Rundungsfluktuationen am Ende sind davon ausdrücklich zu unterscheiden. Lokale Maxima/Minima des Abstands mit festgelegter Prominenz werden in der TSV dokumentiert, nicht als Nachweis eines periodischen16D-Orbits ausgegeben. Ein monoton kleinerer Abstand würde umgekehrt Oszillation einzelner Komponenten nicht logisch ausschließen.

Die48 Low-Dose-Fälle enden weiterhin bei256; zu ihrer späteren absoluten Rückkehr wird keine zusätzliche Behauptung gemacht. Die lineare Stabilitätsevidenz und die beobachtete Rückkehr der höher dosierten, verlängerten Pulse werden davon getrennt berichtet.

## 7. Sichtbare Figur und gleiches mikroskopisches Ziel

**epistemic_status: observation**

In allen gespeicherten Zeiten, Modi, Präzisionen und Pulsbedingungen bleibt das **vollständige576-Pixel-F exakt korrekt**, ebenso seine Kontrollen. Kein falsch schwarzer oder falsch weißer Pixel wurde beobachtet. Für FROZEN ist das Außengewebe statisch, für REPLAY folgt es der vorgegebenen Kontrolle, für FULL wurde die echte vollständige dynamische Figur geprüft. Die Masken sind für jeden Zeitpunkt verlustfrei als Bits archiviert.

Bei256 ist die sichtbare Robustheit daher wesentlich weiter als die absolute16D-Rückkehr. In den verlängerten Fällen kehren D und bei FULL das gesamte Gewebe anschließend in enge numerische Nähe ihrer eigenen ungestörten Trajektorie zurück. Es wird weder Rückkehr zu **exakt denselben float32-Bytes** noch zu exakt dem ursprünglichen, in float64 leicht nachrelaxierenden t=10.000-Zustand behauptet.

![Räumliche Restunterschiede und sichtbare Maskenprüfung](04_spatial_and_phenotypic_recovery.png)

**epistemic_status: inference**

- **A — Lokale stabile Fixpunktstruktur:** klar numerisch gestützt. Feste Nachbarn reichen für die Rückkehr der getesteten endlichen Pulse; FULL beschleunigt sie.
- **B — Stabilität ausschließlich durch dynamisches Feedback:** hier nicht gestützt. D ist im späten festen Umfeld gerade nicht lokal instabil; die größten Eigenwertbeträge bleiben unter1.
- **C — Verschiedene mikroskopische stationäre Endpunkte:** keine belastbare Evidenz aus diesen Versuchen. Kleine float32-Restunterschiede sind stark präzisionsabhängig; in float64 liegen die verlängerten Pulse sehr nahe ihrer Kontrolle. Unterschiedliche letzte Bits werden nicht als unterschiedliche biologische Attraktoren interpretiert.
- **D — Sichtbare, aber zunächst unvollständige mikroskopische Erholung:** bei256 zutreffend und für nicht verlängerte Bedingungen nur bis dahin beobachtet. Für die sechs verlängerten Bedingungen ist die Rückkehr bei1.024 deutlich weiter fortgeschritten; daraus folgt keine universelle Behauptung für beliebige Pulse oder Zeiten.

Ein mathematisch exakter globaler Gewebefixpunkt und dessen vollständiges9216×9216-Spektrum wurden nicht bestimmt. Die lokalen16×16-Befunde und die finite vollständige Geweberückkehr beantworten unterschiedliche Teile der Frage.

## 8. Vergleich mit Tasks29,30 und31

**epistemic_status: observation**

Task29 fand bei globalt=48 an D0/96 starke lokale Synchronisation bisτ64 bei festen Nachbarn und erhebliche Kontrollbewegung. Task30 fand bei gleichem frühen Ausgangszeitpunkt kleinere Full-Endabstände als Replay in96/96 Paaren, ohne starken Erfolg bis64. Task31 zeigte späteren Stillstand im float32-Rundungsbereich und keinen sichtbaren Ausfall bis100.000. Task32 ergänzt nun lokale Spektren und Rückkehr im späten Zustand.

**epistemic_status: inference**

Die Unterschiede sind vereinbar mit einer frühen internen Relaxationsphase und späterer lokaler Stabilisierung. Es ist aber **kein gepaarter kausaler Alterseffekt**: Tasks29/30 verwenden Task25-Initialisierungen, Task32 verwendet andere Task31-Seeds; zudem unterscheiden sich die Erholungshorizonte. Auch im aktuellen späten Versuch ergeben die ersten64 Schritte nach dem strengen49…64-Kriterium nur0/96 FROZEN-,0/96 REPLAY- und32/96 FULL-Erfolge. Ein kurzes Fenster allein hätte die lokale späte Stabilität somit weiterhin unvollständig beschrieben.

**epistemic_status: speculation**

Eine Zustandsabhängigkeit des lokalen Stabilitätsspektrums könnte die frühe und späte Dynamik verbinden. Eine allgemeine Entwicklung eines globalen Attraktors, ein Potential oder ein universeller Mechanismus kollektiver Morphogenese werden daraus nicht rekonstruiert. Dafür fehlen hier passende globale Spektren und ein streng kohortengepaarter Altersvergleich.

## 9. Audit und Abschluss

**epistemic_status: observation**

`plan.json` wurde vor allen neuen Erholungsverläufen geschrieben. Die einzige Erweiterung folgte exakt der vorab archivierten Regel; keine neuen Richtungen, Dosen, Organismen oder weiteren Horizonte nach Resultatsicht. Primäre Ausgangszustände unverändert, nur der vorgesehene einmalige Puls. Keine neue PCA, kein Training, keine Winkeländerung, keine Parametergradienten.

Ausführung: physischeGPU1, `CUDA_VISIBLE_DEVICES=1`, deterministische PyTorch-Algorithmen, TF32aus, `CUBLAS_WORKSPACE_CONFIG=:4096:8`; CPU für lokale Ableitung und Newton-Diagnostik. Basiskohorte pro Präzision: acht Organismen×drei Modi×(eine Kontrolle+zwölf Pulse); verlängert wurden sechs Pulse plus die Kontrollen je Modus. Präzisionsvalidierung ist ausdrücklich eine zweite, identisch initialisierte Rechnung und keine unabhängige Kohorte. Laufzeit einschließlich Speicherung und lokaler Diagnostik: **{run['elapsed_seconds']:.3f}s**. Keine fehlgeschlagenen oder unvollständigen wissenschaftlichen Läufe.

Unabhängige Verifikation prüft alle gespeicherten lokalen Frozen-/Replay-Übergänge algebraisch in NumPy, alle vorhandenen benachbarten Vollgitter-Snapshots und Endpunkt-Updates, die analytischen Jacobians, Rootresiduen, Pulsidentität, Regel der Verlängerung, Maskenbits und Normierung. Sie erzeugt keine weiteren verketteten Rollouts. Größter analytischer Jacobianfehler32/64: {v['analytic_Jacobian_max_error32']:.4g}/{v['analytic_Jacobian_max_error64']:.4g}; größtes unabhängig berechnetes Rootresiduum: {v['root_residual_numpy_max']:.4g}. `verification.json` enthält die Fehler je Stufe. Die Originalmanifeste von Tasks20…31 wurden mit insgesamt **{source_count} Einträgen** geprüft; sämtliche Originaldateien sind unverändert.

Vollständige zentrale16D-Zeitreihen, alle sichtbaren Masken, Ganzgitter- und räumliche Abstände, Kontrollnachbarn, ausgewählte Vollzustände, Eigenwerte, Seedprovenienz und vier Abbildungen sind archiviert. Lokaler Ordner und Serverkopie `/home/claus/projects/SymmetricMorpho/32_Late_Fixed_Points_and_Collective_Stabilization` stimmen per SHA-Manifest überein. Task32 endet hier ohne automatische Folgeaufgabe.
