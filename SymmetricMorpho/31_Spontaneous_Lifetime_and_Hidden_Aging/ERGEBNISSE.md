# Task31 — Spontane Lebensdauer und verborgene Alterung

**epistemic_status: observation**

Alle **64/64 unabhängigen Initialisierungen** bildeten das vollständige F einschließlich des weißen Hintergrunds und blieben anschließend bis zum globalen Schritt **t=100.000 ohne einen einzigen sichtbaren Fehler**. Es wurden keine Schäden, Pulse oder sonstigen Eingriffe gesetzt.

Die 16D-Zustände verändern sich nach der sichtbaren Formbildung zunächst noch deutlich. Ihre zeitliche Aktivität klingt danach stark ab und liegt spät im Bereich sehr kleiner float32-Änderungen. Ein spontaner phänotypischer Zerfall wurde im beobachteten Fenster nicht gefunden.

**epistemic_status: inference**

Alle 64 Lebenszeiten sind **rechtszensiert**; weder eine unendliche Lebensdauer noch asymptotische Stabilität folgen daraus. Ein medianer Ausfallzeitpunkt ist nicht bestimmbar. Mangels Ausfällen lässt sich auch kein altersabhängiger Anstieg des Ausfallrisikos oder reproduzierbarer Ausfallvorläufer feststellen.

## 1. Originalmodell und exakt reproduzierbare Initialisierung

**epistemic_status: observation**

Verwendet wurde ausschließlich Task20-F-R1, `SteerableNCA('B')`, ausgewähltes Update2500, `runs/R1/best.pt`. SHA-256:

`09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`

Architektur und Gleichungen sind unverändert: 24×24-Torus,16 Kanäle, vier kardinale Nachbarn, MLP64→64→17 mit ReLU, h_next=4·tanh((h+0,2·delta_h)/4), linearer Readout, schwarz genau bei Logit>0. Homogene Orientierung0°; VarianteB gibt θ unverändert zurück. Keine stochastischen Update-Masken, keine Trainingsschritte, keine Gewichtsänderung.

Die originale Funktion `initial(1,'cuda','fixed',rng)` wird je Organismus mit eigenem CUDA-Generator verwendet: Hintergrund 0,05·N(0,1) in allen576×16 Komponenten, zufällige einzelne Seedposition, dort +2 ausschließlich in den ersten vier Kanälen. Die 64 archivierten Datenseeds sind **310000…310063**. `organisms.json` enthält je ID die Datenseed, absolute Seedposition und SHA-256 des absoluten sowie des seedrelativen Anfangsgitters; `seeds.json` archiviert die vollständige Kohorte vor Ausführung.

Das Anfangsgitter wird einmal anhand der ursprünglichen Seedposition in seedrelative Koordinaten gebracht. Zielpose bleibt0°. Ein Original-Vollgitterschritt auf absolutem und auf kanonischem Gitter stimmt nach Rückabbildung **bitgenau** überein. Die Zielmaske enthält20 schwarze und556 weiße Zellen; beide Klassen werden bei jedem Schritt geprüft. Der Seed selbst ist eine weiße Zielzelle. Für die Abbildungen wird der bereits kanonische Torus lediglich zum sichtbaren Zentrum umgebrochen; die numerischen Daten bleiben unverändert.

| Kopierte Originaldatei | SHA-256 |
|---|---|
| `model.py` | `e252b5c6f197e5d5ad85c088799d9f36b01e0074b39a5988a146a396ef0fa2a5` |
| `protocol.py` | `7be990d6a750095cd7024882425413d066295eaddc8b35bd8c631fdea22925ad` |
| `targets.py` | `9955d4a1f80c05c8483bf2ae692ddd752965b103843f3f939e3ed3f1dd5595e8` |

## 2. Formationsbedingung, Zeitursprung und Zensierung

**epistemic_status: observation**

Erfolgreiche Formation ist der erste Zeitraum mit **16 aufeinanderfolgenden vollständig korrekten 576-Pixel-Masken**. Anfang und Ende dieses Zeitraums werden getrennt notiert. Der Zeitursprung der Lebensdauer ist das Ende, also der Bestätigungszeitpunkt. Als Ereignis zählt der erste spätere Schritt mit irgendeinem falsch schwarzen **oder** falsch weißen Pixel.

Die Formationszeiträume beginnen bei t=27…29 und enden mit Bestätigung bei t=42…44. Formationsfehlschläge: **0/64**; aus der Lebensdaueranalyse ausgeschlossene ungebildete Organismen: **0**. Jeder einzelne Verlauf, einschließlich Formationszeitraum, Ereignisstatus und Zensierungsalter, steht in `lifetimes.tsv`; es gibt keine Auswahl nach Erfolg und keine unklaren verlorenen Läufe.

| Erreichte globale Grenze | gebildet | spontane Ausfälle seit Bestätigung | intakt / gebildet | ungebildet |
|---:|---:|---:|---:|---:|
| 10000 | 64 | 0 | 64/64 | 0 |
| 100000 | 64 | 0 | 64/64 | 0 |

Am Schluss liegen die Zensierungsalter bei **99956…99958 Updates nach Bestätigung**, nicht bei exakt100.000 Lebenszeitschritten. Es sind untere beobachtete Lebensdauergrenzen, keine gemessenen Ausfallzeiten. Ein Ausfall nach dem Beobachtungsende bleibt möglich.

![Überleben und Formationszeiten](01_survival_and_formation.png)

## 3. Kaplan–Meier, Heterogenität und Fehlerorte

**epistemic_status: observation**

Die Kaplan–Meier-Schätzung bleibt im gesamten beobachteten Altersbereich bei1, alle64 Organismen werden rechtszensiert. Der Median wird nicht erreicht und als **nicht bestimmbar** (`null`) ausgegeben. Unterschiede zwischen Seeds sind bei Formation und früher versteckter Dynamik messbar; eine Streuung tatsächlicher Lebensdauern kann ohne Ausfälle nicht geschätzt werden. Es wird kein exponentielles oder anderes parametrisches Lebensdauermodell angepasst.

Ohne erste Fehler gibt es keine empirische Verteilung von Fehlerorten oder False-Positive-/False-Negative-Typen. Ebenso sind Persistenz, Reparatur und Ausbreitung nach einem ersten Fehler **nicht anwendbar**, anstatt künstlich als erfolgreiche Reparaturen gezählt zu werden. Der vorbereitete Nachbeobachtungszeitraum wäre64 Schritte lang, an der Endgrenze ausdrücklich verkürzt. Ereignisdateien mussten in diesem Versuch nicht angelegt werden.

![Zielmaske und nicht beobachtete erste Fehler](02_first_error_map.png)

**epistemic_status: inference**

Die bei null Ereignissen formal degenerierten Greenwood-Grenzen von1 dürfen nicht als Sicherheit einer Überlebenswahrscheinlichkeit von100% verstanden werden. Als ergänzende, nachträglich ausgewiesene endliche Stichprobenbeschreibung beträgt die **exakte einseitige95%-Binomial-Untergrenze** für Überleben bis zum gemeinsamen vollständig beobachteten Alter von **99956** Updates:

0,05^(1/64) = **95.427%**.

Diese Aussage bezieht sich auf die Verteilung der hier verwendeten unabhängigen Initialisierungen mit diesem festen Modell, Gerät und Rechenprotokoll. Sie garantiert weder das Schicksal eines einzelnen Organismus noch Überleben bis zu einer Million Schritte oder für unbegrenzte Zeit. Die unabhängige Stichprobe umfasst64 Organismen, nicht6,4Millionen Organismus-Updates und auch nicht Milliarden Pixelvergleiche.

## 4. Verborgene Dynamik trotz perfekter sichtbarer Form

**epistemic_status: observation**

Die folgenden Auswertungen sind deskriptiv über die gesamte intakte Kohorte. Sie ersetzen keine ausfallbezogene Alterungsanalyse. In den Zeitkurven ist die gemeinsame Achse die Kalenderzeit seit Initialisierung. Der Driftbezug ist je Organismus sein eigener zentral gespeicherter vollständiger Zustand bei Bestätigung. Komponenten-RMS = euklidische Norm / √(16×Zellzahl); Regionen: alle576,20 schwarze und556 weiße Zielzellen.

| Kalenderzeit t | mittleres Komponenten-RMS pro Update, ganzes Gitter | größter individueller Wert | mittlere Drift ab Bestätigung |
|---:|---:|---:|---:|
| 64 | 0.00377913 | 0.00393679 | 0.156558 |
| 256 | 5.39045e-05 | 5.75796e-05 | 0.201426 |
| 1000 | 1.37748e-08 | 1.63298e-08 | 0.201352 |
| 10000 | 1.76397e-10 | 1.75655e-09 | 0.201352 |
| 50000 | 1.72892e-10 | 1.93756e-09 | 0.201352 |
| 100000 | 1.83991e-10 | 1.78335e-09 | 0.201352 |

Bei t=100.000 beträgt die mittlere Drift ab Bestätigung für schwarze Zielzellen **0.371794**, für weiße Zielzellen **0.192421** Komponenten-RMS. Die frühe innere Umordnung betrifft also auch korrekt weißen Hintergrund. Der Abstand zum frühen gemeinsamen Zeitpunkt t=64 beträgt am Ende über das ganze Gitter je Organismus 0.072324…0.081454 Komponenten-RMS.

Im spät abgetasteten Fenster t≥10.000 ist das größte individuelle Ganzgitter-Schritt-RMS **2.56025e-09**. Zwischen den gespeicherten Vollzuständen bei65.536 und100.000 ist die größte Änderung einer einzelnen Komponente **1.72853e-06**; bei 22/64 Organismen sind diese beiden gespeicherten Gitter bitgleich. Solche einzelnen bitgleichen Zeitpunkte beweisen weder Gleichheit aller Zwischenzustände noch einen mathematischen Fixpunkt. Kleine lokale Änderungen um float32-Rundungseinheiten ergeben nach Mittelung über9216 Komponenten RMS-Werte weit unter10⁻⁷; dies bedeutet keine höhere Präzision der Einzelkomponenten.

![Interne Drift, Aktivität und Readout-Margen](03_hidden_dynamics_and_margins.png)

Die korrekte vorzeichenbezogene Logit-Marge ist bei schwarzen Zielpixeln Logit, bei weißen −Logit. Der kleinste Wert über **alle Pixel, alle Organismen und jeden Schritt ab ihrer individuellen Bestätigung** ist **3.505351**. Am Ende liegen die individuellen Mindestmargen bei 3.51511884…3.51512027. Es wird kein allmähliches Erreichen der sichtbaren Fehlerschwelle0 beobachtet. Die Kurve enthält eine frühe Änderung der Margen und ein späteres Plateau; ein Rückgang von einem frühen Maximum ist allein kein Alterungsnachweis. Diese Marge ist in Logit-Einheiten angegeben, kein geometrischer Abstand im16D-Raum.

Die räumliche Übersicht vergleicht t=64 mit dem Ende. Sie umfasst alle korrekt weißen Zellen und zeigt das echte F in seedzentrierter Darstellung; die beiden Margenbilder verwenden dieselbe Farbskala. Da keine zukünftigen Fehlerorte vorhanden sind, wird keine Lokalisation eines vermeintlichen Ausfallvorläufers behauptet.

![Räumliche interne Umlagerung und Margen](04_spatial_hidden_drift.png)

## 5. Bedingte Frühe-/Mittel-/Spätlebensanalyse

**epistemic_status: observation**

Der prospektive Plan verlangt mindestens acht spontane Ausfälle für eine sinnvolle ausfallbezogene Analyse. Beobachtet wurden0. Damit gibt es keine definierbare Mitte oder Spätphase relativ zum ersten Fehler, keine ausfallbezogenen Fall-Kontroll-Paare und keinen Grund, einen gemeinsamen PCA-Vergleich dieser Phasen zu berechnen. **Es wurde keine PCA angepasst.** Die gespeicherten16 frühen postbestätigten Zustände pro Organismus dienen der Nachvollziehbarkeit; die unbenutzten Spätfenster sind ausdrücklich NaN. Es existieren keine ausgeschlossenen „zu kurzlebigen“ Ausfallfälle, sondern gar keine beobachteten Fälle.

**epistemic_status: inference**

Statistisches Altern als altersabhängig steigendes Ausfallrisiko ist mit diesen Daten nicht identifizierbar. Eine fortschreitend schwächere dynamische Stabilität wurde ebenfalls nicht gemessen; es wurden weder Teststörungen noch neue Stabilitätsterme eingeführt. Das deutliche Abklingen interner Aktivität ist mit numerischer Annäherung an einen stationären Bereich vereinbar. Das ist eine begrenzte Interpretation der beobachteten Zustände, kein Nachweis einer asymptotischen Attraktoreigenschaft im kontinuierlichen mathematischen Modell.

**epistemic_status: speculation**

Eine „Flussbett“-Dynamik mit transversaler Anziehung und langsamer Längsbewegung bleibt eine mögliche mechanistische Vorstellung, wird hier aber nicht rekonstruiert oder nachgewiesen. Auch ein sehr später Zerfall jenseits der Beobachtungsgrenze ist nicht ausgeschlossen. Der vorliegende Lauf liefert dafür jedoch keine beobachteten Vorläufer und keinen positiven Altersbefund.

## 6. Rechenaufwand, Stoppentscheidung und Verifikation

**epistemic_status: observation**

Zunächst10.000 Updates, dann aufgrund null Ausfällen wie vorab festgelegt auf100.000 verlängert. Die vorab definierte optionale Millionengrenze setzte eine projizierte Laufzeit von höchstens900Sekunden voraus. Die gemessene Prognose lag bei etwa25Minuten. Claus entschied im Chat ausdrücklich **„Bei100.000Schritten abschließen“** (Originalwortlaut mit Abständen: `Bei 100.000 Schritten abschließen`); `observation_limit.json` archiviert diese Entscheidung. Eine Million Schritte wurde nicht berechnet.

Ausführung auf physischer GPU1 des Research-PCs (`CUDA_VISIBLE_DEVICES=1`, innerhalb des Prozesses cuda:0), NVIDIA GeForce GTX TITAN X. PyTorch2.5.1+cu118, float32, deterministische Algorithmen aktiviert, TF32 aus, cuDNN-Benchmark aus, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Das autonome Modellupdate hat nach der Initialisierung keine Zufallsaufrufe; Determinismus ist an den dokumentierten Einstellungen und dieser Umgebung gebunden. Identische Anfangszustände liefern im Kontrolltest bitgleiche erste Schritte. Sämtliche64 CUDA-Zufallsinitialisierungen wurden bei der Verifikation erneut bytegenau reproduziert; dies erzeugte keine weiteren NCA-Verläufe.

Laufzeit einschließlich Speicherung: **155.156s**,64×100.000 deterministische Organismus-Updates, kein unvollständiger Lauf. Keine Gewichte, Winkel oder Originaldateien verändert. Alle Original-SHA-Manifeste von Tasks20…30 wurden geprüft: **532 Dateieinträge**. Modelldateien sind bytegleich zum Original, Parametergradienten blieben leer.

Kompakte Datenhaltung: Fehleranzahl, kleinste Marge und deren Ort für jeden Schritt; verborgene Zusammenfassungen bis256 bei jedem Schritt, danach alle10 bis10.000 und alle100 bis100.000. Vollzustände nur bei0, Zweierpotenzen und erreichten Horizonten sowie in den kurzen Frühfenstern; kein dichtes Vollgitterarchiv für alle Zeiten. Die ursprünglichen Beobachtungen benötigen insgesamt ungefähr74MiB statt etwa236GB für dichte float32-16D-Gitter aller Schritte. Abtastung der versteckten Zusammenfassungen ändert nichts an der **lückenlosen Fehlerkontrolle in jedem Schritt**.

Unabhängige NumPy-Prüfung der ersten beiden gespeicherten Originalupdates: maximaler Fehler **5.098e-07**. Unabhängige doppelt genaue Readoutprüfung aller gespeicherten Vollgitter: maximal **3.855e-06**. Alle Kontrollmasken, Margen und Minimumorte stimmen mit den entsprechenden Traceeinträgen überein; Formations- und Zensierungszeiten wurden aus den lückenlosen Fehlerlogs neu bestimmt. Weil kein unerwarteter Fehler auftrat, war keine ereignisspezifische Geräte-/Präzisionsdiagnostik erforderlich. Der Code enthält diese Kontrollen für den Ereignisfall; daraus wird kein hypothetischer Befund abgeleitet.

Alle64 Einzelwerte, seeds, Originalgewichte-Provenienz, Programme, kompakten Arrays, vier Abbildungen und Prüfungen liegen in diesem Ordner und auf dem Research-PC unter `/home/claus/projects/SymmetricMorpho/31_Spontaneous_Lifetime_and_Hidden_Aging`. `manifest.sha256` schützt den Lieferumfang. Mit der vereinbarten Grenze100.000 ist Task31 abgeschlossen; keine automatische Verlängerung oder Folgeaufgabe.
