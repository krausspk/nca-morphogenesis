# Task33 — Hintergrund ohne Seed und Ausbreitung der Seedwirkung

## Kernergebnis

**epistemic_status: observation**

Ohne Seed entstehen in **keinem der 64 Hintergründe** bis t=10.000 schwarze Pixel. Der anfangs intern stark aktive Hintergrund entwickelt sich zu einem nahezu räumlich homogenen weißen Zustand. Mit dem einmaligen Originalmarker bilden dagegen **64/64 gepaarte Kopien** das vollständige F. Der erste schwarze Pixel erscheint immer bei **t=2 an (0,+1)**; die erste vollständig richtige 576-Pixel-F-Maske bei **t=26…29**.

Der verborgene Einfluss ist schon bei **t=1 richtungsabhängig**, also bevor eine binäre Änderung sichtbar ist. Er bleibt an allen geprüften Zeiten **exakt null außerhalb des periodischen Manhattan-Kausalkegels d_T≤t**. Im späten float32-Zustand liegen576/576 Zellen über D≥10⁻⁶,395 über D≥10⁻³ und175 über D≥0,1. **375 Zellen bleiben in beiden Zweigen weiß und besitzen trotzdem einen verborgenen Effekt ≥10⁻³.**

**epistemic_status: inference**

Der Seed reorganisiert ein ohnehin intern relaxierendes Gewebe; er wird hier nicht erst in einen bereits fertigen ruhenden Hintergrund eingeführt. Verborgener Einfluss, linearer Logit-Effekt und sichtbare Schwellenüberschreitung sind verschiedene Vorgänge. Die Asymmetrie ist früh im festen Orientierungsrahmen vorhanden und entsteht nicht erst mit dem sichtbaren F. Daraus folgen weder spontane Symmetriebrechung noch ein Shannon-Informationsmaß oder ein mathematischer Attraktorbeweis.

## 1. Modell, Kohorte und exakte Paarung

**epistemic_status: observation**

Originales Task20-F-R1, `SteerableNCA('B')`, ausgewähltes Update 2500. Checkpoint-SHA-256:

`09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`

Unveränderte Architektur und Regeln: 24×24-Torus,16 Komponenten je Zelle, vier kardinale Nachbarn,64D-Perzeption mit orientierungsrelativen Gradienten, konstantes θ=0°, linearer Logit-Readout. Ein Update ist genau ein Original-`model.step`; keine stochastischen Masken, keine Gewichtsänderung, kein Training und keine zusätzliche räumliche Vorgabe.

64 neue unabhängige Datenseeds **330000…330063**, je ein eigener `torch.Generator(cpu)`. Die unveränderte Funktion `initial(1,'cpu','fixed',rng,seeded=False)` erzeugt genau einen Hintergrund mit σ=0,05 und die ursprünglich gesampelte Seedposition. Dieser Hintergrund wird kopiert. Nur in `SEED` werden an dieser Position die ersten vier Komponenten um +2 erhöht. Die rekonstruierte Startbelegung stimmt bitweise mit dem Originalaufruf `seeded=True` überein. Alle übrigen Komponenten sind in beiden Zweigen bitgleich; die tatsächliche anfängliche Zell-L2-Differenz beträgt etwa 4, nicht 2.

Beide Zweige werden einmal identisch in Seedkoordinaten verschoben. Im ungesäten Zweig ist dieser Ursprung nur ein Referenzort zur Auswertung und kein Signal. Die Translation und die Original-Zielmaske wurden geprüft:20 schwarze,556 weiße Zellen; die Seedzelle selbst ist im fertigen F weiß. Ein Originalschritt vor/nach Translation sowie ein wiederholter identischer erster Schritt stimmen bitweise überein. Absolute Positionen, Hintergrund- und Seed-Hashes stehen in `organisms.json`; beide Startgitter sind archiviert.

GPU1 war bei der Ressourcenprüfung mit 97% ausgelastet. Der vollständige Task33-Lauf wurde daher auf dem Research-PC mit **zwei CPU-Threads, float32 und deterministischen PyTorch-Algorithmen** ausgeführt. Beide Zweige haben identische numerische Bedingungen. Die CPU-Zufallsfolge ist dokumentiert und wird nicht als bytegleiche CUDA-Kohorte früherer Aufgaben ausgegeben. Alle Vergleiche hier sind innerhalb der neuen 64 Paare; keine erfolgsbasierte Auswahl oder Ersatzinitialisierung.

## 2. Zeitfenster und gespeicherte Größen

**epistemic_status: observation**

Alle inneren16D-Felder und tatsächlichen Logits beider Zweige sind für **t=0…128 lückenlos** gespeichert. Dazu kommen vollständige Zwischen-/Spätzustände bei 160,192,256,384,512,768,1024,1536,2048,3072,4096,6144,8192,9999 und10.000. Die optionale gesäte Langzeitarm wurde ebenfalls bis 10.000 berechnet, ohne die frühe Speicherung einzuschränken.

Für **jeden** Schritt bis 10.000 sind beide Binärmasken, die schwarzen Pixelanzahlen, der vollständige F-Maskenfehler des gesäten Zweigs sowie die jeweils ersten Schwellenübertritte gespeichert. Die übrigen Zusammenfassungen sind bis 512 bei jedem Schritt und danach an den logarithmischen Checkpoints vorhanden. Späte Zwischenzustände wurden nicht fälschlich als dicht gespeicherte Vollfelder ausgegeben.

Einzelupdate-Normen am Zeitindex t≥1 bedeuten **h(t)−h(t−1)**. Der t=0-Eintrag ist ein undefinierter Platzhalter0 und wird nicht als Dynamikmessung interpretiert. Komponenten-RMS = Ganzgitter-L2/96; eine Zell-L2-Norm umfasst16 Komponenten. Logit-Einheiten werden getrennt davon berichtet. Kanalweise Mittel und Varianzen bleiben vollständig in den NPZ-Daten erhalten; `units.json` dokumentiert die Konventionen.

## 3. Autonomer Hintergrund: anfangs aktiv, später nahezu homogen weiß

**epistemic_status: observation**

Die folgende Tabelle zeigt Kohortenmittel, außer der letzten Spalte (kleinste Weiß-Marge über alle 64 Gitter). V_h ist die räumliche Varianz nach Abzug des16D-Kanal-Mittelwerts. ||μ||₂ ist die Norm dieses Mittelwerts je Realisierung, anschließend über 64 gemittelt.

| t | mittleres V_h | mittleres ||μ||₂ | Einzelupdate-Komponenten-RMS | kleinste Weiß-Marge |
|---:|---:|---:|---:|---:|
| 0 | 0.00249312 | 0.00809423 | nicht definiert | 0.659899 |
| 1 | 0.00251977 | 0.104864 | 0.027509 | 0.644845 |
| 4 | 0.00277556 | 0.466718 | 0.0339055 | 0.880896 |
| 16 | 0.00402092 | 3.73599 | 0.114661 | 4.47996 |
| 32 | 0.00125275 | 8.69612 | 0.0293049 | 11.0659 |
| 128 | 3.6346e-07 | 9.16621 | 9.87618e-05 | 11.9031 |
| 512 | 2.04862e-14 | 9.16731 | 0 | 11.9037 |
| 10000 | 2.04862e-14 | 9.16731 | 0 | 11.9037 |

Die schwache räumliche Anfangsvarianz wächst zunächst etwas, bevor sie abklingt. Gleichzeitig bewegt sich der räumliche Mittelwert stark: ||μ||₂ wächst von ungefähr0,0081 auf9,1673. Ein weißer Readout bedeutet somit keinen Nullzustand des inneren Gewebes. Die Nachbar-Kovarianzen zeigen vorübergehende räumliche Korrelation; es wird daraus keine Korrelationslänge abgeleitet. Normierte Korrelationen werden bei V_h<10⁻¹² als undefiniert gespeichert, damit Rundungsreste nicht durch eine winzige Varianz dividiert werden.

Spät liegt V_h zwischen **1.8707e-14 und 2.22071e-14**. Alle ungesäten Einzelschritt-RMS am Ende sind0. Die gespeicherten ungesäten Vollgitter bei 512 und10.000 sind bitgleich. Innerhalb der float32-Arithmetik ist das ein klarer numerischer Stillstand; es ist kein Beweis für die exakte reellwertige NCA-Abbildung.

Die64 ungesäten Endfelder sind **nicht byteidentisch**:64 verschiedene Bitmuster bleiben erhalten. Ihre paarweisen Ganzgitter-Komponenten-RMS-Abstände betragen aber nur 1.8994e-07…2.15073e-07. Das entspricht nahezu demselben makroskopischen weißen Zustand mit winzigen numerischen Unterschieden, nicht nachgewiesenen verschiedenen morphologischen Endmustern.

Schwarze ungesäte Zellen: **0**; betroffene Realisierungen: **0/64**; schwarze Episoden: **0**. Der Episodenkatalog enthält deshalb nur seine Spaltenüberschrift. Ein fehlender erster Black-Pixel-Zeitpunkt wird als−1, also bis 10.000 nicht beobachtet, codiert. Es werden weder unendliche Ereignisfreiheit noch eine exakt verschwindende zukünftige Ausfallwahrscheinlichkeit behauptet.

![Autonome Hintergrunddynamik](01_background_dynamics.png)

Die Karten zeigen die **vorab bestimmte Realisierung 0** zu allen geforderten Zeitpunkten. Kanal0 ist eine direkte Komponente, das räumliche RMS verwendet alle 16 Komponenten, und der Readout ist der tatsächliche Logit. Es wird keine PCA an gemischten gesäten/ungesäten Daten angepasst. Alle Karten einer Zeile besitzen gemeinsame Farbgrenzen.

![Hintergrundkarten](02_background_maps.png)

## 4. Endliche kausale Antwort auf den Marker

**epistemic_status: observation**

Δh=h_SEED−h_NO_SEED, D_i=||Δh_i||₂. Δl=w·Δh wird aus den gespeicherten float32-Zuständen in float64 berechnet; der Bias fällt heraus. Die tatsächlichen beiden float32-Logits und Binärzustände sind separat archiviert. Ihre Differenz stimmt bis auf Rundung mit w·Δh überein; größte überprüfte Abweichung **3.277e-06**, unter der vorab angesetzten Toleranz10⁻⁵.

Der Ganzgitter-L2-Effekt wächst im Mittel von 4 bei t=0 auf **92.850916** bei 10.000; Komponenten-RMS=0.967197. Diese Norm fasst räumliche Ausbreitung und Verstärkung zusammen. Sie ist weder eine erhaltene Energie noch eine Menge übertragener Bits.

Der Anteil readout-orthogonaler **quadratischer** Normenergie wird als1−Σ_i(Δl_i)²/(||w||²Σ_i||Δh_i||²) berechnet. Bei Nullenergie wäre er undefiniert; dieser Fall tritt in der realen Paarkohorte nicht ein. Der Anteil beträgt anfangs **98.361%**, spät **38.448%**. Ein erheblicher Teil der verborgenen Seedantwort ist damit nicht direkt als linearer Readout ablesbar; daraus folgt keine informations- oder funktionstheoretische Bewertung dieser Komponenten.

![Karten der Seedantwort](03_seed_influence_maps.png)

Bei t=10.000 ergibt sich, in **jedem** der 64 Paare:

| Schwelle für Zell-L2 D | Zahl betroffener Zellen |
|---:|---:|
| ≥10⁻⁶ |576|
| ≥10⁻³ |395|
| ≥0,1 |175|

Der kleinste späte Zell-L2-Effekt ist 4.05881e-06, der größte 19.4966. Die sehr schwache Fernwirkung ist hinsichtlich numerischer Präzision vorsichtig zu behandeln. Bei der substanzielleren Schwelle10⁻³ sind181 Zellen praktisch schwächer betroffen als die gewählte Schwelle. „Das gesamte Gewebe verändert“ ist somit eine **schwellenabhängige** Aussage, kein Widerspruch zur räumlich begrenzten sichtbaren Figur.

375 Zellen haben D≥10⁻³ und sind **in beiden Zweigen weiß**. Zusammen mit den 20 schwarzen F-Zellen ergeben sie die 395 entsprechend betroffenen Zellen. Auch ein großer Logit-Effekt muss keine neue schwarze Zelle erzeugen: Ein zuvor stark negativer Logit kann sich erheblich ändern und weiterhin unter 0 bleiben. Alle556 weißen Zielzellen gehören zur vollständigen F-Morphologie, nicht zu einem wissenschaftlich ausgeschlossenen Außenraum.

![Normwirkung, Readout und sichtbare Antwort](06_hidden_effect_and_visibility.png)

## 5. Kausalkegel, operative Fronten und Torus

**epistemic_status: observation**

Die periodische Manhattan-Distanz ist d_T=min(r,24−r)+min(c,24−c) in kanonischen Koordinaten. Pro synchronem Originalupdate kann eine Zelländerung höchstens einen kardinalen Nachbarschritt weiterwirken. Über alle 64 Paare und alle noch nicht trivialen Kegelschnitte t=0…23 sind **Δh und Δl außerhalb d_T≤t exakt null**. Es gibt keine Ausnahme, die als Signal interpretiert werden müsste. Die vier float64-Präzisionsrekonstruktionen erfüllen denselben exakten Nulltest.

Die kinematische Obergrenze ist ein Gitter-Manhattan-Schritt pro Update. Sie ist von einer messbaren oder appreciablen Ankunft zu unterscheiden. Vorab festgelegte absolute Schwellen:10⁻⁶,10⁻³,0,1, getrennt in Zell-L2- und Logit-Einheiten. Alle Zell-Erstübertritte werden bei jedem Update bis 10.000 erfasst. Zusätzlich sind bitweise erste Nichtnull-Differenz und erster Binärmismatch gespeichert; diese Größen werden nicht gleichgesetzt.

Als Schalenfront gilt der erste Zeitpunkt, an dem mindestens ceil(Schalengröße/2) Zellen dieser Distanz ihre Schwelle irgendwann erreicht haben. Tabellen berichten auch den Anteil der 64 Paare, die diese Schalenbedingung erreichen; ein Median **unter erreichten Fällen** wird nicht als Median sämtlicher, teils nicht erreichter Fälle ausgegeben. −1 bedeutet im Beobachtungsfenster nicht erreicht, nicht Unmöglichkeit.

Folgende Werte sind bedingte Median-Frontzeiten, in Klammern Zahl erreichender Paare von 64:

| d_T | η=10⁻⁶ | η=10⁻³ | η=0,1 | kausal frühestens |
|---:|---:|---:|---:|---:|
| 1 | 1.0 (64/64) | 1.0 (64/64) | 1.0 (64/64) | 1 |
| 2 | 2.0 (64/64) | 2.0 (64/64) | 2.0 (64/64) | 2 |
| 4 | 4.0 (64/64) | 4.0 (64/64) | 7.0 (64/64) | 4 |
| 8 | 8.0 (64/64) | 12.0 (64/64) | 19.0 (64/64) | 8 |
| 11 | 13.0 (64/64) | 20.0 (64/64) | nicht erreicht (0/64) | 11 |
| 12 | 15.0 (64/64) | 24.0 (64/64) | nicht erreicht (0/64) | 12 |
| 16 | 24.0 (64/64) | 50.0 (64/64) | nicht erreicht (0/64) | 16 |
| 24 | 60.0 (64/64) | nicht erreicht (0/64) | nicht erreicht (0/64) | 24 |

Eine große Schwelle kann eine fernere Schale gar nicht in mindestens der Hälfte ihrer Zellen erreichen, obwohl ein kleiner Effekt angekommen ist. Die Ankunftszeiten hängen deshalb stark von der Schwelle ab. Ein einzelner konstanter Frontspeed wird nicht angepasst. Die radialen NPZ/TSV-Daten enthalten je Realisierung Schalenmittel, Median und90%-Quantil sowie die Streuung der 64 Realisierungen, ohne einzelne Zellen als unabhängige Stichproben zu zählen.

Auf dem24×24-Torus liegen kardinale Antipoden bei Abstand12; ab t=12 können gegenüberliegende Wege zusammenwirken. Der maximale periodische Manhattan-Abstand ist24; danach ist der reine Kausalkegeltest überall erfüllt. Auch eine Auswertung bei d≤11 kann zu **späten Zeiten≥12** bereits durch Umlaufwege beeinflusst sein. Die späten radialen Frontwerte sind daher keine Messung einer unendlich ausgedehnten Ebene.

![Radiale Effekte und schwellenabhängige Fronten](04_radial_and_arrival_fronts.png)

## 6. Richtungsasymmetrie vor Sichtbarkeit und F-Geometrie

**epistemic_status: observation**

Schon am ersten Nachbarupdate bei t=1 ist die Antwort asymmetrisch. Zu diesem Zeitpunkt ist in keinem Zweig ein schwarzer Pixel vorhanden. Die festen vier Richtungen beziehen sich auf u rechts und v oben:

| Richtung | mittleres D bei t=1, d=1 | mittlere ΔLogit bei t=1, d=1 |
|---|---:|---:|
| +u (rechts) | 0.558287 | 0.001853 |
| −u (links) | 0.977257 | 0.281280 |
| +v (oben) | 0.619506 | 0.832304 |
| −v (unten) | 0.371587 | 0.069169 |

Die größte anfängliche verborgene Normantwort liegt links, nicht an der Position der später ersten schwarzen Zelle. Der anfängliche Logit-Effekt ist dagegen am größten oben. Damit ist direkt sichtbar, warum die Norm des16D-Effekts und die schwarze Aktivierung verschiedene räumliche Prioritäten haben können.

Die drei vorab festgelegten gepaarten Tests bei t=1 vergleichen +u gegen−u, +v gegen−v und das horizontale gegen das vertikale Mittel. In allen64 Paaren hat jeder Kontrast dasselbe Vorzeichen. Die Unterschiede sind deutlich größer als die beobachteten numerischen Präzisionsfehler. Effektgrößen, Stichproben-SD, exakte zweiseitige Vorzeichentest-p-Werte und Holm-Korrektur für genau drei Tests sind vollständig archiviert:

| Kontrast | mittlere gepaarte D-Differenz | SD | Holm-p |
|---|---:|---:|---:|
| plus_u_minus_minus_u | -0.418970 | 0.032253 | 3.253e-19 |
| plus_v_minus_minus_v | 0.247919 | 0.017325 | 3.253e-19 |
| horizontal_mean_minus_vertical_mean | 0.272226 | 0.019892 | 3.253e-19 |

Die erste sichtbare Aktivierung liegt in allen64 Fällen bei **t=2, (u, v)=(0,+1)**, wie mit der Originalkonvention erwartet. Die vollständige F-Maske wird erstmals zwischen26 und29 Updates korrekt; die zusätzliche16-Schritt-Bestätigung endet zwischen41 und44. Kein Organismus wurde ausgeschlossen oder ersetzt. Der direkte lineare Readout erhält währenddessen das asymmetrische F-Muster, während die gesamte verborgene Normkarte räumlich breiter ist. Der Kontrast ΔLogit auf den 20 schwarzen Zielzellen gegenüber den 556 weißen und die deskriptive D-Templatekorrelation werden zeitlich berichtet; aus einem einzelnen positiven Kontrast wird kein objektiver „Geburtszeitpunkt“ eines versteckten F postuliert.

![Richtungsvergleiche](05_directional_anisotropy.png)

**epistemic_status: inference**

Die frühe Asymmetrie ist nicht erst ein Nebenprodukt schon schwarz gewordener Pixel. Sie ist bereits in der dynamischen Antwort des fest orientierten und auf ein gerichtetes F trainierten Regelwerks vorhanden. θ=0° und die unterschiedlichen g_x/g_y-Gewichte stellen einen bevorzugten Bezugsrahmen bereit. Dieses Design demonstriert daher **keine spontane Symmetriebrechung eines rotations- oder spiegelungssymmetrischen Ausgangsmodells**. Die genaue Zerlegung in einzelne Perzeptionsgewichte oder interne Schaltkreise wurde hier nicht kausal ablatiert.

## 7. Präzision, numerische Stationarität und Grenzen

**epistemic_status: observation**

Vorab ausgewählte IDs 0…3 wurden aus denselben float32-Startzuständen in float64 bis 128 rekonstruiert. Größter Unterschied einer gespeicherten Komponente gegenüber float32: **1.2207e-06**. Deshalb ist die unterste Schwelle10⁻⁶ nicht vollständig robust: Je Validierungspaar unterscheiden sich bei dieser Schwelle zwischen68 und77 versteckte Zell-Ankunftszeiten, beim Logit zwischen67 und81; unter beidseitig erreichten Zellen sind Verschiebungen bis 6 bzw.9 Updates vorhanden. Diese Schwelle wird als numerische Erkennungsoperation, nicht als präziser physikalischer Frontzeitpunkt ausgegeben.

Für die größeren **verborgenen** Schwellen10⁻³ und0,1 stimmen alle frühen Zell-Ankunftszeiten der vier Präzisionspaare überein. Für Logit 10⁻³ weichen in einem Paar zwei Zellen um einen Schritt ab, für Logit 0,1 keine. Der strikte Kausalkegel bleibt in32 und64Bit unverletzt. Alle Details einschließlich nicht bis 128 erreichter Zellen stehen in `precision64_arrival_checks.tsv`; die vier Präzisionsfälle werden nicht als neue unabhängige64er-Stichprobe behandelt.

Die float32-ungesäten Endpunkte haben Residuum0. Eine unveränderte mathematische Ein-Schritt-Auswertung mit float64-Arithmetik auf denselben Werten ergibt jedoch ein Komponenten-RMS von **5.7806e-08…5.9444e-08**. Kleinstes Residuum, räumliche Homogenisierung und Konvergenz des Mittelwerts wurden getrennt gemessen. Die Endpunktunterschiede im Bereich einiger10⁻⁷ sind deshalb nicht als verschiedene physikalisch aufgelöste Hintergrundstrukturen auszulegen.

Die vorab festgelegte Voraussetzung für eine optionale homogene Diagnose war erfüllt: V_h<10⁻¹² und Schritt-Komponenten-RMS<10⁻⁷ bei allen64 ungesäten Endpunkten. Für den jeweiligen räumlichen Mittelzustand wurde der 16×16-Jacobian der **uniformen Mode** berechnet, bei der alle Zellen denselben16D-Vektor gemeinsam ändern. Der größte Eigenwertbetrag liegt etwa bei 0,955251; das float64-Ein-Schritt-Residuum dieser Mittelzustände liegt bei ungefähr1,6×10⁻⁷. Es wurde kein Root gesucht. Dieser Jacobian ist ausdrücklich weder ein Test aller räumlichen Wellenmoden noch der Fixed-neighbor-Jacobian aus Task32.

**epistemic_status: inference**

Beobachtet wird eine robuste numerische Relaxation in die Nähe eines homogenen weißen Kandidatenzustands, keine bewiesene Existenz oder globale Attraktion eines mathematischen Fixpunkts. Die begrenzte uniforme Spektraldiagnose ist damit vereinbar, ersetzt aber keinen räumlichen Stabilitätsnachweis. Im gesäten Arm ist die Figur spät erhalten und die interne Aktivität ebenfalls sehr klein; die Seedantwort bleibt als stationär wirkende **Differenz zweier verschiedener Endzustände** vorhanden. Es wird weder endlose weitere Ausbreitung noch ein unvergänglicher Einfluss behauptet.

## 8. Zusammenführung und Audit

**epistemic_status: inference**

Der Seed setzt eine endliche lokale Intervention in ein anfangs aktives weißes Gewebe. Das Regelwerk verstärkt und verbreitet diese Antwort in einem kausal begrenzten, früh anisotropen Prozess. Die Projektion auf den Readout macht daraus zunächst einen schwarzen Pixel oberhalb des Seeds und anschließend das vollständige F. Das verborgene Einflussfeld reicht weit in weiterhin weiße Zellen hinein. Ein numerisch schwacher Einfluss, ein appreciabler Zustandsunterschied und ein Binärmismatch dürfen deshalb nicht durch denselben „Front“-Begriff ersetzt werden.

**epistemic_status: speculation**

Eine Keim-/Nukleationsmetapher könnte den Kontrast zwischen beinahe homogenem Weiß und dem nach Markerzugabe erreichten F beschreiben. Energiebarrieren, globale Attraktorbasen, Transferentropie oder ein infinitesimales Green-Funktionsmodell wurden damit nicht rekonstruiert. Eine weitergehende mechanistische Interpretation müsste separat getestet werden; sie ist kein Ergebnis dieses Tasks.

**epistemic_status: observation**

Der einzige vollständige Primärlauf enthält 64 Paare ohne fehlende oder ersetzte Realisierung, bis 10.000 in beiden Armen. Die Laufzeit für Simulation, Verdichtung und vorgesehene Präzisionsdiagnostik betrug **402.179 s** auf zwei CPU-Threads. Dichte frühe Vollfelder, logarithmische Zustände und Zusammenfassungen sind komprimiert archiviert; der gesamte Lieferumfang bleibt unter 1 GiB. `simulation_environment.json` und `analysis_environment.json` nennen die tatsächlichen Python-/Bibliotheksversionen der Simulation und der lokalen Auswertung. Die reine Auswertung wurde für effizientes einmaliges Laden komprimierter Arrays überarbeitet; keine Primärtrajektorie musste dafür neu gerechnet werden.

Die nach Plan ausdrücklich vorgesehene unabhängige Wiederholung aus den Seeds reproduziert alle 64 Anfangspaare bitweise und die vollständigen frühen Verläufe0…128 der IDs 0…3 bitweise im Original 128er-Batch. Alle Initialpaarungen, der Originalmarker, Translation, θ, Gewichte und Zielkonventionen sind geprüft. Unabhängige NumPy-Ein-Schritt-Fehler an den späten Zuständen: float32 **2.67e-07**, float64 **8.882e-16**. Der zusätzliche float64-Frühvergleich wird ebenfalls algebraisch geprüft. Alle Binärmasken und die frühen Schwellenübertritte wurden neu aus den gespeicherten Daten kontrolliert; spätere Übertritte sind mit allen gespeicherten Checkpoints konsistent. Diese Auditgrenzen sind im Prüfbericht explizit, nicht als vollständige zweite10.000-Schritt-Simulation ausgegeben.

Die Original-SHA-Manifeste der Tasks 20…32 umfassen **672 unveränderte Dateieinträge**. Originalcheckpoint und ältere Daten blieben unverändert. Keine neue PCA, kein Training, keine externen Schäden oder Stabilitätsterme. Sechs Abbildungen wurden visuell geprüft; Hypothesen, Schwellen und die drei Richtungsvergleiche standen vor Ergebnissichtung fest. `epistemic_status` trennt Messung, begrenzte Folgerung und Spekulation.

Bereitstellung lokal/Dropbox und unter `/home/claus/projects/SymmetricMorpho/33_Seedless_Background_and_Seed_Propagation`. `manifest.sha256` sichert den vollständigen Lieferumfang. Nach Task33 Stopp ohne automatische Folgeexperimente.
