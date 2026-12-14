# Reverse-Engineering des F-NCA

In **256 von 256** neuen Starts entstand das F pixelgenau und blieb bis t=4096 in jedem weiteren Schritt exakt. Die erste exakte Form erschien bei t=27–29 (Median 27). Im reifen F drehen 13 der 20 Zielzellen langsam, während alle 39 direkten Randzellen begrenzte Winkelbewegung zeigen. Gezielte Winkelpulse an sechs Orten verursachten Formfehler. Die getesteten readout-orthogonalen h-Pulse veränderten h, θ und Logits zeitverzögert, während die binäre Form in sämtlichen Pilotläufen exakt blieb.

## A · Beobachtete Dynamik, t=1024…4096

| Region | Zellen | Positive / negative Netto-Rotoren | Begrenzte Winkelbewegung | Medianperiode der Rotoren | Nachbar-Phasenkohärenz R | h-RMS-Streuung | h-Schritt-RMS | Readout-parallele h-Varianz | Logit-SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F | 20 | 65 % / 0 % | 35 % | 301,17 | 0,3192 | 0,04386 | 0,00158 | 40,8 % | 0,1575 |
| Rand | 39 | 0 % / 0 % | 100 % | — | 0,9996 | 0,02588 | 0,00413 | 47,5 % | 0,1058 |
| Abstand 2–7 | 244 | 100 % / 0 % | 0 % | 32,97 | 0,8342 | 0,03129 | 0,00598 | 47,2 % | 0,1284 |
| Fern | 273 | 100 % / 0 % | 0 % | 32,95 | 0,9999996 | 0,0000269 | 0,00000832 | 42,9 % | 0,000103 |

Die Klassifikationen wiederholten sich in allen 256 Starts. Der lineare Readout hat ‖w‖=1,459. Zwischen 52,5 und 59,2 % der h-Varianz liegen je nach Region orthogonal zu dieser Richtung. Auch der parallele Anteil bewegt sich, wie die Logit-Streuung zeigt. Die Logits behielten dennoch überall das für das jeweilige Zielpixel erforderliche Vorzeichen. Der Fernbereich illustriert die Trennung besonders deutlich. Seine Winkel rotieren kohärent mit etwa 33 Schritten pro Umlauf, während seine h-Streuung etwa drei Größenordnungen unter der im F liegt.

Die regional gepoolten h-Spektren haben ihre höchsten Peaks bei Perioden von 195,05 (F), 34,42 (Rand), 37,24 (Umgebung) und 33,03 Schritten (fern). Der F-Peak beschreibt h und fällt mit keiner der beiden gemessenen Standardperioden der θ-Rotoren zusammen. Für spektral aufgelöste F-Signale liegen im Mittel 65,9 % der detrendeten Leistung in der Hauptpeak-Nachbarschaft, 4,5 % an der zweiten und 0,4 % an der dritten Harmonischen. Die vollständige 16D-RMS-Rückkehr, über das gesamte Gitter gepoolt, beträgt bei Verzögerung 38 im Mittel 0,02593, gegenüber 0,05538 bei Lag 8 und 0,05774 bei Lag 512. Sie zeigt partielle Wiederkehr mit einem verbleibenden Zustandsabstand.

Die mittlere zellweise h-Participation-Ratio (PR) aktiver Zellen beträgt 1,23 im F, 1,45 am Rand, 1,95 in der Umgebung und 2,19 fern. Nach Abzug der Zellmittel beträgt die PR je Organismus und Region 1,33, 2,02, 1,75 und 2,22. Im F ist sie über die Fenster 256–1024, 1024–2560 und 2560–4096 ähnlich (1,321 / 1,327 / 1,330). Die Zeit-PCA der beiden ganzen 9216D-Gitter ergibt bei 16-Schritt-Stichproben im reifen Gesamtfenster PR 15,30 und 15,24. Die ersten drei PCs erklären 34,4 bzw. 34,6 %. Das frühe Fenster liefert PR 8,24–8,28, die reifen Hälften 11,76–11,98. Die Fenster unterscheiden sich auch in der Zahl der Zeitpunkte. Die beiden Beispiele belegen die Fensterabhängigkeit, erlauben aber keine populationsweite Schätzung der Gitter-PR.

Im direkten Rand bleiben Nachbarphasen nahezu fix zueinander, obwohl die Winkel dort nicht umlaufen. Die gerichteten h-Lags zeigen verschiedene Vorzeichen am oberen Balken und am Schaft. Am mittleren Balken sind nur zwei von fünf Kanten über der Korrelationsschwelle 0,25 (Median-Lags −5 und −6). Am Rand sind drei der sechs gestützten Lags null. Die Daten liefern keinen durchgängigen Laufzeitgradienten über die Linien und belegen keine Wanderwelle.

Für die gepoolte dynamische h-PC1 liegt im F die mittlere absolute Null-Lag-Korrelation bei 0,515 mit sin(θ), 0,447 mit cos(θ) und 0,677 mit Δθ. Bei Lag −8 erreicht die letzte Größe 0,686. Am Rand beträgt die PC1–sin(θ)-Korrelation bei Lag 0 rund 0,377 und bei Lag +8 rund 0,685. Die Vollkohorte liefert Korrelationen aller 16 Kanäle und der PC1. Für beide Vollgitterbeispiele wurden PC2 und PC3 ergänzt. In den beiden F-Beispielen korreliert PC3 bei Lag 0 mit |r|≈0,581 sowohl mit cos(θ) als auch mit Δθ. Nahezu konstante Signale werden maskiert. Die Peaks betreffen periodische Beobachtungsdaten. Ihr Lag legt allein keine Wirkungsrichtung fest.

## B · Winkelpulse

Im 8-Start-Pilot änderten sich Formfehler, Erholung und Endexaktheit zwischen 512 und 1024 Folgeupdates nicht. Deshalb lief der Hauptscan mit 32 reifen Ankern und 512 Folgeupdates. Bei beiden Pulsgrößen waren Kontrolle und SHAM in allen 513 gespeicherten Zeitschritten bitgleich in h und θ. Beim Eingriff selbst war der maximale Logitunterschied exakt null. Die 32 Hauptscan-Anker waren in der Kontrolle durchgehend exakt.

| Puls | Zweige | Formfehler | Orte mit Fehler | Erholung nach Fehler | Ende exakt | Größter Fehler |
|---|---:|---:|---:|---:|---:|---:|
| +90° | 18.432 | 128 | 4 | 0 | 18.304 | 4 Pixel |
| +180° | 18.432 | 192 | 6 | 64 | 18.304 | 4 Pixel |

Bei beiden Pulsgrößen hatten je alle 32 Starts an den F-Orten (3,20), (20,3), (20,20) und (23,1) sichtbare Fehler, die bis zum Ende bestanden. Die ersten Fehler traten dort 3–7 Schritte nach dem Eingriff auf. +180° störte zusätzlich zwei Randorte, (0,21) und (22,21), mit Erstemergenz nach 18 bzw. 19 Schritten. Beide kehrten bis spätestens Schritt 23 zur exakten Form zurück. An den übrigen 570 Positionen blieb auch +180° über alle Starts binär folgenlos. In der Umgebung und Ferne blieben zusammen 16.544 Zweige je Puls ohne sichtbaren Fehler. Die zugehörigen Soft-IoU-, Latenz-, Erholungs- und Fehlerkarten sind in Abbildung 05 und `maps.npz` abgelegt.

Nach dem ersten Update war die messbare h-Antwort auf die gepulste Zelle beschränkt. Am +90°-Beispielort (3,20) betrug der über Starts gemittelte RMS pro Kanal nach einem Update am Ort 0,615. In der ersten Nachbarschale waren h- und Logitdifferenz zunächst null. Nach acht Updates lagen sie dort bei 0,249 bzw. 0,652, gleichzeitig betrug die mittlere zirkuläre Winkelabweichung 0,566 rad. Ein Winkelpuls verursacht damit eine Änderung der internen Dynamik auch außerhalb der gezielt veränderten Zelle. Für fern gepulste Orte betrug die größte über Starts gemittelte h-Schalenantwort über beide Pulse und alle gespeicherten Zeitpunkte rund 0,00070 pro Kanal. Die Winkel unmittelbar am fernen Pulsort konnten trotzdem um etwa π auseinanderliegen. Die stärkere erste h-Reaktion korrelierte bei +180° innerhalb des F mit der Fehlerquote (`Spearman ρ=0,694`), am direkten Rand schwächer (`ρ=0,341`). Dies sind deskriptive Ortskorrelationen.

Der empfindliche Randpatch umfasst die Orte (0,21), (0,22), (1,21) und (1,22). Bei +180° hatten 32/32 Patchzweige ihren ersten Fehler nach 15 Schritten. Das Maximum war zwei bis drei Pixel, am Ende blieb je genau ein Fehler. Von den Einzelpulsen auf diese vier Patchorte erzeugte nur (0,21) einen transienten Fehler und alle Einzelzweige endeten exakt. Der dauerhafte Patchfehler ging im getesteten Fall über die beobachteten Einzelwirkungen hinaus. Der robuste Randpatch und der Fernpatch hatten bei beiden Pulsen jeweils 0/32 Formfehler. Auch der empfindliche Patch blieb bei +90° in 32/32 Starts exakt. Die Patches wurden nach Sichtung des Einzelzellscans gewählt und mit derselben Kohorte getestet.

## C · Readout-orthogonale h-Pulse

Sieben repräsentative Orte deckten F, Rand, Umgebung, Ferne und Winkel-Hotspots ab. Pro Richtung und Stärke wurden 224 Zweige geprüft (7 Orte × 32 Anker). Die L2-Normen lagen bei ×1 zwischen 0,100 und 0,952 und bei ×4 zwischen 0,400 und 3,808. Der größte numerische Betrag von w·Δh betrug 8,52×10⁻⁸. Die maximale tatsächliche Änderung eines unmittelbar gemessenen Logits lag bei 2,86×10⁻⁶, ohne Änderung seines Vorzeichens.

**0 von 896** Zweigen hatten bis Schritt 512 einen Formfehler. Folglich wurde die vorab an sichtbare Fehler geknüpfte Ausweitung des Ortsscans nicht ausgelöst. Die verdeckte Antwort war messbar. Für projizierte PCA-Pulse der Stärke ×4 betrugen die größten gemessenen h-RMS- und Winkel-Schalenantworten nach einem Update 0,844 pro Kanal und 0,0215 rad, nach 256 Updates 0,0553 und 0,172 rad. Die größte Logit-Schalenantwort nach acht Updates lag bei 0,398. Diese Maxima können zu verschiedenen gepaarten Verläufen und Schalen gehören. Die Eingriffe liefern direkte Evidenz dafür, dass Änderungen in readout-orthogonalem h die spätere Winkeldynamik beeinflussen, während die sichtbare F-Form unter diesen Bedingungen stabil blieb.

## D · Vergleich mit dem unabhängig trainierten J

Die h- und Winkelbeobachtungen beziehen sich auf t=1024…4096. Die Einzelzell-Pulse setzen bei t=512 an und laufen jeweils weitere 512 Updates. Rand bezeichnet in beiden Modellen Torusabstand 1 von der jeweiligen Zielform, Fernbereich Abstand ≥8. Die h-Kenngrößen stammen aus Task 7, die J-Winkelbefunde aus Task 5 und die J-Pulse aus Task 6. Prozentwerte der Pulse sind innerhalb einer Region über Orte und Starts gemittelt. Die Intervalle in den Messdateien resampeln Startorganismen. Eine degenerierte Bootstrap-Spanne bei identischen beobachteten Startwerten ist keine Garantie für weitere Initialzustände.

| Messgröße | F (20 Zielzellen) | J (21 Zielzellen) |
|---|---:|---:|
| Exakt von Formation bis t=4096 | 256/256 | 256/256 |
| Median erste exakte Form | 27 | 27 |
| Positive Netto-Rotoren auf der Figur | 65,0 % | 71,4 % |
| Begrenzte Winkel am Rand | 100 % | 100 % |
| Ferne Drehung und Periode | positiv, 32,95 | negativ, 38,47 |
| Nachbar-R der Winkel auf Figur / Rand / fern | 0,319 / 0,99964 / ≈1 | 0,433 / 0,99854 / 0,99998 |
| h-RMS auf Figur / Rand / fern | 0,04386 / 0,02588 / 0,0000269 | 0,10046 / 0,04090 / 0,000297 |
| Gepoolte h-Peakperiode auf Figur / Rand / fern | 195,05 / 34,42 / 33,03 | 41,37 / 63,02 / 37,93 |
| Dynamische h-PR je Organismus auf Figur / Rand / fern | 1,33 / 2,02 / 2,22 | 2,38 / 3,07 / 1,35 |
| PR zweier 9216D-Beispiele | 15,30 / 15,24 | 28,46 / 27,42 |
| PC1–sin(θ), Lag 0 auf Figur / Rand / fern | 0,515 / 0,377 / 0,147 | 0,424 / 0,556 / 0,102 |
| +90° Fehler auf Figur / Rand | 20,0 % / 0 % | 0 % / 1,38 % |
| +180° Fehler auf Figur / Rand | 20,0 % / 5,13 % | 3,35 % / 9,11 % |
| Einzelzell-Winkelfehler bei Abstand ≥2 | 0 für beide Pulse | 0 für beide Pulse |
| Readout-orthogonale h-Pulse mit Formfehler | 0/896 im Pilot | keine harmonisierte Messung |

**Wiederkehrende Muster.** Beide Modelle halten die Form trotz messbarer interner h-Dynamik und regional verschieden organisierter Winkelbewegung. Die Nachbarwinkel am Rand und im Fernbereich sind stärker phasengebunden als auf der Figur. Sichtbare Fehler nach einzelnen Winkelpulsen bleiben auf Figur und unmittelbaren Rand beschränkt.

**Modellspezifische Unterschiede.** Die ferne Rotation hat umgekehrtes Vorzeichen. Der dominante h-Peak auf der Figur und die räumliche Verteilung der Winkelempfindlichkeit unterscheiden sich. Beim F bleiben +90°-Fehler an vier Zielorten bestehen. Beim J beobachtete Task 6 +90°-Fehler ausschließlich am Rand. Modellgewichte und Geometrie unterscheiden sich gemeinsam, sodass der Vergleich ihre Beiträge nicht aufschlüsselt.

**Offene Hypothesen.** Hohe Phasenbindung ist mit stabiler Morphologie vereinbar. Die Daten zeigen nicht, ob diese Bindung für die Formerhaltung erforderlich ist oder ob ihr dieselbe lokale Wechselwirkung zugrunde liegt wie der Formstabilität. Die Winkelinterventionen weisen die kausale Bedeutung einzelner Orte nach. Die h-Pulse belegen eine kausale h→θ-Reaktion für die getesteten Richtungen und Stärken. Daraus folgt weder ein allgemeiner Schutz durch Readout-Orthogonalität noch ein notwendiges Prinzip für weitere NCA-Modelle. Die F-Interventionskohorte ist kleiner als die J-Kohorte (32 gegenüber 256). Die h-Intervention umfasst sieben Orte, zwei Richtungsfamilien und ein Beobachtungsfenster von 512 Updates.
