# J-Bildung mit expliziten Zellwinkeln

## Vorgegebene globale Anfangsorientierung

Der Kontrollcheckpoint von Update 5.800 wurde auf 64 separaten
Validierungsstarts ausgewählt. Bei 0° bildeten 256/256 unabhängige
Teststarts ein pixelgenaues J. Die erste exakte Bildung lag zwischen
Schritt 25 und 28, Median 27. Alle 256 Starts waren an jedem Schritt
31–53 exakt. Sie verteilten sich auf 210 verschiedene Seed-Positionen.

Die gepaarten Starts für 90°, 180° und 270° ergaben dieselben ersten
Bildungszeiten und dieselben binären Pixelfehler bis Schritt 48.
Der Kontrollcheckpoint wurde dafür mit gedrehtem vollständigem
Anfangszustand ausgewertet. Das prüft die konstruktive Äquivarianz.

| Anfangswinkel | Mindestens einmal exakt | Feste Pose exakt durchgehend 32–48 | Exakt bei 128 | Exakt bei 256 |
|---|---:|---:|---:|---:|
| 0° | 256/256 | 256/256 | 0/256 | 0/256 |
| 90° | 256/256 | 256/256 | 0/256 | 0/256 |
| 180° | 256/256 | 256/256 | 0/256 | 0/256 |
| 270° | 256/256 | 256/256 | 0/256 | 0/256 |

Bei 0° sind an Schritt 64 noch 20/256 J exakt. Bei 128 bzw. 256
beträgt der Median 13 bzw. 34 Pixelfehler. Die mittlere Soft-IoU fällt
von 0,999982 im Fenster 32–48 auf 0,430 bzw. 0,168.

## Geometrische Prüfung

Die Prüfungen für Lokalität, Gradienten und numerische Stabilität liefen
auf CPU und CUDA. Die
Äquivarianzprüfung kombiniert jede der vier Vierteldrehungen mit
Nullverschiebung und drei periodischen Verschiebungen. Sie vergleicht
sämtliche 16 Komponenten, den Winkelfehler modulo 2π und die Readout-Logits
nach jedem der ersten 32 Schritte. Der Kontrollcheckpoint liefert diese
maximalen absoluten Fehler:

| Numerik | 16D-Zustand | Winkel (rad) | Readout-Logits |
|---|---:|---:|---:|
| Float32 | 4,30 × 10⁻⁵ | 2,29 × 10⁻⁵ | 7,53 × 10⁻⁵ |
| Float64 | 9,08 × 10⁻¹⁴ | 3,69 × 10⁻¹⁴ | 1,46 × 10⁻¹³ |

Beim stochastischen Checkpoint bleiben mit mittransformierten
Update-Masken sämtliche Float64-Abweichungen unter 8,60 × 10⁻¹⁴.

## Individuelle Zellwinkel

Der direkte Transfer des Kontrollcheckpoints auf unabhängige uniforme
Winkel ergab 0/256 exakte J bis Schritt 256. Die mittlere Soft-IoU
betrug 0,249 im Fenster 32–48.

Nach synchronem Weitertraining wurde Update 5.800 ausgewählt.
In den gepaarten Teststarts bildeten 9/256 mindestens einmal ein exaktes J.
Die erste exakte Bildung lag zwischen Schritt 41 und 67, Median 44.
Auf die vier Drehungen entfielen dabei 2, 3, 2 und 2 Starts.
An Schritt 48 hatten 194/256 Starts höchstens zwei Pixelfehler,
darunter ein exaktes J. Im gesamten Fenster 32–48 waren 0/256 Starts
durchgehend exakt.

Die mittlere Nachbarkorrelation des synchronen Modells stieg von 0,001
bei der Initialisierung auf 0,120 an Schritt 32 und lag an Schritt 48 bei
0,089. Der globale Resultantenbetrag blieb nahe 0,035. Die Zellen
entwickelten also eine messbare lokale Winkelkorrelation, während
die Winkel über das ganze Gitter breit verteilt blieben.

| Mit individuellen Winkeln | Mindestens einmal exakt, 0–256 | Median erste exakte Bildung | Exakt bei 48 | Exakt bei 64 | Soft-IoU 32–48 | Soft-IoU bei 256 |
|---|---:|---:|---:|---:|---:|---:|
| Direkter Transfer | 0/256 | – | 0/256 | 0/256 | 0,249 | 0,103 |
| Synchron | 9/256 | 44 | 1/256 | 0/256 | 0,755 | 0,285 |
| Stochastisch | 90/256 | 65 | 0/256 | 20/256 | 0,625 | 0,649 |

Auch für die stochastische Variante wurde Update 5.800 ausgewählt. Die
90 erstmals exakten J entstanden zwischen Schritt 52 und 95, verteilt
auf die vier Drehungen mit 27, 21, 24 und 18 Starts. An Schritt 68 waren
32/256 gleichzeitig exakt. Bei fünf Teststarts blieb das J mindestens
16 aufeinanderfolgende Schritte in einer festen Pose exakt. Die längste
solche Folge dauerte 19 Schritte gegenüber 7 im synchronen Lauf.
Bei Schritt 128 und 256 waren beide Varianten bei 0/256 exakten J.
Der stochastische Lauf bildet häufiger und später vollständige J und
erhält bis Schritt 256 mehr vom Zielmuster. Die Zahlen stammen aus einem
Trainingslauf pro Verfahren.

### Winkelregionen und konkurrierende Fragmente

Die gepoolten Winkelhistogramme bleiben für alle drei Bedingungen über
die Zeit breit verteilt. Im synchronen Lauf nimmt die größte über
30°-Nachbarkanten zusammenhängende Region im Mittel 1,5 % des Gitters
am Start ein, 4,9 % bei Schritt 32 und 2,7 % bei Schritt 48. Im
stochastischen Lauf beträgt sie bei Schritt 48 3,4 % und bei 256 3,8 %.
Der globale Resultantenbetrag bleibt auch dort um 0,035. Die J können
sich demnach bilden, während die Winkel außerhalb kleiner kohärenter
Regionen breit verteilt bleiben. Exakte J treten in allen vier Posen auf.

Bei der ersten exakten Bildung wurde der zirkuläre Mittelwinkel der
Zellen mit ihren Vordergrundwahrscheinlichkeiten gewichtet und relativ
zur sichtbaren J-Drehung ausgewertet. Dieser relative Winkel war über
die erfolgreichen Starts ähnlich, mit zirkulärem Resultantenbetrag
0,970 für synchron (9 Starts) und 0,958 für stochastisch (90 Starts).
Die mittlere relative Richtung betrug rund 100° bzw. 1°. Innerhalb einer
einzelnen Trajektorie lag der gewichtete Resultantenbetrag im Mittel
bei 0,385 bzw. 0,214. Der Befund beschreibt einen Zusammenhang zwischen
Winkelfeld und J-Pose bei gelungener Bildung.

Bei Schritt 48 sind im besten synchronen Ziel im Mittel 97,5 % der
Vordergrundpixel gesetzt. Im stochastischen Lauf sind es 97,8 %.
Für überlagerte Fragmente wurde zusätzlich gezählt, ob mindestens die
Hälfte der Pixel der besten Pose und zugleich mindestens die Hälfte
der exklusiven Pixel einer anderen Pose gesetzt sind. Der Indikator
traf bei Schritt 32 in 7/256 synchronen und 14/256 stochastischen
Trajektorien zu, bei Schritt 48 in 0/256 bzw. 10/256. Diese Überlappungen
messen konkurrierende Striche. Ob sie eine eigenständige zusammenhängende
zweite Form bilden, lässt sich damit allein nicht entscheiden.

## Versuch ohne Samenzelle und Vergleich

Beide Verfahren mit individuellen Zellwinkeln verfehlten das
vorab festgelegte Kriterium von 90 % durchgehend exakten Trajektorien
von Schritt 32 bis 48. Der Versuch ohne Samenzelle blieb deshalb aus.
Der erfolgreiche Kontrollcheckpoint liegt getrennt von den Folgeversuchen.

Die frühere Vier-Gruppen-Architektur erzeugte im besten Lauf 0/256
exakte J bei einer mittleren Soft-IoU von 0,473 im Fenster 32–48.
Dort ließ die Zielfunktion freie Position und Orientierung zu. Hier
ist das Ziel an den Seed gebunden und in der Kontrolle ist die globale
Anfangsorientierung vorgegeben. Die Ergebnisse vergleichen daher
unterschiedliche Lernaufgaben.

## Dateien

- [Versuchsaufbau und reproduzierbare Befehle](README.md)
- [Messwerte und Testprotokoll](runs/main_v1/results.json)
- [Sichtbares Muster mit lokalen Winkelpfeilen](runs/main_v1/orientation_fields.png)
- [Formqualität und räumliche Winkelkohärenz](runs/main_v1/test_curves.png)
- [Zeitliche Entwicklung der Winkelverteilungen](runs/main_v1/angle_distributions.png)
- [Numerische Winkel- und Fragmentdiagnose](runs/main_v1/individual_orientation_diagnostics.json)
