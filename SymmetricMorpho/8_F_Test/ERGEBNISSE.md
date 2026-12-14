# Unabhängiger F-Versuch

## Morphogenese

Der GPU-Hauptlauf begann mit zufällig initialisierten Gewichten.
Es wurden keine Gewichte eines J-Modells verwendet. Die erste
Validierung mit 64/64 durchgehend exakten F im Fenster 32–48
trat nach 400 Updates auf. Gewählt wurde der Checkpoint nach
5.600 von 6.000 Updates. Er erreichte auch in der separaten
Langzeitvalidierung 64/64 durchgehend exakte F von Schritt 32
bis 512. Damit entfiel das optionale Stabilitätsweitertraining.

In 256 frischen Tests bildete sich das F erstmals pixelgenau
bei Schritt 27 oder 28, Median 27. **Alle 256 F blieben ab ihrer
ersten exakten Bildung bis Schritt 4.096 pixelgenau.** Alle
256 Starts gingen in die späte Winkelanalyse ein.

Der ausgewählte Checkpoint hat SHA-256
`b2cc7d69e91983963ca7c90e44b6cb3b0e2ce3881b82b3c79838d06fb7a68a59`.

## Richtungsvektoren im reifen F

Die Winkel wurden in jedem Schritt von 1.024 bis 4.096
gemessen. Die Prozentwerte zählen Zelle-Start-Paare.

| Region | Zellen je Start | Positive Nettorotation | Negative Nettorotation | Begrenzte periodische Bewegung |
|---|---:|---:|---:|---:|
| Sichtbares F | 20 | 65,0 % | 0 % | 15,0 % |
| Direkter Außenrand | 39 | 0 % | 0 % | 38,5 % |
| Umgebung, Abstand 2–7 | 244 | 100 % | 0 % | 0 % |
| Ferner Hintergrund, Abstand ≥8 | 273 | 100 % | 0 % | 0 % |

In jedem der 256 F rotierten 13 der 20 sichtbaren Zellen
positiv. Ihre mediane Geschwindigkeit betrug
**0,02086 rad pro Schritt**, entsprechend rund **301 Schritten
pro Umlauf**. Die sinusbasierte Spektralschätzung der
Region ergibt wegen der diskreten Frequenzbins rund 307
Schritte. Je nach Position unterscheiden sich die Zeitskalen
deutlich, etwa 192 Schritte an einer rotierenden Zelle des
Schafts und rund 615 an einer langsameren.

Keine der 39 direkten Randzellen vollführte einen Nettoumlauf.
Bei 15 Randpositionen war die Bewegung begrenzt und erfüllte
das vorab definierte Periodenkriterium. Die mediane aufgelöste
Randperiode lag bei etwa 34,5 Schritten. Ein Teil der sichtbaren
Zellen zeigte ebenfalls begrenzte periodische Winkelbewegung.

Der ferne Hintergrund rotierte positiv mit median   
**0,19069 rad pro Schritt**, entsprechend **33,0 Schritten
pro Umlauf**. Die räumliche zirkuläre Resultantenlänge betrug
im Mittel 0,99930. Der ferne Hintergrund rotiert also im
ungestörten F-Versuch fast phasengleich. In dem früheren
J-Checkpoint rotierte der ferne Hintergrund negativ und
benötigte rund 38,5 Schritte pro Umlauf. Der Vergleich umfasst
zwei unabhängig gelernte Parametersätze mit unterschiedlichen
Trainingsverläufen und Zielmasken.

## Dateien

- [Formerhaltung und räumliche Winkelkarten](runs/analysis_v1/long_test/F_Dynamik.png)
- [Zeitspuren ausgewählter Zellen](runs/analysis_v1/long_test/F_Winkelspuren.png)
- [F-Checkpoint](runs/formation_v1/control/best.pt)
- [Numerische Testergebnisse](runs/analysis_v1/long_test/results.json)
- [Protokoll und Reproduktion](README.md)
