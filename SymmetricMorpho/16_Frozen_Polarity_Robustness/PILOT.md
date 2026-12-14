# Zwischenbilanz nach400 Updates

Der nach100 Updates gemittelte Morphologieverlust sinkt von0,00758 auf0,00366. Das beaufsichtigte frühe Fenster allein sichert aber keine Formerhaltung bis128.

| Update | Erhaltung0° /32 | Erhaltung5° /32 | Erhaltung10° /32 |
|---|---|---|---|
|0|32|19|5|
|100|27|12|4|
|200|32|20|5|
|300|32|13|5|
|400|0|4|3|

**Keine Fortsetzung auf800.** Beim aktuellen400er-Zustand bleibt nach früher exakter Formation in jedem0°-Validierungsstart ein falsches Pixel am Ende. Die Voraussetzung einer regressionsfreien Fortsetzung ist nicht erfüllt.

Die unveränderte, vorab kodierte Checkpointregel wählt Update200. Es erfüllt das0°-Gate und hat bei5°20/32 durchgehend exakte Starts gegenüber19/32 der Quelle. Das ist ein kleiner, aus nur32 Validierungsstarts gewählter Gewinn, kein belastbarer Nachweis allgemeiner Verbesserung. Der verpflichtende finale Vergleich prüft Original und diesen Kandidaten auf denselben neuen64 Starts je0°,5°,10°,15° bis128. Keine Testdaten gingen in die Auswahl oder diese Entscheidung ein.
