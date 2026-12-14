# R1-Morphogenese von t=0 bis256

`R1_Morphogenese_t0-256.mp4` zeigt den in Task20 vorab gewählten R1-Checkpoint von Trainingsupdate2500. Zeilen: Sollposeφ=0°,90°,180°,270°. Spalten: Winkel-SDσ=0°,5°,10°,15°. Schwarz entspricht hohem F-Readout p, Weiß niedrigem p; Klassifikationsgrenze für die Fehlpixelzahl ist0,5. Das rote+markiert den in der Darstellung zentrierten Seed; die tatsächlichen Posen bleiben erhalten.

Aus der archivierten Testkohorte (Seed205740) wurde ohne Ergebnissichtung jeweils der erste Organismus pro Pose gewählt: IDs3,0,2,1. Dieselben vier h-/Seed-/z-Felder werden über die Störstärken gepaart. Die Winkel bleiben nach jedem Schritt bitgenau konstant. Keine neuen Trainingsupdates oder Änderungen an den archivierten Testergebnissen. Es handelt sich um16 zusätzliche illustrative Rollouts, keine neue Testkohorte.

Alle257 Simulationszustände t=0…256 sind enthalten. Ausgabe24fps,782Frames, ca.32,58s. Frühe Entwicklung t=0…48 mit4 Schritten/s, danach12 Schritten/s; zusätzliche1s Start- und2s Endanzeige. Keine zeitliche Interpolation oder Glättung.

`capture_r1.py` erzeugt auf der zugewiesenen GPU1 nur die Readout-Wahrscheinlichkeiten und Fehlerzahlen (`R1_frames.npz`); `render_r1.py` rendert diese CPU-seitig mit Pillow und FFmpeg. Die vollständigen16D-Zustände werden nicht gespeichert. Modellhash, Seeds, Beispiele und Video-Hash: `R1_video_metadata.json`. H.264/yuv420p und letzter dekodierter Frame bei t=256 wurden geprüft.
