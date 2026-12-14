# Langzeitstabilität des Steerable NCA

Das Experiment lädt eine Kopie von `2_Steerable_NCA/runs/main_v1/control/best.pt`
(Update 5.800, SHA-256 `534574bebb9b2b1649a6141e4492973ed5c43c5f73a0fbb593ea60855cd2e9c7`).
Die Modell- und Zielmodule sind bytegleiche Kopien aus Experiment 2.
Das Gitter ist ein 24×24-Torus mit vier direkten Nachbarn. Alle Zellen
starten mit Winkel 0, der anschließend dynamisch bleibt. Initialisierung
und Zielpose relativ zum zufälligen Seed entsprechen Experiment 2.

## Vorab festgelegter Trainingsplan

- Phase A erweitert den Rollout schrittweise via `64 → 96 → 128`.
  Die Teilbudgets sind 400, 500 und 900 Adam-Updates, die Lernraten
  0,0002, 0,0002 und 0,00012. Adam startet je Horizont neu, die
  Modellparameter werden fortgeführt. Der Batch enthält acht frische
  Seed-Starts. Die Loss überwacht die bis zum Horizont verfügbaren
  Schritte aus 32, 40, 48, 56, 64, 80, 96, 112 und 128.
- Für jeden Rollout zählt die mittlere gewichtete BCE plus 0,5 mal
  die schlechteste Zeit-BCE. Vordergrundpixel erhalten Gewicht 4.
  Adam verwendet β₁=0,9, β₂=0,999, ε=10⁻⁸ und kein Weight Decay.
  Die Gradientennorm wird auf 1 begrenzt.
- Phase B folgt, wenn der gewählte A-Stand in weniger als 90 % der
  Validierungsstarts von 32 bis 512 durchgehend exakt bleibt. Sie
  umfasst 1.500 Adam-Updates bei Lernrate 0,0001 und Horizont 128
  ab dem gewählten A-Stand. Je vier Starts kommen frisch bzw. aus dem
  Pool. Die beiden Verlustanteile werden gleich gewichtet. Pool-Rollouts
  überwachen die Fortsetzungsschritte 1, 8, 16, 32, 48, 64, 96 und 128.
- Alle 100 Updates kommen bis zu 64 neue voneinander unabhängige
  Seed-Trajektorien für den Pool hinzu. Jede liefert höchstens den
  letzten noch exakt gebildeten Zustand bis zu einem zufällig aus
  48, 64, 96, 128, 192 oder 256 gezogenen Alter. Die exakten Zustände
  werden nach Alter der Aufnahme begrenzt auf die letzten 256 Einträge.
  Gespeichert werden vollständiges h, Winkel und Seedposition. Auch
  ältere Einträge bleiben während des Trainings exakt zum Zeitpunkt
  ihrer Aufnahme. Es werden keine Winkel zurückgesetzt.

## Auswahl und Auswertung

Validiert wird auf 64 festen Starts bei Winkel 0 mit Seed 33730
alle 100 Updates und an Horizontgrenzen. Mindestens 90 % müssen in
jeder Zeitscheibe 32–48 dieselbe Zielpose pixelgenau treffen. Unter
zulässigen Ständen entscheidet lexikographisch die Zahl durchgehend
exakter Starts von 32 bis 512, 256, 128 und 96, danach die mittlere
Soft-IoU über 0–512. Der Eingangscheckpoint ist jeweils ein Kandidat.
Trainingsseeds sind 33720 und 33721, der separate Poolseed ist 33722.

Der Abschlusstest verwendet 256 frische Starts (Seed 33740), gepaart
über alle Modelle. Für 90°, 180° und 270° werden die vollständigen Starts
und Ziele aus dem 0°-Test räumlich gedreht und die Winkel entsprechend
verschoben. Durchgehende Exaktheit beginnt bei Schritt 32. Zusätzlich
wird der erste Folgefehler nach dem erstmaligen exakten Bild gemessen.
Erste Fehler nach spätem Eintritt in das Ziel zählen in der
Stabilitätsmetrik ab Schritt 32 trotzdem als verspätete Bildung.

Gemessen werden der RMS-Schrittwechsel über alle h-Komponenten,
die mittlere absolute Winkeldifferenz modulo 2π und der mittlere
Kosinus der Winkeldifferenzen über horizontale und vertikale
Nachbarkanten. Die Äquivarianzprüfung verwendet den separaten Seed
33750, vier Vierteldrehungen, drei Verschiebungen und 32 Schritte.

## Ausführung

```sh
python train.py runs/stability_v1 --capture
python plot_results.py runs/stability_v1
```

Der Versuch läuft auf Research-GPU, physischer GPU 1, mit
PyTorch 2.5.1+cu118 aus `~/projects/Morphogenesis/.venv` in einer
persistenten tmux-Sitzung. `config.json` protokolliert den Lauf.
Jede Phase speichert `best.pt`, `last.pt` und die Validierungshistorie.
Zu jedem Modell und jeder Drehung werden die vollständigen Zeitreihen
der Diagnostik und ausgewählte sichtbare Felder mit Winkeln abgelegt.
In `test_*.npz` enthalten `errors`, `soft_iou` und `coherence`
die Schritte 0–512. Eintrag 0 der Zustands- und Winkelschritte
(`h_step_rms`, `angle_step_mean_abs`) bezeichnet den Übergang 0→1.
Ein Wert von −1 bei einer Erstereigniszeit markiert ein nicht
beobachtetes Ereignis. `stable_from32_last_step` ist 31 für einen
bereits bei 32 fehlerhaften Lauf und 512 für einen durchgehend
exakten Lauf. Die Abbildungen verwenden dieselbe erste Testtrajektorie
bei 0° für jeden Checkpoint.
