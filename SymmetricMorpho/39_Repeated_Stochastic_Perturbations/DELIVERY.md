# Task39 — Abschluss und Ablage

Die Kohorte ist vollständig: 672 Primärläufe plus 8 technische Kontrollen. Die unabhängige Datenprüfung ist bestanden. 570 Primärläufe kehren zu F0 zurück; 102 enden als andere numerisch stationäre Kandidaten. 581 haben am individuellen Beobachtungsende die exakte F-Maske. Endliche Nicht-Rückkehr ist kein Beweis für ein neues stabiles Attraktor-Einzugsgebiet.

Die vollständigen Roh-/Skalardaten, exakten gemeinsamen Zufallsfolgen, Replikatstatistiken, ausgewählten Felder und PCA-Projektionen liegen in diesem Ordner. Details und Grenzen stehen in ERGEBNISSE.md; der kompakte englische Ergebnistext in RESULTS_EN.txt.

## Abbildungen

- paper_figures/Fig39_A_trajectories: robuste, regenerative und nicht zurückkehrende Beispiele mit gemeinsamer PCA-Basis, RMS/Hamming und echten Schnappschüssen.
- paper_figures/Fig39_B_parameter_maps: alle 42 Parameterzellen, n=16, Rückkehr nach gleicher Erholungsdauer, Wilson-Intervalle und mikroskopisch/phänotypischer Vergleich.
- paper_figures/Fig39_A_local_PCA: separat gekennzeichnete gemeinsame lokale F-Projektion; beide Achsen erklären zusammen nur etwa18% der Fitvarianz.

Alle drei sind PDF/SVG/360-dpi-PNG, jeweils180mm breit. Die Datenquelle jeder Figur ist über figure_linkage.json gehasht. Snapshots verwenden denselben festen periodischen Bildschnitt (12,12), bei absolut beschrifteten Zellindizes. Messungen und PCA behalten die ursprünglichen, unverschobenen Felder. Englische Captions dokumentieren diese Konvention und die jeweiligen Beobachtungshorizonte. Die Abbildungen wurden in voller Auflösung und als PDF-Renderings bei150dpi geprüft; Vorschauen liegen in qa/.

## Integrität und Reproduktion

verification.json dokumentiert die wissenschaftliche Prüfung, delivery_check.json die CRC-Prüfung aller52 NPZ-Archive, Python-Syntax und Ausgabeformate. visual_QA.json bindet die Sichtprüfung an die finalen PDF-Prüfsummen. FINALIZATION.json dokumentiert die reine Darstellungsrevision nach bestandenem Datenaudit. manifest.py --check prüft SHA-256 und den vollständigen Datei-Bestand, ohne Python-Caches.

Serverkopie: /data/claus/private/SymmetricMorpho/39_Repeated_Stochastic_Perturbations (Projektlink unter /home/claus/projects/SymmetricMorpho).

Lokale Kopie: C:/Dropbox/RECENT/RESEARCH/Neural Cellular Automata/SymmetricMorpho/39_Repeated_Stochastic_Perturbations.

Die abschließende identische Manifest-Datei gilt für beide Kopien. Es wurde nicht trainiert, kein Manuskript verändert und kein Task40 begonnen.
