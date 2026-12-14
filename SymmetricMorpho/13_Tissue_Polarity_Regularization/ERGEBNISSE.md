# Ergebnisse Task 13: ruhigere Polarität beim erhaltenen F

Die Bewegungsstrafe dämpft die ferne Hintergrundrotation deutlich, beseitigt sie bei den geprüften Dosen und Budgets aber nicht. M erhält in 128/128 neuen Starts das vorgeschriebene F ab erster Bildung bis t=4096 exakt. Die ebenfalls nachtrainierte Kontrolle K erreicht 128/128. MA erreicht 127/128; der reine Hintergrundanker A beruhigt die späte ferne Rotation kaum und wurde nach dem dokumentierten Auswahlplan nicht bis t=4096 getestet.

Dies sind vier gepaarte Fine-Tuning-Arme desselben erfolgreichen Ausgangsnetzes. Die Teststarts variieren Seedort, h-Rauschen und vorgegebene Polarität; sie sind keine unabhängigen Trainingsreplikate. Ein allgemeiner Vorteil beim Lernen von Grund auf ist damit nicht geprüft.

## Budgets und frühe Auswahl

Je Arm 400, anschließend einmalig insgesamt 800 neue Adam-Updates (3200 insgesamt). Identische Daten, frischer identischer Adam zu Beginn, LR0,0001, Batch8. Die Auswahl erfolgt allein durch 32 feste frühe Validierungsstarts. Update0 wurde überall als Quellenkandidat geprüft und bei keinem Arm ausgewählt. Keine Dosisänderung: λm=λa=0,01. Gewichte und vollständige Zustände des 400er-Zwischenschritts sind erhalten.

| Arm | Gewählt bei Budget400 | Gewählt bei Budget800 | Früh exakt /32 | Früh Soft-IoU | Training s /800 | Peak CUDA MiB |
|---|---|---|---|---|---|---|
| K | 400 | 800 | 32 | 0.99965 | 27.596 | 196.44 |
| M | 300 | 500 | 32 | 0.99944 | 28.215 | 221.79 |
| A | 400 | 600 | 32 | 0.99952 | 27.874 | 238.04 |
| MA | 300 | 600 | 32 | 0.99944 | 28.547 | 254.29 |

`01_formation_preservation.png` zeigt die Verlaufswerte. Die Verluste stammen jeweils vom geloggten Trainingsbatch, keine geglätteten Populationserwartungen. Der bei MA auf Update800 sichtbare Morphologieverlustanstieg bleibt dokumentiert; der unabhängige Test verwendet gemäß dem vorab festgelegten Kriterium den früheren besten Checkpoint.

## Unabhängige Formation und Formerhaltung

Durchgehend bedeutet null Fehlerpixel in jedem Schritt seit der **allerersten** exakten Formation bis zum Horizont. Eine spätere Erholung macht einen früheren Fehler nicht rückgängig. Der Nenner umfasst alle Starts. Alle Erfolge verlangen die durch φ vorgeschriebene Pose und Position.

| Budget | Arm | bis t | Starts | Formation ≤48 | Durchgehend | Exakt am Ende | Nach Bildung ausgefallen | Erholt | Endfehler max |
|---|---|---|---|---|---|---|---|---|---|
| 400 | K | 128 | 64 | 63 | 63 | 64 | 0 | 0 | 0 |
| 800 | K | 128 | 64 | 64 | 64 | 64 | 0 | 0 | 0 |
| 800 | K | 512 | 64 | 64 | 64 | 64 | 0 | 0 | 0 |
| 800 | K | 4096 | 128 | 128 | 128 | 128 | 0 | 0 | 0 |
| 400 | M | 128 | 64 | 64 | 64 | 64 | 0 | 0 | 0 |
| 800 | M | 128 | 64 | 64 | 64 | 64 | 0 | 0 | 0 |
| 800 | M | 512 | 64 | 64 | 64 | 64 | 0 | 0 | 0 |
| 800 | M | 4096 | 128 | 128 | 128 | 128 | 0 | 0 | 0 |
| 400 | A | 128 | 64 | 64 | 64 | 64 | 0 | 0 | 0 |
| 800 | A | 128 | 64 | 64 | 64 | 64 | 0 | 0 | 0 |
| 800 | A | 512 | 64 | 64 | 64 | 64 | 0 | 0 | 0 |
| 400 | MA | 128 | 64 | 64 | 64 | 64 | 0 | 0 | 0 |
| 800 | MA | 128 | 64 | 64 | 62 | 63 | 2 | 1 | 1 |
| 800 | MA | 512 | 64 | 64 | 62 | 63 | 2 | 1 | 1 |
| 800 | MA | 4096 | 128 | 128 | 127 | 128 | 1 | 1 | 0 |

Die 400er-Kandidaten wurden für alle Arme bis128 getestet, dann eingefroren archiviert. Die einmalige Fortsetzung war begründet, weil M und MA bereits die Stabilitätsschwelle bestanden und die ferne Rotation messbar sank; der Bewegungs-Loss zeigte noch einen positiven Trend. Der stärkere spätere Rückgang bei MA geht zugleich mit einzelnen Erhaltungsfehlern einher. Eine perfekte frühe Validierung allein reicht deshalb nicht.

### Vier vorgeschriebene Posen (endgültige Kandidaten)

| Arm | bis t | 0° | 90° | 180° | 270° | Neue Kohorte? |
|---|---|---|---|---|---|---|
| K | 128 | 16/16 | 16/16 | 16/16 | 16/16 | 64 gemeinsame |
| K | 512 | 16/16 | 16/16 | 16/16 | 16/16 | 64 gemeinsame |
| K | 4096 | 32/32 | 32/32 | 32/32 | 32/32 | ja,128 neue |
| M | 128 | 16/16 | 16/16 | 16/16 | 16/16 | 64 gemeinsame |
| M | 512 | 16/16 | 16/16 | 16/16 | 16/16 | 64 gemeinsame |
| M | 4096 | 32/32 | 32/32 | 32/32 | 32/32 | ja,128 neue |
| A | 128 | 16/16 | 16/16 | 16/16 | 16/16 | 64 gemeinsame |
| A | 512 | 16/16 | 16/16 | 16/16 | 16/16 | 64 gemeinsame |
| MA | 128 | 16/16 | 16/16 | 15/16 | 15/16 | 64 gemeinsame |
| MA | 512 | 16/16 | 16/16 | 15/16 | 15/16 | 64 gemeinsame |
| MA | 4096 | 32/32 | 31/32 | 32/32 | 32/32 | ja,128 neue |

Die zusätzliche unabhängige 512-Validierung erreichte für M, A und MA jeweils32/32. Der **vor** ihr und vor den Langzeittests fixierte Plan wählte danach die zwei stabilen regulierten Kandidaten mit geringster später ferner Winkel-RMS: M und MA. Alle drei regulierten Arme und ihre 512er-Testzahlen bleiben ausgewiesen. Für A entfielen der 4096er-Kohortentest und die lange Dynamik. Es gab keine weiteren Trainingsupdates, alternativen Dosen, Checkpointsuche anhand der Tests oder vollständige Task-7-Trajektorienanalyse.

### Einzelne Erhaltungsfehler

- MA, t≤512, Organismus 38, φ=180°: erste exakte Form t=40, erster Fehler t=43, erste Erholung t=-1, Endfehler 1. Maximal 1 Fehlerpixel nach Bildung.
- MA, t≤512, Organismus 39, φ=270°: erste exakte Form t=31, erster Fehler t=39, erste Erholung t=43, Endfehler 0. Maximal 1 Fehlerpixel nach Bildung.
- MA, t≤4096, Organismus 61, φ=90°: erste exakte Form t=31, erster Fehler t=41, erste Erholung t=43, Endfehler 0. Maximal 1 Fehlerpixel nach Bildung.

## Regionale Winkel und verborgene Zustände

Vier zusätzliche gepaarte Organismen, einer je φ. Regionen: Figur20, direkter Rand39, Abstand2–7:244, fern≥8:273 Zellen. Früh: Winkelinkremente1…48 und h0…48; spät256…512; lang1024…4096. Die folgende Tabelle enthält Mittelwerte der regionalen Statistiken über die vier Organismen. Rohdaten einschließlich individueller Abweichungen stehen in `individual_regions.tsv`. `regional.tsv` enthält zusätzlich alle 400er-Messungen.

| Arm | Fenster | Figur exakt im Fenster /4 | Region | θ-RMS rad/Schritt | Netto-Umdr. | Ankerabstand rad | h-RMS16D | h-Schritt-RMS |
|---|---|---|---|---|---|---|---|---|
| K | 0…48 | 0 | Figur | 0.11647 | -0.15151 | 1.4355 | 1.5968 | 0.25083 |
| K | 0…48 | 0 | Rand | 0.1368 | -0.42347 | 1.537 | 1.5651 | 0.22987 |
| K | 0…48 | 0 | Umgebung | 0.18443 | -1.3494 | 1.4763 | 1.1898 | 0.13148 |
| K | 0…48 | 0 | Fern | 0.19173 | -1.4482 | 1.4904 | 1.0344 | 0.10149 |
| K | 256…512 | 4 | Figur | 0.053119 | 1.6877 | 1.518 | 0.035454 | 0.0027497 |
| K | 256…512 | 4 | Rand | 0.00083327 | -0.00022051 | 1.5655 | 0.0099032 | 0.0010798 |
| K | 256…512 | 4 | Umgebung | 0.18995 | -7.7225 | 1.568 | 0.0097318 | 0.0016909 |
| K | 256…512 | 4 | Fern | 0.19318 | -7.871 | 1.5721 | 1.5779e-08 | 6.3914e-09 |
| K | 1024…4096 | 4 | Figur | 0.05228 | 19.887 | 1.5006 | 0.035832 | 0.0026522 |
| K | 1024…4096 | 4 | Rand | 0.00087622 | -1.0857e-05 | 1.5656 | 0.0099071 | 0.0010623 |
| K | 1024…4096 | 4 | Umgebung | 0.18994 | -92.663 | 1.5735 | 0.0097286 | 0.0016873 |
| K | 1024…4096 | 4 | Fern | 0.19318 | -94.451 | 1.5718 | 1.7324e-08 | 6.643e-09 |
| M | 0…48 | 0 | Figur | 0.10611 | -0.32175 | 1.544 | 1.5507 | 0.2416 |
| M | 0…48 | 0 | Rand | 0.13169 | -0.3005 | 1.5159 | 1.5389 | 0.22242 |
| M | 0…48 | 0 | Umgebung | 0.16806 | -1.0559 | 1.5059 | 1.276 | 0.14413 |
| M | 0…48 | 0 | Fern | 0.18861 | -1.4005 | 1.4455 | 1.0489 | 0.10546 |
| M | 256…512 | 4 | Figur | 0.011764 | -0.26777 | 1.7179 | 0.011162 | 0.00026123 |
| M | 256…512 | 4 | Rand | 0.0001425 | -6.3719e-06 | 1.5699 | 0.0022707 | 7.6707e-05 |
| M | 256…512 | 4 | Umgebung | 0.044769 | -1.6541 | 1.567 | 0.0010163 | 5.8717e-05 |
| M | 256…512 | 4 | Fern | 0.048664 | -1.9828 | 1.5682 | 3.6943e-09 | 9.2222e-10 |
| M | 1024…4096 | 4 | Figur | 0.010994 | -2.9906 | 1.765 | 0.012712 | 0.00025007 |
| M | 1024…4096 | 4 | Rand | 0.00014266 | 1.2887e-05 | 1.5698 | 0.002554 | 7.5715e-05 |
| M | 1024…4096 | 4 | Umgebung | 0.044879 | -19.902 | 1.5621 | 0.0010365 | 5.8861e-05 |
| M | 1024…4096 | 4 | Fern | 0.048664 | -23.793 | 1.5647 | 5.326e-09 | 1.019e-09 |
| A | 0…48 | 0 | Figur | 0.11212 | -0.31636 | 1.519 | 1.5818 | 0.24553 |
| A | 0…48 | 0 | Rand | 0.13553 | -0.43261 | 1.5124 | 1.5474 | 0.22541 |
| A | 0…48 | 0 | Umgebung | 0.18255 | -1.3292 | 1.4531 | 1.1689 | 0.12784 |
| A | 0…48 | 0 | Fern | 0.19031 | -1.4328 | 1.4648 | 1.0279 | 0.098515 |
| A | 256…512 | 4 | Figur | 0.0031027 | 0.045157 | 1.7376 | 0.0028182 | 0.00022972 |
| A | 256…512 | 4 | Rand | 0.00088787 | -9.9453e-05 | 1.5619 | 0.0069978 | 0.0011415 |
| A | 256…512 | 4 | Umgebung | 0.18917 | -7.6901 | 1.5655 | 0.01141 | 0.0019774 |
| A | 256…512 | 4 | Fern | 0.1925 | -7.843 | 1.5676 | 2.0948e-08 | 8.6138e-09 |
| MA | 0…48 | 0 | Figur | 0.1078 | -0.35068 | 1.5732 | 1.5523 | 0.23567 |
| MA | 0…48 | 0 | Rand | 0.13228 | -0.32115 | 1.5165 | 1.534 | 0.2186 |
| MA | 0…48 | 0 | Umgebung | 0.16987 | -1.1191 | 1.4968 | 1.2285 | 0.13447 |
| MA | 0…48 | 0 | Fern | 0.18836 | -1.4043 | 1.4413 | 1.0292 | 0.098692 |
| MA | 256…512 | 4 | Figur | 0.020037 | -0.47411 | 1.771 | 0.011519 | 0.00041219 |
| MA | 256…512 | 4 | Rand | 9.5447e-05 | 3.1986e-07 | 1.5691 | 0.0022955 | 9.397e-05 |
| MA | 256…512 | 4 | Umgebung | 0.066323 | -2.4953 | 1.5623 | 0.0012334 | 8.596e-05 |
| MA | 256…512 | 4 | Fern | 0.072224 | -2.9427 | 1.5708 | 2.5997e-09 | 7.0809e-10 |
| MA | 1024…4096 | 4 | Figur | 0.020432 | -5.8148 | 1.789 | 0.012039 | 0.00042725 |
| MA | 1024…4096 | 4 | Rand | 0.00010325 | 6.319e-06 | 1.5691 | 0.0024084 | 9.8239e-05 |
| MA | 1024…4096 | 4 | Umgebung | 0.066379 | -29.947 | 1.5662 | 0.0012672 | 8.8018e-05 |
| MA | 1024…4096 | 4 | Fern | 0.072224 | -35.312 | 1.5708 | 4.8984e-09 | 9.595e-10 |

Frühe Fenster enthalten erwartungsgemäß die Bildung der Figur; fehlende durchgehende Exaktheit in 0…48 ist dort kein Erhaltungsfehler. Späte/alte Diagnostikfenster müssen anhand der daneben ausgewiesenen Exaktheit beurteilt werden. Winkelmuster innerhalb des F werden ausschließlich beschrieben, niemals an einem Sollwinkel bewertet.

### Ferner Hintergrund im gemeinsamen Fenster 256…512

M senkt die ferne Winkel-RMS im Fenster 256…512 um 74.8%. Im langen Fenster 1024…4096 bleibt die Reduktion bei 74.8%: 0.19318→0.04866rad/Schritt. Die mittleren Netto-Umdrehungen ändern sich dort von -94.45 auf -23.79. Das ist eine langsamere fortlaufende Rotation, kein Stillstand.

| Arm | θ-RMS | Reduktion zu K | Rotierender Anteil | Zeitliches R | Räumliches R | Nachbar-PLV | Nachbar-cos | Ankerkosten |
|---|---|---|---|---|---|---|---|---|
| K | 0.19318 | 0.0% | 1 | 0.012252 | 0.6161 | 1 | 0.456 | 1.0016 |
| M | 0.048664 | 74.8% | 1 | 0.0047661 | 0.60636 | 1 | 0.81926 | 0.99784 |
| A | 0.1925 | 0.4% | 1 | 0.015647 | 0.22642 | 1 | 0.1372 | 0.99766 |
| MA | 0.072224 | 62.6% | 1 | 0.015462 | 0.0052452 | 1 | 0.75184 | 1 |

Auch nach der Dämpfung rotieren die fernen Zellen im späten Fenster weiter. Der mittlere absolute Abstand zur Anfangspolarität bleibt ungefähr π/2 und die Ankerkosten ungefähr1: keine dauerhafte Rückkehr zu φ. Der reine Anker wirkt nur im beaufsichtigten frühen Fenster und setzt sich hier nicht als später Winkelanker durch. Die Bewegungsstrafe ist der wirksame Dämpfungsanteil dieses Vergleichs; MA liefert keinen Beleg, dass zusätzliches Anchoring die Rotation beseitigt.

Eine hohe zeitliche Nachbar-PLV bedeutet konstante relative Phasen, auch bei fortgesetzter gemeinsamer Rotation. Sie ist weder Stillstand noch zwingend gleiche Nachbarrichtung. Räumliches R und mittleres Nachbar-cos erlauben diese Unterscheidung. Die früher fast räumlich einheitliche Rotation kann nach Fine-Tuning stark unterschiedliche, aber zeitlich gebundene Phasen haben.

### Alle 16 h-Komponenten und mögliche Kompensation

`channels.tsv` enthält pro Organismus, Region und Kanal die zeitliche RMS und Schritt-RMS; die NPZ-Dateien die vollständigen Zellstatistiken, räumliche Gradienten, lokale PCA, Logit-Streuung und Sättigungen. `03_hidden_dynamics_maps.png` zeigt sämtliche16 Kanal-RMS im späten Fenster. Der ferne h-Hintergrund bleibt bei allen vier Armen praktisch zeitkonstant, während θ weiter rotiert. Es gibt dort keinen Hinweis auf eine Verlagerung der unterdrückten Winkelbewegung in erhöhte h-Dynamik. Die h-Dynamik in Figur und Rand ist hiervon getrennt zu beurteilen und ist keine einheitliche Funktion der θ-Bewegung.

| Arm | Fenster | Region | h-RMS | RMSΔh | Räumlicher Gradient | PCA-PR aktiv | Logit-SD | Readout gesättigt | h gesättigt |
|---|---|---|---|---|---|---|---|---|---|
| K | 256…512 | Figur | 0.035454 | 0.0027497 | 0.79546 | 1.0926 | 0.14584 | 1 | 0.0080891 |
| K | 256…512 | Rand | 0.0099032 | 0.0010798 | 2.6103 | 1.2179 | 0.017646 | 1 | 0 |
| K | 256…512 | Umgebung | 0.0097318 | 0.0016909 | 0.1152 | 1.8151 | 0.018479 | 1 | 0 |
| K | 256…512 | Fern | 1.5779e-08 | 6.3914e-09 | 1.9087e-07 | — | 4.418e-08 | 1 | 0 |
| K | 1024…4096 | Figur | 0.035832 | 0.0026522 | 0.7967 | 1.0804 | 0.14749 | 1 | 0.0080266 |
| K | 1024…4096 | Rand | 0.0099071 | 0.0010623 | 2.6103 | 1.2238 | 0.017646 | 1 | 0 |
| K | 1024…4096 | Umgebung | 0.0097286 | 0.0016873 | 0.11526 | 1.8354 | 0.018343 | 1 | 0 |
| K | 1024…4096 | Fern | 1.7324e-08 | 6.643e-09 | 2.0178e-07 | — | 6.1679e-08 | 1 | 0 |
| M | 256…512 | Figur | 0.011162 | 0.00026123 | 0.81266 | 1.0232 | 0.045896 | 1 | 0.01875 |
| M | 256…512 | Rand | 0.0022707 | 7.6707e-05 | 2.5741 | 1.0403 | 0.0043537 | 1 | 0 |
| M | 256…512 | Umgebung | 0.0010163 | 5.8717e-05 | 0.11208 | 1.7623 | 0.0018642 | 1 | 0 |
| M | 256…512 | Fern | 3.6943e-09 | 9.2222e-10 | 9.3786e-08 | — | 2.2188e-08 | 1 | 0 |
| M | 1024…4096 | Figur | 0.012712 | 0.00025007 | 0.81065 | 1.023 | 0.052236 | 1 | 0.01875 |
| M | 1024…4096 | Rand | 0.002554 | 7.5715e-05 | 2.5754 | 1.0482 | 0.0049321 | 1 | 0 |
| M | 1024…4096 | Umgebung | 0.0010365 | 5.8861e-05 | 0.11209 | 2.0935 | 0.0019192 | 1 | 0 |
| M | 1024…4096 | Fern | 5.326e-09 | 1.019e-09 | 9.5081e-08 | — | 4.9012e-08 | 1 | 0 |
| A | 256…512 | Figur | 0.0028182 | 0.00022972 | 0.79351 | 1.0737 | 0.011791 | 1 | 0.01875 |
| A | 256…512 | Rand | 0.0069978 | 0.0011415 | 2.6018 | 1.2039 | 0.012581 | 1 | 0 |
| A | 256…512 | Umgebung | 0.01141 | 0.0019774 | 0.12179 | 1.8954 | 0.021943 | 1 | 0 |
| A | 256…512 | Fern | 2.0948e-08 | 8.6138e-09 | 2.2788e-07 | — | 8.3528e-08 | 1 | 0 |
| MA | 256…512 | Figur | 0.011519 | 0.00041219 | 0.80679 | 1.0922 | 0.046488 | 1 | 0.01875 |
| MA | 256…512 | Rand | 0.0022955 | 9.397e-05 | 2.5688 | 1.0739 | 0.0045129 | 1 | 0 |
| MA | 256…512 | Umgebung | 0.0012334 | 8.596e-05 | 0.1127 | 1.634 | 0.0021645 | 1 | 0 |
| MA | 256…512 | Fern | 2.5997e-09 | 7.0809e-10 | 8.2509e-08 | — | 4.3526e-09 | 1 | 0 |
| MA | 1024…4096 | Figur | 0.012039 | 0.00042725 | 0.80757 | 1.0742 | 0.048539 | 1 | 0.01875 |
| MA | 1024…4096 | Rand | 0.0024084 | 9.8239e-05 | 2.5684 | 1.1149 | 0.0047471 | 1 | 0 |
| MA | 1024…4096 | Umgebung | 0.0012672 | 8.8018e-05 | 0.1127 | 1.8793 | 0.0022022 | 1 | 0 |
| MA | 1024…4096 | Fern | 4.8984e-09 | 9.595e-10 | 9.063e-08 | — | 1.0145e-08 | 1 | 0 |

Nahezu konstantes fernes h hat keine verlässlich schätzbare lokale PCA-Dimension; fehlende PR-Werte sind als solche belassen. Numerische Float32-Reste im Bereich etwa10⁻⁸ sind kein belastbarer dynamischer Effekt. Spektren/Korrelationen sind nur ergänzende deskriptive Messungen und werden für praktisch konstante Signale maskiert.

## Audit, Reproduktion und Aufwand

Alle Implementierungsprüfungen bestanden: Periodizität/Modulo, Normalisierung, Gradienten, F-Maskierung, vier gemeinsame Rotationen, bitgleicher K-Referenzschritt und bitgleiche Wiederaufnahme. MA-Smoke: 0.03481s/Update, 561.3MiB CUDA-Peak. Details und Float32-Abweichungen stehen in `audit.json`; Gradientenmessungen in `calibration.json`.

Training aller vier Arme zusammen: 112.23s geloggte Update-Walltime, einschließlich Datenzug und Losslogging, ohne Validierung und Graph-Capture. Phase4: Kohortenauswertungen zusammen 83.06s; wiederaufgenommener Analyseprozess 16.89s. Die ergänzten Dynamikberichte enthalten jeweils ihre eigene Walltime. Die vorherigen 128er-/400er-Analysen besitzen keine separat instrumentierte Gesamtdauer; dafür wird keine Kernelzeit erfunden. Alle GPU-Jobs liefen seriell auf der zugewiesenen physischen GPU1.

Die erste Phase4-Ausführung beendete alle Kohortentests und stoppte anschließend vor der Dynamikanalyse wegen einer lokalen Variablen namens `time`, die das importierte Modul überschattete. Nach Umbenennung wurden die bereits gespeicherten, hashgeprüften Testergebnisse wiederverwendet. Auswahlplan und Langzeit-Auswahl wurden nicht nachträglich geändert; ursprünglicher Fehlerlog `phase4_attempt1.log`, Fortsetzungslog `phase4.log`. Dies beeinflusste weder Training noch Kohortenergebnisse.

`verify.py` prüft Quellhash, byteidentische Architektur/Ziele/Protokoll, gleiche Anfangs- und Optimizerzustände, alle800 tatsächlichen Updates je Arm, gepaarte Generatorzustände und Testeingaben, Auswahlkriterium, archivierte Prüfsummen, strenge Erfolgsmetriken und die exakte128→512-Fortsetzung. Die Datei `verification.json` dokumentiert den Lauf; `manifest.sha256` sichert die gelieferten Dateien.

## Schlussfolgerung und Grenzen

Die zentrale Frage ist teilweise positiv beantwortet: Mit der Bewegungsstrafe lässt sich die Hintergrundrotation in diesem bereits erfolgreichen Modell deutlich dämpfen und zugleich seine vierfach vorgegebene F-Morphogenese bis t=4096 in sämtlichen128 geprüften Starts erhalten. Eine Beseitigung der fortlaufenden Rotation oder eine langfristige Bindung der Außenwinkel an φ wurde nicht erreicht. MA zeigt zudem einen seltenen Erhaltungsfehler; A ist kein Nachweis einer beruhigten Lösung.

Geprüft wurden ein Ausgangsnetz, eine gemeinsame Dosis und höchstens800 neue Updates je Arm. Die Messungen belegen beobachtete Zuverlässigkeit auf den angegebenen Starts und Horizonten, keine mathematische Stabilitätsgarantie oder allgemeine Replikationsrate. Weitere Dosen, Trainingsfenster jenseits48 oder unabhängige Neutrainings wären separate Experimente und wurden hier nicht durchgeführt.

![Formation und Erhaltung](01_formation_preservation.png)

![Regionale Polaritätsdynamik](02_regional_polarity.png)

![Verborgene Dynamik und Winkelkarten](03_hidden_dynamics_maps.png)

## Ergänzende Diagnosekorrektur und vollständige Zeitbilanz

Bei der abschließenden Konsistenzprüfung fiel auf, dass die zusätzliche Vier-Pose-Diagnose ihren Tensor außerhalb des CUDA-Graphs neu zuwies. Dadurch blieben diese **diagnostischen** Fehlerzahlen innerhalb eines Rolloutabschnitts stehen. Der primäre vorgeschriebene Fehlerpixel-/Soft-IoU-Stream und die frühe Checkpointvalidierung verwenden andere Tensoren und waren davon nicht betroffen. `Observer` hält nun einen festen Speicherpuffer und aktualisiert ihn per `copy_`.

Alle 18 betroffenen Kohortenauswertungen wurden wiederholt. Für **jedes** gespeicherte Array außer der korrigierten Vier-Pose-Diagnose wurde bitgleiche Identität mit der Originalauswertung geprüft: Fehlerpixel, Soft-IoU, Ereignisse, Anfangs- und Endzustände, Posen und Beispielframes. Alle Formation-/Erhaltungszahlen und sämtliche Auswahlentscheidungen blieben unverändert. Die Originaldateien stehen jeweils in `diagnostic_originals/`; das 400er-Archiv hat einen transparent ergänzten Prüfsummenindex einschließlich des ursprünglichen Index. Details und vorher/nachher SHA-256: `diagnostic_correction.json`. Zusatzaufwand: 93.16s Prozess-Walltime einschließlich Prüfung und Ausgabe. Der Diagnosefehler wurde auch in die isolierte Auswertungsimplementierung korrigiert; ältere Aufgabenordner bleiben unverändert.

| Stufe | Prozess-Walltime s (ca.) |
|---|---|
| audit | 7.3766 |
| phase1 | 64.206 |
| phase2_400 | 11.952 |
| phase3 | 64.481 |
| phase2_800 | 11.911 |

Diese historischen Stufenzeiten wurden auf dem Server aus Erstellzeit des jeweiligen Logs bis zur abgeschlossenen Ergebnisdatei rekonstruiert (Startauflösung1s). Sie enthalten Graph-Setup, Validierung und Ausgabe; sie sind keine CUDA-Profiler-Kernelzeiten. Phase4-Kohorten, anschließende Analyse und Diagnosewiederholung sind separat instrumentiert und oben angegeben. In Summe liegt der GPU-Prozessaufwand einschließlich der Diagnosekorrektur in der Größenordnung weniger Minuten. SSH-/Transfer- und Berichtszeit gehören nicht zur Rechenzeit.
