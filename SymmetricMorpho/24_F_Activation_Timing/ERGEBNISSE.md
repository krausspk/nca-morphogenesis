# Task24: Zeitliche Morphogenese-Karte des F

**Die Video-Hypothese bestätigt sich im Primärtest:** In allen 128 unabhängigen Starts ist (u=0,v=+1) bei t=2 die einzige erste schwarze Zelle — sowohl unter den 20 F-Zellen als auch im gesamten576-Zellen-Grid. Bei10° bleibt diese Zelle in allen 64 Starts die einzige erste Zelle;63-mal bei 2 und einmal bereits bei 1.

## 1. Was bedeutet schwarz und stabil?

Schwarz genau bei Logit>0 (Sigmoid>0,5); Gleichheit bleibt weiß. t=0 wird mitgemessen. first_on ist der erste schwarze Zeitpunkt. stable_on ist der früheste Zeitpunkt, ab dem die Zelle in jedem erfassten Schritt bis einschließlich128 schwarz bleibt. Das ist keine unbegrenzte Stabilität. Fehlende Werte sind−1. Statistiken werden pro festem Pixel über Organismen berechnet, nicht mit Zellen als unabhängigen Replikaten.

Die Originalgeometrie ist geprüft: u rechts, v oben, (row,col)=(-v,u). Der mittlere Querbalken liegt bei v=+1 und u=−4…+1; die Zelle über dem Seed gehört dazu. Die Seedzelle selbst ist Hintergrund. Alle Starts haben bei t=0 ein vollständig weißes Readout.

## 2. Erste Zelle und frühe Nachbarwerte

| σ | Starts | oben allein zuerst im F | oben allein zuerst im Grid | first_on oben =2 | first_on oben =1 | zuerst Hintergrund |
|---|---|---|---|---|---|---|
| 0 | 128 | 128 | 128 | 128 | 0 | 0 |
| 10 | 64 | 64 | 64 | 63 | 1 | 0 |

| σ | Logit oben bei 2 Mittel | 10–90% | Min–Max | Sigmoid Mittel |
|---|---|---|---|---|
| 0 | 0.970 | 0.822…1.136 | 0.622…1.297 | 0.724 |
| 10 | 0.931 | 0.729…1.097 | 0.546…1.452 | 0.716 |

Bei t=2 liegt diese Zelle in allen Starts klar über der 0-Schwelle; das mittlere Sigmoid von etwa 0,72 bedeutet aber keine nahezu1 gesättigte Schwarz-Konfidenz. Im einzigen10°-Start mit first_on=1 beträgt der Logit bei 1 ungefähr0,133 (Sigmoid≈0,533), also eine frühe, noch schwellennahe Überschreitung. Es wird keine neue Schwelle eingeführt. Die fünf Nachbar-Logitkurven zeigen Messwerte, keine Zerlegung in Updatebeiträge.

Alle Zeitpunkte 0…128 mit Mittel/SD, Median,10–90%, Min/Max, Sigmoidwerten und Schwarzquoten für Seed/oben/unten/links/rechts stehen in neighbors.tsv. Die Figur zeigt0…8 mit identischen Achsen. Als Zahlenkontrolle bei 1/2:

| σ | t | Zelle | schwarz / n | Logit Median | 10–90% |
|---|---|---|---|---|---|
| 0 | 1 | seed | 0/128 | -3.554 | -3.650…-3.441 |
| 0 | 1 | above | 0/128 | -0.288 | -0.393…-0.138 |
| 0 | 1 | below | 0/128 | -1.039 | -1.144…-0.909 |
| 0 | 1 | left | 0/128 | -0.800 | -0.953…-0.698 |
| 0 | 1 | right | 0/128 | -1.092 | -1.266…-0.956 |
| 0 | 2 | seed | 0/128 | -5.556 | -5.653…-5.436 |
| 0 | 2 | above | 128/128 | 0.958 | 0.822…1.136 |
| 0 | 2 | below | 0/128 | -1.320 | -1.434…-1.208 |
| 0 | 2 | left | 0/128 | -0.728 | -0.895…-0.600 |
| 0 | 2 | right | 0/128 | -1.442 | -1.689…-1.219 |
| 10 | 1 | seed | 0/64 | -3.539 | -3.662…-3.436 |
| 10 | 1 | above | 1/64 | -0.298 | -0.422…-0.178 |
| 10 | 1 | below | 0/64 | -1.006 | -1.136…-0.875 |
| 10 | 1 | left | 0/64 | -0.800 | -0.947…-0.623 |
| 10 | 1 | right | 0/64 | -1.107 | -1.259…-0.923 |
| 10 | 2 | seed | 0/64 | -5.557 | -5.671…-5.408 |
| 10 | 2 | above | 64/64 | 0.928 | 0.729…1.097 |
| 10 | 2 | below | 0/64 | -1.284 | -1.423…-1.148 |
| 10 | 2 | left | 0/64 | -0.696 | -0.960…-0.400 |
| 10 | 2 | right | 0/64 | -1.417 | -1.798…-1.014 |

## 3. Räumliche Reihenfolge: überwiegend reproduzierbare partielle Ordnung

| σ | Ungeordnete Paare | Relation in allen Starts identisch | Paare mit irgendeinem Gleichstand | Paare mit beiden strikten Reihenfolgen | Mittlere modale Relationshäufigkeit |
|---|---|---|---|---|---|
| 0 | 190 | 153 | 30 | 25 | 0.968 |
| 10 | 190 | 131 | 39 | 49 | 0.950 |

Die20 Pixel liefern190 unterschiedliche ungeordnete Paare. Vergleichsrelation ist jeweils<,= oder>; eine Relation kann in allen Starts identisch auch dann sein, wenn sie ein Gleichstand ist. Viele Paare sind fest geordnet, nahe beieinander liegende Aktivierungszeiten zeigen Gleichstände und Vertauschungen. Deshalb wird kein eindeutiges Totalranking erzwungen. Paarzahlen sind deskriptive Merkmale dieser Organismen, keine 190 unabhängigen statistischen Replikate. pair_order.tsv enthält beide Richtungen, alle Rohzählungen, explizite Nenner/Fehlwerte und P(<),P(=),P(>). Alle frühesten Gleichstände sind vollständig in results.json/earliest_events dokumentiert.

### Pro Zielpixel: erste und bis 128 stabile Schwarzfärbung

| σ | Pixel | (u,v) | first Median [10–90%] | stable Median [10–90%] | first Mittel ± SD | stable Mittel ± SD | nie / nicht stabil | transient / n |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | (-4,4) | 23 [22–23] | 23 [22–23] | 22.55 ± 0.50 | 22.55 ± 0.50 | 0/0 | 0/128 |
| 0 | 2 | (-3,4) | 17 [17–17] | 17 [17–17] | 16.91 ± 0.31 | 16.91 ± 0.31 | 0/0 | 0/128 |
| 0 | 3 | (-2,4) | 14 [13–14] | 14 [13–14] | 13.63 ± 0.48 | 13.63 ± 0.48 | 0/0 | 0/128 |
| 0 | 4 | (-1,4) | 12 [12–13] | 12 [12–13] | 12.25 ± 1.36 | 12.76 ± 2.63 | 0/0 | 8/128 |
| 0 | 5 | (0,4) | 17 [16–17] | 17 [16–17] | 16.88 ± 0.40 | 16.88 ± 0.40 | 0/0 | 0/128 |
| 0 | 6 | (1,4) | 13 [13–13] | 13 [13–13] | 12.95 ± 0.37 | 12.95 ± 0.37 | 0/0 | 0/128 |
| 0 | 7 | (2,4) | 16 [16–17] | 16 [16–17] | 16.34 ± 0.48 | 16.34 ± 0.48 | 0/0 | 0/128 |
| 0 | 8 | (3,4) | 23 [22–24] | 23 [22–24] | 22.98 ± 0.59 | 22.98 ± 0.59 | 0/0 | 0/128 |
| 0 | 9 | (-4,3) | 24 [22–25] | 24 [22–25] | 23.54 ± 1.03 | 23.54 ± 1.03 | 0/0 | 0/128 |
| 0 | 10 | (-4,2) | 26 [25–26] | 26 [25–26] | 25.80 ± 0.42 | 25.80 ± 0.42 | 0/0 | 0/128 |
| 0 | 11 | (-4,1) | 18 [17–18] | 18 [17–18] | 17.67 ± 0.56 | 17.67 ± 0.56 | 0/0 | 0/128 |
| 0 | 12 | (-3,1) | 11 [11–11] | 11 [11–11] | 10.91 ± 0.28 | 10.91 ± 0.28 | 0/0 | 0/128 |
| 0 | 13 | (-2,1) | 6 [6–7] | 6 [6–7] | 6.29 ± 0.46 | 6.29 ± 0.46 | 0/0 | 0/128 |
| 0 | 14 | (-1,1) | 3 [3–4] | 3 [3–4] | 3.27 ± 0.45 | 3.27 ± 0.45 | 0/0 | 0/128 |
| 0 | 15 | (0,1) | 2 [2–2] | 2 [2–2] | 2.00 ± 0.00 | 2.00 ± 0.00 | 0/0 | 0/128 |
| 0 | 16 | (1,1) | 5 [4–5] | 5 [4–5] | 4.80 ± 0.40 | 4.80 ± 0.40 | 0/0 | 0/128 |
| 0 | 17 | (-4,0) | 15 [14–17] | 15 [14–17] | 15.27 ± 1.08 | 15.27 ± 1.08 | 0/0 | 0/128 |
| 0 | 18 | (-4,-1) | 16 [15–16] | 16 [15–16] | 15.88 ± 0.40 | 15.88 ± 0.40 | 0/0 | 0/128 |
| 0 | 19 | (-4,-2) | 20 [20–21] | 20 [20–21] | 20.30 ± 0.51 | 20.30 ± 0.51 | 0/0 | 0/128 |
| 0 | 20 | (-4,-3) | 27 [26–28] | 27 [26–28] | 27.02 ± 0.67 | 27.02 ± 0.67 | 0/0 | 0/128 |
| 10 | 1 | (-4,4) | 23 [22–24] | 23 [22–24] | 22.72 ± 0.81 | 22.72 ± 0.81 | 0/0 | 0/64 |
| 10 | 2 | (-3,4) | 17 [17–17.7] | 17 [17–17.7] | 17.06 ± 0.39 | 17.06 ± 0.39 | 0/0 | 0/64 |
| 10 | 3 | (-2,4) | 14 [13–14] | 14 [13–14] | 13.77 ± 0.46 | 13.95 ± 1.71 | 0/0 | 1/64 |
| 10 | 4 | (-1,4) | 12 [12–24] | 13 [12–25] | 14.83 ± 5.14 | 16.97 ± 6.04 | 0/0 | 12/64 |
| 10 | 5 | (0,4) | 17 [16–17] | 17 [16–17] | 17.20 ± 2.18 | 17.20 ± 2.18 | 0/0 | 0/64 |
| 10 | 6 | (1,4) | 13 [13–14] | 13 [13–14] | 13.25 ± 1.57 | 13.91 ± 2.90 | 0/0 | 4/64 |
| 10 | 7 | (2,4) | 16 [16–17] | 16 [16–17] | 16.42 ± 0.56 | 16.58 ± 1.43 | 0/0 | 1/64 |
| 10 | 8 | (3,4) | 23 [22–24] | 23 [22–24] | 23.09 ± 0.85 | 23.45 ± 2.26 | 0/0 | 2/64 |
| 10 | 9 | (-4,3) | 25 [22–26] | 25 [22–26] | 24.31 ± 1.70 | 24.31 ± 1.70 | 0/0 | 0/64 |
| 10 | 10 | (-4,2) | 26 [25–27] | 26 [25–27] | 26.19 ± 0.79 | 26.19 ± 0.79 | 0/0 | 0/64 |
| 10 | 11 | (-4,1) | 18 [17–19] | 18 [17–19] | 17.86 ± 0.99 | 17.86 ± 0.99 | 0/0 | 0/64 |
| 10 | 12 | (-3,1) | 11 [10–12] | 11 [10–12] | 10.92 ± 0.67 | 10.92 ± 0.67 | 0/0 | 0/64 |
| 10 | 13 | (-2,1) | 6 [6–7] | 6 [6–7] | 6.47 ± 0.50 | 6.47 ± 0.50 | 0/0 | 0/64 |
| 10 | 14 | (-1,1) | 3 [3–4] | 3 [3–4] | 3.30 ± 0.46 | 3.30 ± 0.46 | 0/0 | 0/64 |
| 10 | 15 | (0,1) | 2 [2–2] | 2 [2–2] | 1.98 ± 0.12 | 1.98 ± 0.12 | 0/0 | 0/64 |
| 10 | 16 | (1,1) | 5 [4–5] | 5 [4–5] | 4.77 ± 0.43 | 4.77 ± 0.43 | 0/0 | 0/64 |
| 10 | 17 | (-4,0) | 15 [13.3–16] | 15 [13.3–16] | 14.70 ± 1.12 | 14.70 ± 1.12 | 0/0 | 0/64 |
| 10 | 18 | (-4,-1) | 16 [15–16] | 16 [15–16] | 15.88 ± 0.52 | 15.88 ± 0.52 | 0/0 | 0/64 |
| 10 | 19 | (-4,-2) | 20 [20–21] | 20 [20–21] | 20.42 ± 0.69 | 20.42 ± 0.69 | 0/0 | 0/64 |
| 10 | 20 | (-4,-3) | 27 [26–28] | 27 [26–28] | 27.20 ± 0.98 | 27.23 ± 0.98 | 0/2 | 2/64 |

Mittel/SD/Quantile werden nur unter beobachteten Ereignissen berechnet; fehlende Werte werden nicht auf 128 gesetzt. Bei10° fehlen zwei stable_on-Werte der unteren Stammzelle(u=−4,v=−3), also2/64 bzw.3,125% für dieses Pixel. Alle first_on-Werte sind beobachtet. Quantile sind linear interpoliert und dürfen daher nichtganzzahlig sein. Vollständige Fehlerraten und Wechselzahlen stehen in target_summary.tsv/target_organisms.tsv.

## 4. first_on ist nicht immer stable_on

Bei0° zeigen 8 von 2560 Pixel-Organismus-Paaren in 8/128 Organismen vorübergehende Zielaktivierung; bei 10° 22 von 1280 Paaren in 19/64 Organismen. Gemeint ist first_on<stable_on oder first_on beobachtet, aber stable_on fehlend.

| σ | (u,v) | betroffene Starts | stable fehlt | Max. Verzögerung bei Rückkehr | Mean Wechsel insgesamt / Max |
|---|---|---|---|---|---|
| 0 | (-1,4) | 8/128 | 0 | 10 | 1.125 / 3 |
| 10 | (-2,4) | 1/64 | 0 | 12 | 1.031 / 3 |
| 10 | (-1,4) | 12/64 | 0 | 15 | 1.375 / 3 |
| 10 | (1,4) | 4/64 | 0 | 12 | 1.125 / 3 |
| 10 | (2,4) | 1/64 | 0 | 10 | 1.031 / 3 |
| 10 | (3,4) | 2/64 | 0 | 13 | 1.062 / 3 |
| 10 | (-4,-3) | 2/64 | 2 | — | 1.031 / 2 |

Im Primärtest beschränkt sich dies auf die obere Querbalkenzelle(−1,+4):8/128 Starts, jeweils drei Wechsel Weiß→Schwarz→Weiß→Schwarz. Die Median-Karten können seltene Episoden verdecken; deshalb sind SD, Einzelwerte und Übergangszahlen mitgeliefert. Bei10° sind mehrere obere Balkenzellen betroffen und in zwei Starts verliert die unterste Stammzelle ihre Schwarzfärbung ohne Rückkehr bis 128.

## 5. Vorübergehend schwarze Hintergrundzellen

| σ | je Organismus irgendwann schwarz, Mittel [Min–Max] | max. gleichzeitig falsch schwarz [Min–Max] | größter Anteil von 556 | Hintergrundpositionen jemals in Kohorte | Hintergrund schwarz bei 128 |
|---|---|---|---|---|---|
| 0 | 9.977 [9–10] | 6.664 [6–7] | 1.259% | 10 | 0 |
| 10 | 11.359 [9–17] | 7.000 [5–8] | 1.439% | 29 | 0 |

In jeder Kohorte gibt es zeitweilige falsche Schwarzfärbung, aber nie einen Hintergrundpixel vor oder gleich früh mit dem allerersten F-Pixel. Bei128 sind sämtliche556 Hintergrundzellen aller Starts wieder weiß. Das sind unerwünschte Readouts, keine als Zielaktivierung umgedeuteten Hintergrundereignisse. Die556 Positionen umfassen auch den Seed und nicht nur die nahe F-Umgebung.

Häufigste Hintergrundpositionen (gleich häufige werden nach Koordinate geordnet, keine Auswahl einzelner Organismen):

| σ | (u,v) | jemals schwarz / n | first Median beobachtet | schwarze Samples Mittel / Max |
|---|---|---|---|---|
| 0 | (-3,-3) | 128/128 | 19.0 | 8.242 / 9 |
| 0 | (-3,-2) | 128/128 | 14.0 | 10.414 / 12 |
| 0 | (-3,-1) | 128/128 | 10.0 | 15.531 / 18 |
| 0 | (-3,0) | 128/128 | 8.0 | 17.234 / 19 |
| 0 | (-2,-2) | 128/128 | 11.0 | 5.352 / 7 |
| 0 | (-2,-1) | 128/128 | 7.0 | 6.727 / 8 |
| 0 | (-2,0) | 128/128 | 5.0 | 7.609 / 9 |
| 0 | (2,1) | 128/128 | 10.0 | 11.031 / 13 |
| 0 | (-2,-3) | 127/128 | 15.0 | 3.062 / 5 |
| 0 | (0,2) | 126/128 | 8.0 | 3.742 / 6 |
| 10 | (-3,-3) | 64/64 | 19.0 | 8.156 / 12 |
| 10 | (-3,-2) | 64/64 | 14.0 | 10.266 / 14 |
| 10 | (-3,-1) | 64/64 | 11.0 | 14.250 / 20 |
| 10 | (-3,0) | 64/64 | 8.0 | 17.672 / 38 |
| 10 | (-2,-1) | 64/64 | 7.5 | 6.562 / 9 |
| 10 | (-2,0) | 64/64 | 5.0 | 7.359 / 10 |
| 10 | (2,1) | 64/64 | 10.0 | 10.828 / 15 |
| 10 | (-2,-2) | 63/64 | 11.0 | 5.438 / 8 |
| 10 | (0,2) | 62/64 | 7.0 | 4.984 / 22 |
| 10 | (-2,-3) | 50/64 | 15.0 | 2.766 / 7 |
| 10 | (-1,2) | 19/64 | 11.0 | 1.438 / 10 |
| 10 | (-2,5) | 10/64 | 21.0 | 0.484 / 5 |

Dauer wird als Zahl schwarzer Beobachtungen unter 129 Stichproben t=0…128 gezählt, nicht als kontinuierliche Zeitdauer. Unterbrechungen bleiben über die vollständigen binären Trajektorien und Wechselzahlen rekonstruierbar. background_organisms.tsv enthält first_on, Gesamtdauer und Wechsel je Organismus/Position; background_summary.tsv enthält alle556 Positionen einschließlich nie schwarzer Zellen. time_summary.tsv enthält mittlere/SD/maximale gleichzeitig falsche Pixel je Zeitpunkt.

## 6. Vollständiges F und Wirkung von 10°

| σ | erste exakte Maske Median [Min–Max] | durchgehend exakt ab erster Bildung | exakt bei 48 | exakt bei 128 | irgendwann später dauerhaft exakt bis 128 |
|---|---|---|---|---|---|
| 0 | 27 [27–29] | 128/128 | 128/128 | 128/128 | 128/128 |
| 10 | 28 [26–46] | 59/64 | 62/64 | 62/64 | 62/64 |

Alle Starts bilden irgendwann bis 46 die exakte F-Maske, im Primärtest schon bis 29. Bei0° bleibt sie ab ihrer ersten exakten Bildung in allen 128 Starts erhalten. Bei10° bleiben59/64 ab ihrer ersten Bildung durchgehend exakt; drei weitere werden später erneut dauerhaft exakt und zwei sind am Ende wegen der weißen unteren Stammzelle fehlerhaft. Endexaktheit62/64 und kontinuierliche Erhaltung59/64 sind verschiedene Kriterien. Die Pixel-Mediane sind nicht der Gesamtbildungszeitpunkt: Fehlende F-Pixel und zusätzliche Hintergrundpixel müssen gleichzeitig verschwunden sein.

10° erhält die eindeutige erste Zelle und das frühe Grundmuster, erhöht aber Vertauschungen, Transienten, Hintergrundstreuung und die Streuung der Gesamtbildungszeit. Die Kohorten enthalten verschiedene unabhängige Starts und sind unterschiedlich groß; keine gepaarten Signifikanzbehauptungen.

## Beobachtungen für eine mögliche Task25

Die eindeutige frühe Schwellenüberschreitung oberhalb des Seeds, die vorhersagbare spätere räumliche Reihenfolge, die wiederkehrenden vorübergehenden Hintergrundpositionen sowie der instabilere obere Balken motivieren gezielte spätere Fragen nach den zugehörigen Zustands-/Updateverläufen. Zwei späte Verluste der unteren Stammzelle bei 10° sind eine weitere konkrete Beobachtung. Diese zeitlichen Korrelationen identifizieren weder einen Mechanismus noch kausale Beiträge. Hier wurden keine Beiträge zerlegt, keine Zustände manipuliert und Task25 nicht gestartet.

## Audit, Daten und Budget

Original-F-R1-Checkpoint bei 2500, SHA 09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc; Modell/protocol/targets byteidentisch zu Task20. Seedtranslation an allen 576 Orten, C4-Maskenrotation, mittlerer Querbalken, h-Form und t=0-Readout vor dem ersten Modellschritt geprüft. Unveränderte Initialisierung SD0,05/+2 auf vier Seedkanälen; gemessene Rausch-SD 0.049965. θ in jedem Schritt bitgleich, alle NCA-Gewichte vor/nachher bitgleich. Genau 192 unabhängige Rollouts bis 128 auf physischer GPU1, PyTorch 2.5.1+cu118, gesamte Simulationszeit 1.806s. Keine Trainings-/Probe-Modelle, zusätzlichen Bedingungen oder längeren Rollouts.

Rohdaten raw_sigma*.npz: vollständiges seedrelatives binäres Readout aller 576 Zellen und 129 Zeiten, mit packbits/little komprimiert; Logits für die Vereinigung aus 20 Zielpixeln und Seed/vier Nachbarn (24 eindeutige Positionen), Seedpositionen, feste individuelle RNG-Seeds, Initialzustands-/Winkelhashes. Sigmoidwerte sind aus den gespeicherten float32-Logits rekonstruierbar. Bei anderen Zielpixeln können die in target_organisms.tsv gespeicherten Erst-Logits nahe 0 liegen: Deren diskrete first_on-Zeiten können daher schwellenempfindlich sein. Die Hauptschwelle bleibt unverändert 0. Keine 16D-Vollgitter-Zeitreihen. plan.json wurde vor Simulation festgeschrieben; audit.json und verification.json dokumentieren Herkunft und Zählprüfungen. Alte Aufgaben unverändert.

![Aktivierungszeiten des F](activation_timing.png)

**Diagnosepilot abgeschlossen. Vollständig STOPP; keine automatische Folgeaufgabe.**
