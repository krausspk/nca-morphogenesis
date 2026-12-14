# Langzeitstabilität und kausale Rolle der Zellwinkel

Bei Schritt 64 waren **256/256** J pixelgenau. Dieselben gespeicherten
16D-Felder und Winkel bildeten die Grundlage aller Eingriffe. Der
Phase-B-Checkpoint blieb unverändert.

## Unveränderte Entwicklung bis Schritt 4.096

In der Kontrolle blieben **256/256 J von ihrer ersten exakten Bildung
bis Schritt 4.096 ohne einen einzigen Pixelfehler**. Der Median der
ersten exakten Bildung lag bei Schritt 27. Die Form war bei allen
ausgewiesenen Zeitpunkten von 32 bis 4.096 exakt. Die mittlere Soft-IoU
nach Schritt 64 betrug 0,999915. Damit ist Stabilität über den
beobachteten Zeitraum empirisch belegt.

## Gepaarte Eingriffe bei Schritt 64

Jede Tabellenzeile enthält 256 Läufe. Die Verzögerung bis zum ersten
Fehler ist relativ zum Eingriff angegeben und auf die betroffenen Läufe
bezogen. „Wieder exakt“ bedeutet mindestens eine exakte Form nach einem
bereits beobachteten Fehler.

| Bedingung | Durchgehend exakt bis 4.096 | Erster Fehler, Median (Spanne) | Wieder exakt | Exakt bei 4.096 | Mittlere Soft-IoU, 65–4.096 | Mittlere Pixelfehler bei 4.096 |
|---|---:|---:|---:|---:|---:|---:|
| A · Kontrolle | 256 | – | 0 | 256 | 0,999915 | 0 |
| B · Aktuelle Winkel eingefroren | 0 | 16 (12–22) | 0 | 0 | 0,0537 | 339,69 |
| C1 · Einmaliger Nullreset | 0 | 6 (6–7) | 223 | 223 | 0,9820 | 0,27 |
| C2 · Dauerhaft auf null | 0 | 6 (6–6) | 0 | 0 | 0,0439 | 334,45 |
| D1 · Winkel permutiert | 35 | 8 (5–47) | 63 | 92 | 0,9402 | 1,39 |
| D2 · Winkel permutiert | 46 | 8 (5–99) | 47 | 90 | 0,9362 | 1,49 |
| D3 · Winkel permutiert | 53 | 8 (6–204) | 43 | 93 | 0,9349 | 1,53 |

Bei 64⁺ und beim ersten Update zu Schritt 65 waren alle sichtbaren
Formen weiterhin exakt. Beim Einfrieren blieben zunächst sogar die
ursprünglichen Winkelwerte und deren räumliche Zuordnung erhalten.
Trotzdem verloren alle J die Form, zwischen den absoluten Schritten
76 und 86. Bei Schritt 96 war keines mehr exakt und bis 4.096
kehrte keines zur Zielform zurück. **Für die Formerhaltung dieses
Checkpoints war die fortlaufende Winkelbewegung unter dem getesteten
Eingriff funktional erforderlich.** Die Aussage bezieht sich auf das
Einfrieren bei Schritt 64 in diesen bereits geformten Organismen.

C1 und C2 hatten dasselbe Winkelfeld unmittelbar nach dem Reset.
Mit wieder zugelassener Winkelentwicklung waren in C1 bei Schritt
512 bereits 188 und bei Schritt 4.096 insgesamt 223 J wieder exakt.
Bei dauerhafter Nullfixierung erreichte kein Lauf erneut die Zielform.

Bei D blieb die Winkelverteilung jeder Trajektorie exakt erhalten.
Die mittlere lokale Winkelkohärenz sank durch das Umordnen von
0,837 auf etwa 0,580. Über die drei Permutationen blieben 134/768
Fortsetzungen durchgehend exakt und 275/768 waren am Ende exakt.
Von den 256 Ausgangsorganismen blieben 113 bei mindestens einer
Permutation ununterbrochen exakt, einer bei allen drei. Die Lage der
Winkel im Gitter ist damit für zuverlässige Erhaltung relevant.
Die Permutation verändert sowohl die Nachbarschaftsstruktur als auch
die Zuordnung der Winkel zu den unveränderten 16D-Zellzuständen.
Der Versuch prüft diese beiden Aspekte gemeinsam.

## Interne Dynamik

| Bedingung bei Schritt 4.096 | 16D-Schrittänderung (RMS) | Absoluter Winkelschritt (rad) | Nachbarkohärenz |
|---|---:|---:|---:|
| A | 0,00892 | 0,13923 | 0,661 |
| B | 0,17435 | 0 | 0,837 |
| C1 | 0,00948 | 0,14125 | 0,657 |
| C2 | 0,18985 | 0 | 1,000 |
| D1–D3, gemittelt | 0,00963 | 0,13929 | 0,407 |

In der Kontrolle lagen die mittleren 16D-Schrittänderungen in den
drei aufeinanderfolgenden Fenstern 1.025–2.048, 2.049–3.072 und
3.073–4.096 bei 0,00923, 0,00923 und 0,00924. Die mittlere
Winkeländerung lag in allen drei Fenstern bei rund 0,1394 rad pro
Update. Die mittlere Nachbarkohärenz schwankte zwischen 0,652 und
0,692. Die fortgesetzten Winkel- und Zustandsänderungen sprechen
auf diesem Horizont gegen eine Annäherung an einen statischen
vollständigen Zustand.

An vier Positionen relativ zum Seed zeigen die zirkulären
Autokorrelationen erste positive Wiederkehrmaxima bei Verzögerungen
von 48, 46, 40 und 38 Schritten. Die zugehörigen Kosinusmittel liegen
bei 0,96–1,00. Das gesamte Winkelfeld zeigt bei Verzögerung 40 ein
Maximum von rund 0,935. Die vollständigen 16D-Felder kehren dabei
weniger genau zurück. Ihr RMS-Abstand liegt etwa bei 0,061 bei
Verzögerung 44 und 0,097 bei 512. Die beobachteten Wiederkehren
sprechen für lokale rhythmische Dynamik mit unterschiedlichen
Zeitskalen. Die Messungen reichen für eine eindeutige Klassifikation
der vollständigen Gitterdynamik nicht aus.

## Dateien

- [Versuchsprotokoll und Reproduktion](README.md)
- [Überlebenskurven und momentane Exaktheit](runs/main_v1/survival.png)
- [Gepaarte Beispieltrajektorie mit Winkelpfeilen](runs/main_v1/paired_orientation_fields.png)
- [Interne Aktivität und Wiederkehrdiagnostik](runs/main_v1/internal_dynamics.png)
- [Numerische Ergebnisse aller Bedingungen](runs/main_v1/results.json)
