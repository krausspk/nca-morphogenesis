# Task 40: Dynamische und funktionelle Relevanz lokalisierter Eigenmoden

## Numerisch bestätigte Beobachtungen

Unverändertes F-R1, 24×24-Torus, 16 Komponenten, θ=0, originales synchrones G. Keine Neutrainierung und keine Änderung früherer Aufgaben oder des Manuskripts. Alle entscheidenden Rechnungen einschließlich des lokalen Screens sind float64.

### A. Natürliche Anregung und späte Entwicklung

Die rekonstruierten acht Verläufe stimmen an allen zwölf archivierten Checkpoints zwischen 0 und 1024 bitgenau mit Task 34 überein. Alle acht bilden eine dauerhaft korrekte F-Maske bei t=27–28 (beobachtet bis 1024). Die ursprünglichen vierzehn archivierten Zeitpunkte einschließlich 9999/10000 bleiben separat ausgewiesen.

Die linke/rechte Paarung liefert zuverlässige reelle Spektralprojektoren für 11 primäre und 45 sekundäre algebraische Eigenwerte. Die Konditionszahlen von LᵀQ betragen 5.522 und 6.060; die Projektornormen sind 6.174 und 6.369. Idempotenz, Kommutation und Invarianz sind geprüft. Es wird keine dichte 9216×9216-Projektormatrix erzeugt.

Die volle lokale Linearisierung wird bei der vorab definierten 1%-Bedingung erst ab t=347–371 dauerhaft genau; für 5% ab 63–67. Das ist erheblich später als sichtbare Formation. Der aus ungestörten Kontrollen bestimmte konservative Komponenten-RMS-Boden ist 1.00e-13; darunter werden relative Aussagen ausgeblendet.

Bei t 512 beträgt der mediane beschränkte geometrische Überlapp mit dem primären rechten Unterraum 0.99905437. Dies ist ein orthogonales QR-Überlappmaß, ausdrücklich keine Energiefraktion des obliquen Spektralanteils. Für die 128-Schritt-Vorhersage ab 512 liegt der mediane volle Vektorfehler bei 1.036% für Jˢx und 1.066% für JˢPx. Die 11 langsamen Richtungen erklären somit die späte, bereits phänotypisch unsichtbare Relaxation nahezu so gut wie die volle Linearisierung.

Oblique Normen können größer als die Gesamtnorm sein. Deshalb werden Px, (I−P)x und ihr signierter Kreuzterm gemeinsam angegeben; ihre quadrierten Normen werden niemals als additive Prozentanteile ausgegeben. Primäre komplexe Paare werden als vollständige reelle Unterräume behandelt. Die neun Einheiten werden vektoriell rekonstruiert, nicht durch Summieren quadrierter Einzelamplituden.

### B. Wo sind die Moden anregbar, und was korreliert mit Schaden?

Vollständige 576-Zellkarten für oblique Anregbarkeit, linke Hebelwirkung und rechte Ausgabehülle. Die Spearman-Korrelation zwischen rechter Ausgabehülle und Anregbarkeit beträgt 0.8328. Diese Größen sind konzeptionell verschieden. Volle kontinuierliche Logit-Suszeptibilität ist für s=0,1,8,32 berechnet;64/128 wurden gemäß vorab begrenztem Rechenumfang ausgelassen. Logit-Empfindlichkeit ist keine binäre Schadenswahrscheinlichkeit.

Der reine Laufzeitpilot wählte 9216 Hauptversuche: alle 576 Zellen, Amplituden[1, 2], jeweils 8 gleiche, über Orte gepaarte Zufallsrichtungen. Die kleineren 0.1/0.5-Amplituden wurden ausschließlich nach eingefrorener Laufzeitregel ausgelassen. Primärhorizont 1024; lokale Komponenten-RMS-Amplitude a entspricht globalem RMS a/24. Es gibt kein Clipping des Impulses.

| Amplitude | Versuche | Ohne sichtbaren Schaden | Mit Schaden | Davon phänotypisch erholt | Phänotypisch zensiert | Mikrorückkehr bei 1024 |
|---|---:|---:|---:|---:|---:|---:|
|1.0|4608|4608|0|0|0|3384|
|2.0|4608|4599|9|5|4|3029|

Ohne sichtbaren Schaden ist keine Regeneration. Ein endlicher mikroskopischer Nicht-Rückkehrstatus bei 1024 ist keine nachgewiesene Basin-Flucht. Bis zu sechs vorab definierte erste unaufgelöste Ortsklassen/Amplitudenfälle wurden separat bis 4096 verlängert; die primären 1024-Nenner bleiben unverändert.

| Amplitude | Kennzahl | Rechter Output: r_s | Anregbarkeit: r_s |
|---|---|---:|---:|
|1.0|damage_fraction|nicht definiert|nicht definiert|
|1.0|conditional_recovery|nicht definiert|nicht definiert|
|1.0|final_slow_RMS|0.6053967297114009|0.5958728932760656|
|2.0|damage_fraction|0.10937984457887899|0.09945079605593443|
|2.0|conditional_recovery|-0.632455532033676|0.632455532033676|
|2.0|final_slow_RMS|0.6107407128324919|0.6042901188054154|

Alle Korrelationen sind deskriptive räumliche Rangkorrelationen. Räumlich benachbarte Orte und gepaarte Richtungen sind keine unabhängigen Organismen. Es werden keine naiven Zell-p-Werte oder entsprechenden Konfidenzintervalle berichtet. Die vollständigen Klassenvergleiche 20 schwarze/39 angrenzende weiße/517 sonstige weiße Zellen und alle Richtungsergebnisse liegen tabellarisch vor. Es wird keine außerhalb dieser Daten validierte Vorhersagefunktion behauptet.

Originale Task 36-Einhüllende (Mittel über neun reelle Einheiten): r_s zur Anregbarkeit=0.8320; zur gemeinsamen QR-Ausgabehülle=0.9905. Beide Definitionen sind separat in Supplement und Korrelationstabellen erhalten.

### C. Selektiver kausaler Pilot

Aus den eingefrorenen Auswahlregeln entstehen 4 frühe/späte Fälle und 40 Arme. Auswahl: erster beschädigter, bis 1024 phänotypisch erholter Fall je Ortsklasse und Schweregrad 1/≥2, maximal 6 Ausgangsfälle; Eingriffe direkt nach dem Impuls sowie bei 512. Die Original-Batches werden für die ausgewählten Zustände reproduziert und gegen gespeicherte Historien geprüft. Alle Arme erhalten innerhalb eines Falls exakt denselben Ausgangszustand.

Verglichen werden Original-G, Sham α0, einmalige Entfernung von 0.5Px oderPx und jeweils zwei normgleiche Zufalls-, ortsenergiegleiche sowie komplementär-invariante Kontrollen. Die Kontrollen sind auf die Norm der vollständigen Entfernung abgestimmt; α0.5 ist ein zusätzlicher Dosisvergleich. Nach der einmaligen Zustandsänderung bleibt G unverändert. Frühe/späte Bezeichnungen werden durch den tatsächlich gemessenen lokalen Vektorfehler ergänzt.

| Phase | Arm | Fälle | Direkte Maskenänderung | Weniger Hamming-Summe | Mehr Hamming-Summe | Gemeinsame Mikrorückkehrzeiten | Median ΔZeit | Zensiert |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|early|baseline|2|0|0|0|1|0|1|
|early|complement 0|2|0|0|0|1|0|1|
|early|complement 1|2|0|0|0|1|0|1|
|early|random 0|2|0|0|0|1|-1|1|
|early|random 1|2|0|0|0|1|-5|1|
|early|remove_full|2|0|0|0|1|-110|0|
|early|remove_half|2|0|0|0|1|-26|1|
|early|sham|2|0|0|0|1|0|1|
|early|support 0|2|0|0|0|1|5|1|
|early|support 1|2|0|0|0|1|-102|1|
|late|baseline|2|0|0|0|2|0|0|
|late|complement 0|2|0|0|0|2|0|0|
|late|complement 1|2|0|0|0|2|0|0|
|late|random 0|2|0|0|0|2|0.5|0|
|late|random 1|2|0|0|0|2|0|0|
|late|remove_full|2|0|0|0|2|-757|0|
|late|remove_half|2|0|0|0|2|-66|0|
|late|sham|2|0|0|0|2|0|0|
|late|support 0|2|0|0|0|2|-1.5|0|
|late|support 1|2|0|0|0|2|-53.5|0|

ΔZeit ist relativ zum jeweiligen unveränderten Arm und nur für beidseits beobachtete Rückkehr angegeben. Negative Werte bedeuten frühere Bestätigung; zensierte Rückkehr wird nicht durch die Endzeit ersetzt. Direkte Maskenänderungen durch den Eingriff selbst sind separat ausgewiesen und keine Regeneration. Alle gepaarten Einzelfälle und Kontrollen sind in causal_effects.csv erhalten. Ein Effekt der Zustandsentfernung allein beweist keine biologische Notwendigkeit, insbesondere wenn sie den Zustand in andere nichtlineare Regionen verschiebt.

**Konkretes Ergebnis des kausalen Piloten:** Die Auswahlregel fand nur zwei geeignete Ausgangsversuche (1487: schwarze Zelle; 1866: angrenzende weiße Zelle), beide mit maximal einer falschen Zelle. Für übrige weiße Zellen und stärkere Schäden gab es keine geeigneten Fälle; es wurden keine Ersatzfälle gesucht. Früh/spät ergibt dies vier gepaarte Zustände mit 40 Armen, keine vier unabhängigen Organismen. Alle 40 binären Zeitreihen sind innerhalb des jeweiligen Falls identisch; kein Eingriff ändert unmittelbar eine Maske. Die frühen Ausgangsversuche erreichen ihre dauerhaft korrekte Maske nach 2 bzw. 5 weiteren Updates in sämtlichen Armen.

Späte vollständige Entfernung verkürzt die bestätigte mikroskopische Rückkehr von 1191 auf 380 (−811) bzw. von 1544 auf 841 (−703) Updates nach Eingriff. Halbentfernung ergibt −63/−69; normgleiche globale Zufallsrichtungen −12 bis +12, ortsenergiegleiche Kontrollen −163 bis +56 und die komplementären Kontrollen jeweils 0. Die beiden späten E-Werte sind 7.33×10⁻⁵ und 1.69×10⁻³; die frühen Zustände sind mit E=0.255/0.190 deutlich nichtlinear. Frühe Vollentfernung beschleunigt den ersten Fall um 110 Updates; im zweiten erreicht nur der Vollentfernungsarm die Schwelle innerhalb 2048 (bei 2039), während der unveränderte Arm zensiert bleibt. Dort ist kein numerischer Zeitunterschied identifizierbar. Insgesamt deutliche Evidenz für die Dauer mikroskopischer Relaxation, aber keine positive Evidenz für eine Veränderung der sichtbaren Regeneration in diesem kleinen Pilot.

**Räumliche Aussage:** Anregbarkeit korreliert mit mikroskopischem Nicht-Rückkehranteil bei 1024 mit r_s=0.572/0.587 (a=1/2) und mit finalem langsamen RMS mit 0.596/0.604. Bei a=1 gibt es keine Schadensvariation; bei a=2 ist die Schadenskorrelation nur 0.099. Die Erholungszeitkorrelation bei a=2 basiert lediglich auf vier Orten mit erholten Schäden (fünf Versuche), ist durch Auswahl auf Erholung bedingt und ungeeignet für eine allgemeine Prognosebehauptung. Die Karten unterstützen daher vor allem verborgene Persistenz; sie etablieren keinen belastbaren Prädiktor sichtbarer Regeneration.

**Verlängerungen:** Die sechs vorab ausgewählten ersten mikroskopisch unaufgelösten Stratum-Fälle kehren bis 4096 alle zurück; sie hatten sämtlich keinen sichtbaren Schaden. Ihre bestätigten absoluten Rückkehrzeiten sind 1062–1223. Die Extensionsdatei enthält ausschließlich das Fortsetzungsfenster 1024–4096 (RMS_initial bezieht sich dort auf 1024, Hamming-Summen auf dieses Fenster); die Hauptscreen-Nenner bleiben 1024. Die vier phänotypisch unaufgelösten Hauptscreen-Versuche wurden durch diese Auswahl nicht verlängert; ihr späteres Schicksal bleibt offen.

## Antworten auf die fünf Forschungsfragen

1. **Natürlich angeregt und für späte Entwicklung erklärend?** Ja. Die langsamen Unterräume sind in allen acht natürlichen Verläufen angeregt; nach Eintritt in die lokale lineare Region erklären sie die späte Vektorrelaxation nahezu wie das volle J. Asymptotische Dominanz ist jedoch keine funktionelle Aussage.
2. **Wo anregbar?** Die vollständigen Eingangssuszeptibilitätskarten beantworten dies. Ausgabehülle und Eingangswirkung sind wegen Nichtnormalität verschieden; räumliche Konzentration eines rechten Eigenvektors allein reicht nicht.
3. **Sichtbarer Schaden/Erholung oder verborgene Persistenz?** Vor allem verborgene Persistenz: Anregbarkeit korreliert mit finalem langsamen RMS mit r_s=0.596/0.604, mit sichtbarem Schaden bei a=2 nur 0.099; bei a=1 gibt es keinen Schaden. Nur vier Orte mit erholten Schäden sind für eine allgemeine Erholungsprognose unzureichend. Mikroskopische Persistenz und sichtbare Regeneration werden separat gemessen. Räumliche Assoziation bedeutet keine kausale oder extern validierte Vorhersage.
4. **Funktionelle Relevanz durch selektiven Eingriff?** Im Pilot beschleunigt späte vollständige Entfernung die mikroskopische Rückkehr um 811/703 Schritte, stärker als die passenden Kontrollen. Die binären Maskenverläufe und Erholungszeiten bleiben in allen Armen identisch. Das ist Evidenz für mikroskopische Relaxation; ein positiver Effekt auf sichtbare Regeneration wird hier nicht beobachtet. Keine Notwendigkeitsbehauptung aus Entfernung allein.
5. **Offen?** Andere Gewebeorientierungen/Gittergrößen, unabhängige Trainings, breitere Richtungs- und Amplitudenensembles sowie globale Basin-Geometrie. Die 45er-Analyse ist sekundär; der volle nichtlineare Screen und kausale Eingriff verwenden primär den 11er-Unterraum. Endliche Nicht-Rückkehr ist kein Beweis von Attraktorwechsel.

## Interpretation und Grenzen

Numerisch bestätigt sind die geprüften linearen Unterräume, die bitweise Entwicklungsrekonstruktion, die gespeicherten Pulse/Masken und die endlichen Rückkehrmessungen. Interpretation: Die langsamen lokalisierten Moden tragen die späte verborgene Relaxation. Hypothese: einzelne räumliche Moden könnten zu bestimmten Regenerationssituationen beitragen. Diese Hypothese ist nicht durch Lokalisierung, lange Zeitkonstanten oder Korrelation allein bestätigt. Die Störungen beginnen am selben F0-Fixpunkt; die acht Richtungen sind keine acht unabhängigen Gewebe. Ein exaktes mathematisches Stabilitäts-/Basin-Zertifikat wird nicht behauptet.

## English paper-ready paragraph

Slow localized invariant subspaces were naturally excited during F morphogenesis, but visible formation and microscopic linear relaxation occurred on distinct time scales. All eight float64 reconstructions reproduced the archived checkpoints exactly. The phenotype became persistently correct after 27–28 updates, whereas a 1% full-vector local-linearity criterion was reached only after 347–371 updates. At t=512, the 11-eigenvalue slow subspace had a median bounded geometric overlap of 0.999054 with the residual state, and its 128-step full-vector prediction error was 1.07%, compared with 1.04% for the full Jacobian. Input susceptibility, output localization, visible damage and microscopic return were evaluated separately. These finite perturbation and one-shot intervention tests probe a role in relaxation and resilience without establishing global attraction or biological necessity. Across 9216 paired single-cell pulses, amplitude 1 caused no visible damage (0/4608), while amplitude 2 caused nine damaged trials (9/4608), five of which recovered their phenotype by 1024. In two damaged-and-recovering source cases examined at early and late stages, all 40 intervention arms retained identical binary histories within each matched state. Late one-shot slow-subspace removal accelerated microscopic return by 811 and 703 updates relative to baseline, without altering phenotype recovery. Thus this limited pilot supports a contribution to hidden relaxation, but provides no positive evidence for altered visible regeneration.

## Suggested Figure 6 revision

(a) Rechte Ausgabehülle und linke/oblique Anregbarkeit mit derselben F-Kontur. (b) Phänotypfehler, volle/spektrale RMS und beschränktes QR-Überlappmaß über natürlicher Entwicklung. (c) Vollvektor-Vorhersagefehler mit ausgewiesenem linearem Gültigkeitsfenster. (d) Vollständiger lokaler Screen: sichtbarer Schaden gegenüber verborgener Persistenz. (e) Frühe und späte einmalige Entfernung mit passenden Kontrollen und separat markierten unmittelbaren Maskeneffekten. Detailaudit, alle Einheiten/Richtungen, endliche Zensierungen und Einzelfälle ins Supplement. Keine Änderung des Papers durch Task 40.

## Reproduktion, Umfang und Fortsetzung

plan.json wurde vor neuen Ergebnissen eingefroren; pilot.json reduziert den Screen nur nach Laufzeit. Jede Stufe besitzt einen Statuscheckpoint. Primärdaten sind screen_batches/, natürliche Vorhersagezustände und gegebenenfalls kausale Arrays. Alle Scripte haben zwei Leerzeichen Einrückung. Nur analyze.py, figures.py, supplemental_figures.py, report.py, verify.py und finalize.py erneut auf fertigen Daten ausführen; keine abgeschlossenen Experiment-Stufen automatisch neu starten. Bei einer unvollständigen Stufe zuerst Status und Log prüfen, fertige Batches erhalten und eine ausdrücklich dokumentierte Fortsetzung erstellen. Task 40 endet hier; keine automatische Folgeaufgabe.
