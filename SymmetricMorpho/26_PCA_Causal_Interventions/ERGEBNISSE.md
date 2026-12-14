# Task26: Kausale Sensitivität gegenüber readoutneutralen h-Impulsen

**Ja: Readoutneutrale Eingriffe verändern spätere Schwärzungszeiten.** Bei O2 an A=(0,+1) verändert sowohl + als auch − in 24/24 Organismen mindestens eine F-Zelle ihre first_on-Zeit, obwohl die vollständige Binärmaske bei t=1 unverändert bleibt. O3 und die zufällige Orthogonalkontrolle wirken schwächer bzw. anders, sind aber ebenfalls nicht wirkungslos. **Alle 432 Zweige bilden bei t=48 weiterhin exakt das F.** Verändertes Timing ist hier kein zerstörter Endzustand. Verdeckte h-Unterschiede bleiben zum Teil bestehen, selbst wenn das Binärbild identisch ist.

## 1. Vorab definierte Dosis, Basis und Kontrollen

ε=0.374654125, ein Viertel des Medians1,498616501 der 48 normalen Task25-Zustandsänderungen an A/S. Derselbe Betrag für alle Richtungen/Orte/Vorzeichen, keine Dosiswahl anhand der neuen Daten. O2/O3 sind **projizierte und renormierte** PC2/PC3, nicht originale PCA-Achsen. OR: einmalige unspezifische Orthogonalkontrolle aus festem Seed260026. Checkpoint und Task25-Basis unverändert und perSHA/w/b/Orthonormalität/Rekonstruktion geprüft.

| Kontrolle | Befund |
|---|---|
| SHAM gegen Kontrolle | vollständige h-/Logittrajektorie bei allen 24 Starts bitgleich |
| O2/O3/OR sofort bei 1 | max \|ΔLogit\|=7.15e-07<1e−5; gesamte Binärmaske unverändert |
| P sofort bei 1 | erwartet ±ε\|\|w\|\|; maximale absolute Abweichung 7.75e-07 |
| Gleiche Impulsnorm | maximale Abweichung von ε: 1e-07 |
| h-Werte nach Impuls | Min -1.285, Max 2.552; kein Clipping |
| Theta und NCA-Gewichte | alle Schritte bitgleich eingefroren; Gewichte vor/nachher unverändert |

Die Impulsnorm liegt im Verhältnis zu beobachteten normalen Änderungen, garantiert aber weder kleine lineare Effekte noch typische Zellzustände. h liegt nach dem Impuls zwar innerhalb des Updatebereichs(−4,4), das belegt keine Zugehörigkeit zur natürlichen Zustandsverteilung. P und O sind trotz gleicher Norm nicht hinsichtlich des sofortigen Readouts äquivalent.

## 2. Sofortwirkung und erster Folgeschritt

| Bedingung | ΔLogit bei 1 Mittel ± SD | sofortiger Schwellenflip /24 | ΔLogit am Ort bei 2 Mittel ± SD | A allein erste Zelle /24 |
|---|---|---|---|---|
| A_P_plus | 0.590 ± 0.000 | 24 | 0.708 ± 0.002 | 24 |
| A_P_minus | -0.590 ± 0.000 | 0 | -0.717 ± 0.002 | 24 |
| A_O2_plus | 0.000 ± 0.000 | 0 | -0.160 ± 0.004 | 24 |
| A_O2_minus | -0.000 ± 0.000 | 0 | 0.153 ± 0.004 | 24 |
| A_O3_plus | -0.000 ± 0.000 | 0 | 0.015 ± 0.001 | 24 |
| A_O3_minus | 0.000 ± 0.000 | 0 | -0.025 ± 0.004 | 24 |
| A_OR_plus | -0.000 ± 0.000 | 0 | 0.067 ± 0.004 | 24 |
| A_OR_minus | -0.000 ± 0.000 | 0 | -0.075 ± 0.004 | 24 |
| S_P_plus | 0.590 ± 0.000 | 0 | 0.567 ± 0.002 | 24 |
| S_P_minus | -0.590 ± 0.000 | 0 | -0.561 ± 0.002 | 24 |
| S_O2_plus | -0.000 ± 0.000 | 0 | -0.136 ± 0.001 | 24 |
| S_O2_minus | -0.000 ± 0.000 | 0 | 0.140 ± 0.002 | 24 |
| S_O3_plus | 0.000 ± 0.000 | 0 | 0.010 ± 0.003 | 24 |
| S_O3_minus | -0.000 ± 0.000 | 0 | -0.005 ± 0.001 | 24 |
| S_OR_plus | -0.000 ± 0.000 | 0 | 0.044 ± 0.002 | 24 |
| S_OR_minus | 0.000 ± 0.000 | 0 | -0.036 ± 0.001 | 24 |

A_P+ schaltet A bei t=1 in allen 24 Starts direkt schwarz; die frühe first_on-Verschiebung dieser Zelle ist daher ein **Direkt-Readout-Effekt**, keine erst im Folgeschritt erzeugte Dynamik. Alle O-Bedingungen erhalten die t=1-Maske und haben erst danach sichtbare Folgen. A bleibt unter allen Bedingungen in allen 24 Starts die einzige erste schwarze Zelle des ganzen Grids. Originale first_on und Kontrollwerte stehen pro Organismus in organism_effects.tsv.

t2_neighbors.tsv enthält den Eingriffsort sowie seine vier tatsächlich direkten Nachbarn mit Original-Logit, gepaartem ΔLogit und 16D-||Δh||. Diese Daten sind getrennt von späteren binären Zeitverschiebungen.

## 3. Spätere Aktivierungszeiten: Ort, Richtung und Vorzeichen

| Bedingung | Organismen mit geändertem first_on /24 | veränderte Pixel-Organismus-Paare /480 | größtes \|Δfirst\| | mittlere Δfirst über 20 Pixel ± SD | geänderte Gesamtbildungszeit /24 |
|---|---|---|---|---|---|
| A_P_plus | 24 | 78 | 1 | -0.071 ± 0.055 | 3 |
| A_P_minus | 23 | 74 | 1 | 0.021 ± 0.062 | 4 |
| A_O2_plus | 24 | 97 | 11 | 0.048 ± 0.246 | 1 |
| A_O2_minus | 24 | 70 | 1 | 0.087 ± 0.082 | 3 |
| A_O3_plus | 7 | 8 | 1 | 0.008 ± 0.032 | 1 |
| A_O3_minus | 12 | 12 | 1 | 0.000 ± 0.036 | 0 |
| A_OR_plus | 15 | 22 | 1 | 0.021 ± 0.041 | 1 |
| A_OR_minus | 17 | 28 | 1 | -0.033 ± 0.048 | 0 |
| S_P_plus | 23 | 56 | 1 | 0.117 ± 0.056 | 12 |
| S_P_minus | 24 | 80 | 1 | -0.163 ± 0.054 | 9 |
| S_O2_plus | 19 | 31 | 1 | -0.056 ± 0.045 | 2 |
| S_O2_minus | 20 | 29 | 1 | 0.040 ± 0.039 | 2 |
| S_O3_plus | 8 | 10 | 1 | 0.017 ± 0.028 | 1 |
| S_O3_minus | 12 | 16 | 1 | -0.013 ± 0.040 | 2 |
| S_OR_plus | 15 | 20 | 1 | 0.029 ± 0.046 | 2 |
| S_OR_minus | 19 | 25 | 1 | -0.040 ± 0.039 | 4 |

Fehlende Pixelaktivierungen: 0; es wurde kein fehlender Zeitpunkt auf 48 gesetzt. Mittel/SD beziehen sich jeweils auf 24 gepaarte Organismuswerte; die 480 Zellpaare sind eine explizite Anzahl, keine 480 unabhängigen Replikate. + und − bleiben getrennt. Das Mitteln signed Δfirst über 20 Pixel kann gegenläufige lokale Verschiebungen verdecken; die Karten und activation_shifts.tsv lösen dies räumlich auf.

O2 an A wirkt am stärksten auf das Timing. O2+ verändert97/480 Pixel-Organismus-Paare; O2−70/480. Am Seed verändern O2+ bzw.−31/480 bzw.29/480 Paare in 19/24 bzw.20/24 Organismen. O3 und OR zeigen kleinere, richtungs-/vorzeichenabhängige Effekte. Weil auch OR wirkt, ist Sensitivität nicht exklusiv auf die gewählten PCA-basierten Richtungen beschränkt. Eine einzelne zufällige OR liefert aber keine Verteilung beliebiger Orthogonalrichtungen.

### Große einzelne Zellverzögerungen sind nicht gleich große Verzögerungen des ganzen F

Die einzigen |Δfirst|>1 liegen bei A_O2+ an der oberen Balkenzelle(u=−1,v=+4). Alle tatsächlichen Zeiten sind hier aufgeführt; stable ist nur eine ergänzende Kontextprüfung bis 48:

| Organismus | first Kontrolle→Eingriff | Δfirst | stable bis 48 Kontrolle→Eingriff |
|---|---|---|---|
| 1 | 13→23 | 10 | 13→23 |
| 3 | 12→14 | 2 | 12→24 |
| 5 | 13→24 | 11 | 13→24 |
| 11 | 12→23 | 11 | 12→23 |
| 14 | 13→23 | 10 | 13→23 |
| 18 | 13→23 | 10 | 13→23 |
| 21 | 13→23 | 10 | 13→23 |
| 22 | 12→23 | 11 | 12→23 |
| 23 | 12→14 | 2 | 12→20 |

In sieben Starts beträgt die Verzögerung10–11 Schritte, in zwei weiteren2 Schritte. Diese Zelle kann auch nach ihrer ersten Aktivierung nochmals weiß werden; Kontextwerte verhindern die Gleichsetzung erster und dauerhaft positiver Schwärzung. Die vollständige F-Bildung ändert sich insgesamt nur um höchstens einen Schritt. Andere Zielpixel und die Beseitigung falscher Hintergrundpixel bestimmen den Gesamtzeitpunkt mit.

## 4. Sichtbare Zwischenänderungen und endgültiges F

| Bedingung | späterer Pixelunterschied /24 | Max. gleichzeitig andere Pixel | integrierte Pixelabweichung Mittel ± SD | exakt bei 48 /24 | transiente Hintergrundzellen Mittel ± SD |
|---|---|---|---|---|---|
| A_P_plus | 24 | 2 | 6.708 ± 1.989 | 24 | 10.167 ± 0.482 |
| A_P_minus | 24 | 3 | 7.000 ± 1.934 | 24 | 9.375 ± 0.495 |
| A_O2_plus | 24 | 3 | 13.125 ± 4.739 | 24 | 10.292 ± 0.550 |
| A_O2_minus | 24 | 3 | 5.375 ± 1.974 | 24 | 9.792 ± 0.588 |
| A_O3_plus | 13 | 1 | 0.875 ± 1.035 | 24 | 9.958 ± 0.359 |
| A_O3_minus | 17 | 1 | 1.125 ± 1.154 | 24 | 9.917 ± 0.408 |
| A_OR_plus | 19 | 2 | 1.667 ± 1.373 | 24 | 10.000 ± 0.417 |
| A_OR_minus | 21 | 2 | 2.292 ± 1.681 | 24 | 9.917 ± 0.408 |
| S_P_plus | 24 | 3 | 8.333 ± 2.014 | 24 | 9.917 ± 0.408 |
| S_P_minus | 24 | 2 | 8.042 ± 1.944 | 24 | 10.042 ± 0.464 |
| S_O2_plus | 24 | 2 | 3.958 ± 1.546 | 24 | 9.917 ± 0.408 |
| S_O2_minus | 24 | 3 | 5.667 ± 3.130 | 24 | 9.958 ± 0.464 |
| S_O3_plus | 23 | 2 | 2.500 ± 1.588 | 24 | 9.958 ± 0.464 |
| S_O3_minus | 23 | 2 | 3.125 ± 1.777 | 24 | 9.917 ± 0.408 |
| S_OR_plus | 24 | 2 | 2.792 ± 1.351 | 24 | 9.917 ± 0.408 |
| S_OR_minus | 24 | 2 | 2.458 ± 1.021 | 24 | 9.917 ± 0.282 |

Die integrierte Zahl ist die Summe von Pixelabweichungen über 49 diskrete Samples0…48; sie enthält bei P gegebenenfalls den sofortigen Unterschied bei 1. Separate Werte nur für2…48 stehen in organism_effects.tsv. Es gibt bei 48 in keinem der 18 Zweige einen binären Unterschied zur Kontrolle. Dies zeigt Robustheit des beobachteten Endreadouts gegen diese Dosis, keine langfristige Stabilität nach 48. Unverändert exaktes F bedeutet weder gleiche Bildungszeiten noch gleiche versteckte Zustände.

Die unbeeinflussten24 Kontrollen bilden ihr erstes exaktes F zwischen 27 und 28 (Median 27). Direkte Änderungen der Gesamtbildungszeit sind pro Organismus und als Mittel/Median/SD in den Tabellen gespeichert. Hintergrundereignisse beziehen sich ausschließlich auf 556 Nichtzielzellen, nicht auf gewünschte Zielaktivierung.

## 5. Verdeckte Dynamik und räumliche Ausbreitung

Die frühesten Δh-Antworten respektieren den lokalen Vier-Nachbar-Kegel: nach 1→2 keine Abweichung außerhalb Torus-L1-Distanz1, bei 3 außerhalb2 und bei 5 außerhalb4. Später verteilen sich Unterschiede weit über die erste Nachbarschaft. Bei48 sind im Mittel pro Bedingung etwa 550 von 551 Zellen der äußeren Sammelschale4+ numerisch verschieden; Nichtnull allein ist wegen Gleitkommarundung jedoch keine funktionelle oder große Wirkung. Die RMS-Amplituden quantifizieren die Größe separat.

| Bedingung | vollständig gleiche Binärtrajektorie, aber Δh≠0 /24 | RMS Schale0 bei 48 Mittel ± SD | RMS Schale4+ bei 48 Mittel ± SD |
|---|---|---|---|
| A_P_plus | 0 | 0.00625 ± 0.00386 | 0.02047 ± 0.00392 |
| A_P_minus | 0 | 0.00763 ± 0.00520 | 0.01966 ± 0.00331 |
| A_O2_plus | 0 | 0.05420 ± 0.01786 | 0.05471 ± 0.00900 |
| A_O2_minus | 0 | 0.03453 ± 0.01571 | 0.04189 ± 0.00682 |
| A_O3_plus | 11 | 0.00447 ± 0.00262 | 0.00368 ± 0.00093 |
| A_O3_minus | 7 | 0.01153 ± 0.00400 | 0.00754 ± 0.00149 |
| A_OR_plus | 5 | 0.01134 ± 0.00704 | 0.01227 ± 0.00205 |
| A_OR_minus | 3 | 0.01860 ± 0.00721 | 0.01645 ± 0.00298 |
| S_P_plus | 0 | 0.00502 ± 0.00099 | 0.02627 ± 0.00158 |
| S_P_minus | 0 | 0.00524 ± 0.00092 | 0.02602 ± 0.00171 |
| S_O2_plus | 0 | 0.00573 ± 0.00148 | 0.01769 ± 0.00302 |
| S_O2_minus | 0 | 0.00713 ± 0.00148 | 0.02615 ± 0.01071 |
| S_O3_plus | 1 | 0.00115 ± 0.00038 | 0.01126 ± 0.00159 |
| S_O3_minus | 1 | 0.00120 ± 0.00034 | 0.01290 ± 0.00232 |
| S_OR_plus | 0 | 0.00228 ± 0.00031 | 0.00662 ± 0.00065 |
| S_OR_minus | 0 | 0.00224 ± 0.00033 | 0.00640 ± 0.00065 |

Die größte einzelne Organismus-Schalen-RMS bei 48 beträgt 0.692; die größte mittlere Schalenantwort bei 48 liegt für A_O2+ in Schale2 bei etwa 0,404. Das sind verbleibende versteckte Zustandsunterschiede am Beobachtungsende, trotz exaktem identischem Binär-F. Beispielhaft haben11/24 A_O3+-Paare über die gesamten49 Readout-Masken keinen einzigen Pixelunterschied, aber nichtidentische h-Zustände. Es werden keine Aussagen über asymptotische Konvergenz, Erholung nach 48 oder ein Positionsfeld abgeleitet.

hidden_response.tsv enthält für jede Bedingung/Organismus/Zeit/Schale RMS(||Δh||₂), maximale Norm und Nichtnull-Zellzahl; Zellnenner1/4/8/12/551. Die Heatmaps zeigen den Mittelwert der 24 organismenweisen RMS-Werte, dann log10 zur Darstellung, keine als unabhängig gepoolten Zellen. Exakte Null ist weiß; Werte unter 1e−8 sind nur farblich gesättigt, keine Effektschwelle in den Zählungen.

## Kausale Aussage und Grenzen

Die gepaarten Klone unterscheiden sich nur durch einen einmaligen lokalen h-Impuls; SHAM bleibt bitgleich. Damit zeigt ein späterer Effekt einer sofort readoutneutralen O-Richtung **kausale Sensitivität der weiteren NCA-Dynamik gegenüber genau diesem Impuls**. Die momentane lineare Readout-Projektion ist keine vollständige Beschreibung des dynamischen Zustands. O2/O3 sind projizierte Richtungen, keine unveränderten natürlichen PCs. Ihre Wirkung beweist weder eine natürliche kausale Eigenmode, noch Notwendigkeit dieser Richtung, noch eine interne Positionskarte.

P ist eine direkte Readoutkontrolle und deshalb bei gleicher h-Norm asymmetrisch zu O. Größere/kleinere Wirkung verschiedener Familien lässt sich nicht als isolierte Bedeutung eines ursprünglichen PCs deuten. Nur ein Zeitpunkt, zwei Orte, eine Dosis, eine zufällige OR, eine Pose und ein Checkpoint; keine Signifikanztests, Dosis-/Richtungsoptimierung, σ10-/J-Kontrolle, Probes oder zusätzlichen PCA-Fits. Alle24 Starts gehen in die Grafiken ein, kein Best-Case-Fall ausgewählt.

Budget: genau 24 neue gemeinsame Präfixe bis 1, daraus24×18=432 kurze Zweige bis 48, physische GPU1, 8.457s einschließlich Rohdatensicherung. Vorab festgelegte Seeds261000…261023, ε und Bedingungen unverändert. Alle ursprünglichen Checkpoint-/Basisdateien bleiben unverändert. Rohdaten enthalten sämtliche49 Readouts, Kontroll-h, tatsächliche Pulse und sieben vollständige Δh-Snapshots, sodass alle berichteten Endpunkte ohne erneuten NCA-Rollout geprüft werden können.

![Gepaarte Aktivierungsverschiebungen](activation_shift_maps.png)

![Frühe Logitantworten](early_logit_responses.png)

![Verdeckte räumliche Antworten](hidden_shell_responses.png)

**Task26 vollständig abgeschlossen. Keine adaptive Erweiterung oder automatische Folgeaufgabe.**
