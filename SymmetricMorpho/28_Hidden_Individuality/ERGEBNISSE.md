# Task28: Verborgene Individualität und Anfangsgedächtnis

**Alle 32 sichtbaren Endfiguren sind exakt F, die vollständigen h-Felder bleiben verschieden.** Der vorab primäre F-Test zeigt bei 48 **keinen Nachweis einer Anfang-Ende-Zuordnung** (S≈0,0106,p=0,265). Im lokalen Hintergrund gibt es dagegen einen kleinen, klar über der Permutationsnull liegenden **explorativen** Zuordnungsrest (S≈0,0582,p=0,001). Versteckte Individualität und Gedächtnis werden daher ausdrücklich getrennt. „Karma“ bleibt eine Metapher, kein Mechanismus.

## 1. Gleiches F, wie ähnliche innere Zustände?

Vollständige576-Zellen-Endmasken:32/32 exakt, keine Ausnahmen oder ausgeschlossenen Organismen. Finale h-Felder sind als float32-Arrays 32/32 unterschiedlich. Die Quelle ist bereits seedrelativ; sie wurde nicht erneut verschoben. Der Seed ist Hintergrund, F20 Pixel, lokaler Hintergrund149; die Seed-Zeile ist eine zusätzliche überlappende Einzelzellkontrolle. Diese Regionen werden nicht aufsummiert.

| Region | Zellen | V Mittel bei 48 | RMS um Positionsmittel | mittlere Paardistanz | RMS-Paardistanz | Logit-RMS um Positionsmittel |
|---|---|---|---|---|---|---|
| F (20) | 20 | 0.0201957 | 0.142111 | 0.140062 | 0.204192 | 0.0855892 |
| Seed (1) | 1 | 0.000107915 | 0.0103882 | 0.0122948 | 0.0149262 | 0.00788858 |
| lokaler Hintergrund (149) | 149 | 0.0114444 | 0.106979 | 0.108943 | 0.153712 | 0.0635108 |
| gesamtes Grid (576) | 576 | 0.00776847 | 0.0881389 | 0.100448 | 0.126642 | 0.0427271 |

Die anschauliche Normierung ist vorab fest: RMS-Distanz zwischen verschiedenen mittleren F-Zellzuständen bei 48 = 5.521052 (190 räumliche Paare). Die F-Paar-RMS-Distanz0,2042 beträgt davon 3.698%. Das macht die Unterschiede im Verhältnis zum räumlichen F-Kontrast klein, aber keineswegs exakt null. Mittlere euklidische Paardistanz0,1401 und RMS-Paardistanz0,2042 sind wegen Heterogenität unterschiedliche Größen; beide verwenden alle 496 ungeordneten Paare und die gleiche feste Zellposition. Die Normierung bleibt über alle Zeiten/Regionen konstant.

Jede Zelle zählt innerhalb ihrer Region gleich; Regionen werden nicht nach ihrer Zellzahl vermischt. Der volle Gridwert wird zusätzlich ausgewiesen, aber nicht anstelle der F-/lokalen Hintergrundwerte interpretiert. Die407 fernen Zellen können Gesamtwerte stark beeinflussen.

## 2. Konvergenz ist räumlich ungleich und nicht monoton

| Region | t | RMS um Positionsmittel | mittlere Paardistanz |
|---|---|---|---|
| F (20) | 0 | 0.196312 | 0.277598 |
| F (20) | 1 | 0.197185 | 0.278748 |
| F (20) | 2 | 0.200370 | 0.283000 |
| F (20) | 6 | 0.221767 | 0.309006 |
| F (20) | 16 | 0.442686 | 0.511429 |
| F (20) | 32 | 0.294052 | 0.327537 |
| F (20) | 48 | 0.142111 | 0.140062 |
| Seed (1) | 0 | 0.196273 | 0.277704 |
| Seed (1) | 1 | 0.188502 | 0.266761 |
| Seed (1) | 2 | 0.181700 | 0.256139 |
| Seed (1) | 6 | 0.146315 | 0.195917 |
| Seed (1) | 16 | 0.058303 | 0.072562 |
| Seed (1) | 32 | 0.016131 | 0.019578 |
| Seed (1) | 48 | 0.010388 | 0.012295 |
| lokaler Hintergrund (149) | 0 | 0.197928 | 0.280014 |
| lokaler Hintergrund (149) | 1 | 0.198870 | 0.281238 |
| lokaler Hintergrund (149) | 2 | 0.201629 | 0.284887 |
| lokaler Hintergrund (149) | 6 | 0.216412 | 0.304149 |
| lokaler Hintergrund (149) | 16 | 0.287485 | 0.369108 |
| lokaler Hintergrund (149) | 32 | 0.219788 | 0.229534 |
| lokaler Hintergrund (149) | 48 | 0.106979 | 0.108943 |
| gesamtes Grid (576) | 0 | 0.197064 | 0.278772 |
| gesamtes Grid (576) | 1 | 0.198010 | 0.280012 |
| gesamtes Grid (576) | 2 | 0.200725 | 0.283634 |
| gesamtes Grid (576) | 6 | 0.214734 | 0.302219 |
| gesamtes Grid (576) | 16 | 0.266781 | 0.353602 |
| gesamtes Grid (576) | 32 | 0.169975 | 0.197137 |
| gesamtes Grid (576) | 48 | 0.088139 | 0.100448 |

Im F steigt die Streuung zunächst von 0.1963 auf 0.6111 bei t=22 und fällt erst später auf 0,1421. Im Hintergrund liegt das Maximum bei t=21 mit 0.3053. Der Seed kontrahiert dagegen von 0,1963 auf 0,01039. Damit gibt es spätere Annäherung, aber keine gleichmäßig monotone Konvergenz und keinen Nachweis eines einzigen identischen inneren Endzustands.

V(r,t) ist die Population-Varianz über 32 Organismen an **derselben** Position, Σüber16 Kanäle. Region-RMS=sqrt(mean_r V), nicht mean_r sqrt(V); beide stehen in region_time.tsv. Paar-RMS²=2·32/31·V wird positionsweise numerisch geprüft. Die496 Paare sind keine 496 unabhängigen Organismen. Kurven sind reine Deskription, Einzelorganismuswerte zusätzlich gespeichert. Task25s über Raum UND0…48 gepoolter „Organismusanteil“ wird hier nicht als aktuelle Streuung bei 48 ausgegeben.

## 3. Welche Richtungen tragen die Residuen?

Vor jeder Residual-PCA wird das Organismusmittel pro POSITION bei 48 abgezogen. Die Kovarianz enthält deshalb Restabweichungen, nicht die durchschnittliche F-Geometrie. Alle 32 Organismen, gleiche Zellgewichte, Populationsnenner; explorative beschreibende Achsen, keine eigenständigen dynamischen Moden.

| Region | absolute Spur(C) | Residual-PR | PC1–3 Varianz % | parallel zu w:Varianz / Anteil | orthogonal:Varianz | parallel/orthogonal RMS |
|---|---|---|---|---|---|---|
| F (20) | 0.0201957 | 4.426 | 74.699 | 0.00295144 / 14.614% | 0.0172442 | 0.054327 / 0.131317 |
| lokaler Hintergrund (149) | 0.0114444 | 4.858 | 73.467 | 0.00162514 / 14.200% | 0.00981929 | 0.040313 / 0.099092 |

Etwa85% der Restvarianz liegen im 15D-Komplement des Readouts, aber rund 14–15% in der einzelnen Readout-Richtung. Gegenüber einer isotropen16D-Verteilung (1/16=6,25% pro Richtung) ist dies kein besonders „neutraler“ Unterraum. Die Original-Logits streuen tatsächlich: F-Logit-RMS0,08559, Hintergrund0,06351. Gleiche Binärmasken bedeuten daher nicht gleiche Logits. Die kleinste positive F-Endlogit liegt bei 5.4859, der größte Hintergrund-Endlogit bei -4.6945: Die Reststreuung überschreitet hier nicht die Schwarzschwelle.

Die Residuen liegen deutlich über der konservativen float32-ULP-RMS-Skala (regional ungefähr1,1–1,4×10⁻⁶); kein ausgewerteter Fall ist als numerisch nullnah markiert. Dies beweist numerisch echte Unterschiede in den gespeicherten Zuständen, keine biologische/funktionelle Relevanz. Kleinste Residual-Eigenwerte und absolute Skalen werden gespeichert; nach der vorab definierten1e−6-Gap-Regel sind die Haupt-Residualspektren nicht beinahe entartet.

Zur Identifikation der ersten drei Residualrichtungen folgen deren jeweils drei betragsgrößte Kanalladungen (h-Kanäle0…15). Die vollständigen16D-Achsen stehen in residual_pca.npz/residual_loadings.tsv; diese Kanalnamen haben keine vorgegebene biologische Bedeutung.

| Region | Residual-PC | absoluter Eigenwert | Residualvarianz % | drei größte signed Ladungen |
|---|---|---|---|---|
| F (20) | 1 | 0.00720699 | 35.686 | h13: +0.577, h4: +0.426, h7: -0.313 |
| F (20) | 2 | 0.00497769 | 24.647 | h7: +0.724, h1: -0.427, h13: +0.371 |
| F (20) | 3 | 0.00290131 | 14.366 | h7: +0.612, h1: +0.607, h11: -0.459 |
| lokaler Hintergrund (149) | 1 | 0.00321124 | 28.059 | h0: +0.645, h15: -0.544, h8: +0.476 |
| lokaler Hintergrund (149) | 2 | 0.00293839 | 25.675 | h8: +0.856, h15: +0.424, h0: -0.282 |
| lokaler Hintergrund (149) | 3 | 0.00225823 | 19.732 | h0: +0.684, h15: +0.629, h13: +0.251 |

| Region | unveränderte globale PCs1–3:Restvarianz % | eigene Residual-PCs1–3 % | 24-Fit-Basis auf 8:Restenergie PC1–3 % |
|---|---|---|---|
| F (20) | 25.808 | 74.699 | 73.684 |
| lokaler Hintergrund (149) | 27.666 | 73.467 | 68.266 |

Die ursprüngliche Task25-Aufteilung wird offengelegt: Die Haupt-Residual-PCAs nutzen alle 32 deskriptiv. Eine ergänzende24-Fit-PCA entfernt nur deren Positionsmittel und wird unverändert auf IDs24…31 angewendet; die 8er-Restenergie ist ein Transfercheck, keine neue unabhängige Validierung oder Signifikanzprüfung. Die Beispiele IDs0…3 und das Paar0/1 waren vorab fixiert, nicht nach Effektstärke gewählt.

## 4. Gedächtnistest: F primär, Seed und Hintergrund explorativ

Primärstatistik S=sum(e(0)·e(t))/sqrt(sum||e(0)||²·sum||e(t)||²), über Organismen/Zellen/Kanäle der vorab festgelegten Region. Positionsmittel vor Vergleich entfernt; gemeinsame Seedmarkierung und deterministische räumliche Mittelstruktur tragen somit nicht zum Test bei. Kein künstlicher Epsilon-Nenner. Die Nenner sind hier stets positiv; bei echter Nullvarianz wäre S undefiniert.

999 reproduzierbare Zufallspermutationen kompletter Endorganismusfelder (PCG64-Seed280028), identische Blockzuordnung über alle Zellen/Kanäle und dieselben Permutationen an allen Endpunkten. Keine Zellpermutation. Primär F48, zweiseitig nach|S|. Endliche p-Auflösung1/1000: p=(1+#|S_perm|≥|S_obs|)/1000. Der signierte Perzentilwert und ein ergänzender positiver einseitiger p-Wert stehen separat in memory_tests.tsv; sie ersetzen den primären Test nicht.

| Endpunkt bei 48 | S echt | Null Mittel ± SD | Differenz zur Null | standardisierter Effekt | zweiseitiger p |
|---|---|---|---|---|---|
| F (20) **primär** | +0.010560 | +0.000329 ± 0.009662 | +0.010231 | +1.059 | 0.265 |
| Seed (1) explorativ | -0.004437 | +0.001580 ± 0.035589 | -0.006017 | -0.169 | 0.895 |
| lokaler Hintergrund (149) explorativ | +0.058218 | +0.000027 ± 0.003803 | +0.058191 | +15.301 | 0.001 |

**F48:** S=0.010560, zweiseitig p=0.265; signiertes Perzentil 86.09%. 95%-Bootstrapintervall über 1000 gepaarte Organismus-Resamplings mit erneuter Positionszentrierung: [-0.007580, 0.031152]. Damit **kein Nachweis eines Anfangsgedächtnisses im F mit diesem Test**. Kein Beweis vollständiger Informationslöschung.

**Lokaler Hintergrund:** Der vorab als explorativ eingeordnete Rest S≈0,0582 ist klein, liegt aber klar oberhalb der Blocknull (p=0,001, untere Monte-Carlo-Auflösungsgrenze). Sein großer standardisierter Effekt entsteht auch durch die enge Nullverteilung; er bedeutet nicht, dass viel Anfangsinformation oder funktionell relevantes Gedächtnis gemessen wurde. Der primäre F-Test wird dadurch nicht nachträglich positiv umdefiniert. Der Seed zeigt keinen solchen Nachweis.

| Region | t | S | p zweiseitig (außerF48 explorativ) |
|---|---|---|---|
| F (20) | 1 | +0.985104 | 0.001 |
| F (20) | 2 | +0.945194 | 0.001 |
| F (20) | 6 | +0.756850 | 0.001 |
| F (20) | 16 | +0.267883 | 0.001 |
| F (20) | 32 | +0.041398 | 0.001 |
| F (20) | 48 | +0.010560 | 0.265 |
| Seed (1) | 1 | +0.967770 | 0.001 |
| Seed (1) | 2 | +0.884370 | 0.001 |
| Seed (1) | 6 | +0.455950 | 0.001 |
| Seed (1) | 16 | +0.071053 | 0.070 |
| Seed (1) | 32 | +0.000469 | 0.990 |
| Seed (1) | 48 | -0.004437 | 0.895 |
| lokaler Hintergrund (149) | 1 | +0.984950 | 0.001 |
| lokaler Hintergrund (149) | 2 | +0.945331 | 0.001 |
| lokaler Hintergrund (149) | 6 | +0.783535 | 0.001 |
| lokaler Hintergrund (149) | 16 | +0.447282 | 0.001 |
| lokaler Hintergrund (149) | 32 | +0.094636 | 0.001 |
| lokaler Hintergrund (149) | 48 | +0.058218 | 0.001 |

Die frühe Zuordnung ist erwartungsgemäß hoch und nimmt ab. Bei F32 ist noch eine Zuordnung erkennbar, bei 48 im primären Test nicht mehr; dies ist eine zeitpunktspezifische Aussage, keine exakt bestimmte Vergessenszeit. Andere Regionen/Zeiten sind ergänzend und nicht anhand maximaler Signifikanz ausgewählt; keine post-hoc stärkste Region als Hauptergebnis.

### Differenzfeld-Richtungen und abhängige Paare

| Region bei 48 | Paar-Differenzfeld-Kosinus Mittel | SD überPaare rein deskriptiv | SE aus 32 Organismus-Jackknifes | Blocknull95% |
|---|---|---|---|---|
| F (20) | +0.012506 | 0.054384 | 0.010489 | [-0.018359,+0.018180] |
| Seed (1) | -0.001459 | 0.225809 | 0.041001 | [-0.068774,+0.069008] |
| lokaler Hintergrund (149) | +0.062171 | 0.021586 | 0.003734 | [-0.007020,+0.007987] |

Die496 Richtungsvergleiche teilen Organismen und sind nicht unabhängig. Unsicherheit wird deshalb per Leave-one-organism-out des Paarmittelwerts behandelt. Paar-Richtungskosinus über das ganze jeweilige Differenzfeld und Mittel der 16D-Zellkosinus werden getrennt gespeichert. Ebenso pro Organismus Feldkosinus und Mittel positionsweiser16D-Kosinus, ohne hohe Gemeinsamkeiten durch den Seedmarker hineinzurechnen. Diese Nebenstatistiken ersetzen S nicht.

## 5. Vorab festgelegtes Paar0/1 und offene Fragen

| Region, t=48 | Mittel \|\|h0−h1\|\| | RMS \|\|h0−h1\|\| | Logit-Differenz RMS | sichtbar verschiedene Pixel |
|---|---|---|---|---|
| F (20) | 0.194160 | 0.246532 | 0.147074 | 0 |
| Seed (1) | 0.010532 | 0.010532 | 0.008822 | 0 |
| lokaler Hintergrund (149) | 0.112965 | 0.143684 | 0.087364 | 0 |
| gesamtes Grid (576) | 0.106540 | 0.128088 | 0.062338 | 0 |

Für dieses feste Paar sind Phänotypen identisch, vollständige Zustände und Logits verschieden. Die Karten vergleichen0,2,6,16,32,48 mit gemeinsamen logarithmischen bzw. ausdrücklich symmetrisch-logarithmischen Skalen; keine unabhängige Autoskalierung und keine Glättung. Das Beispiel ist nur Illustration, die Zahlen stammen aus allen 32 Organismen.

**A — Konvergenz:** Nach anfänglicher Verstärkung nähern sich gleichpositionale Zustände in den betrachteten Regionen wieder an, am Seed besonders stark. Bis48 wird keine exakte innere Identität erreicht und keine Aussage über einen eindeutigen asymptotischen Attraktor möglich. Sättigung oder kontraktive Dynamik können zum Abbau beitragen; diese rein beobachtende Auswertung trennt solche Mechanismen nicht.

**B — Versteckte Individualität:** Ja, numerisch klar aufgelöste positionelle h-Reste und auch Logitreste bleiben trotz gleicher Binärmasken. Die residualen Unterräume beschreiben diese Unterschiede, nicht automatisch dynamische Eigenmoden.

**C — Anfangsgedächtnis:** Im vorab primären F48-Test kein Nachweis; im lokalen Hintergrund ein kleiner explorativer positiver Zuordnungsrest. Eine direkte gleichpositionale lineare Ähnlichkeit kann nicht ausschließen, dass Information gedreht, nichtlinear, auf andere Zellen verteilt oder in schwachen Richtungen erhalten bleibt. Funktionsrelevanz, Langzeitpersistenz nach 48 und Folgen für Robustheit/Regeneration bleiben ungeprüft.

Alle Analysen verwenden ausschließlich Task25-Dateien, insgesamt32 Originalorganismen und 0…48. Neue NCA-Rollouts0, Gewichtsänderungen0, Interventionen0, neuronale Fits0. Laufzeit der numerischen Auswertung 24.890s auf lokaler CPU; Originaldaten/Quelldateien unverändert, Hashes und separate Verifikation liegen vor. Ergebnisse werden zusätzlich im entsprechenden Research-PC-Ordner abgelegt.

![Zeitliche Streuung](individuality_time.png)

![Residuale Richtungen](residual_directions.png)

![Gedächtnis und Permutation](memory_permutation.png)

![Festes Beispielpaar](fixed_pair_0_1.png)

**Task28 abgeschlossen und zur Besprechung bereit. Keine neuen Rollouts und kein automatischer Task29.**
