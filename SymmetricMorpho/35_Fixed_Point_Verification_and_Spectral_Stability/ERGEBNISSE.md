# Task35 — Fixpunktverifikation und spektrale Stabilität

## Kernergebnis und Vergleich

**epistemic_status: observation**

Der weiße homogene Zustand und das reife F sind zwei klar verschiedene numerische Nullstellen derselben unveränderten 9216D-Zustandsabbildung bei festem θ=0°. Die acht float64-F-Endpunkte aus Task34 bilden innerhalb der vorab gesetzten Toleranzen **1** unterscheidbare F-Kandidatengruppe(n). Für W sind alle räumlichen Moden berechnet, für F liegen mehrere Arnoldi-Rechnungen und der nachfolgend dokumentierte unabhängige vollständige Gegencheck vor.

| Root | Rest Komponenten-RMS | Rest ∞-Norm | kleinster abs(ReLU-Präwert) | ρ | 1−ρ | dominante Mode | mikroskopische Rückkehr / Tests | Gegencheck / Grenze |
|---|---|---|---|---|---|---|---|---|
| W | 2.0733248e-15 | 5.7731597e-15 | 0.0039106707 | 0.95525116 | 0.044748839 | k=(0,0) | 42/42 | vollständige Fouriermoden; numerisch |
| F0 | 1.2160745e-18 | 1.110223e-16 | 1.2391524e-05 | 0.98913129 | 0.010868713 | λ=0.98913129+0i | 30/30 | vollständig dicht + Arnoldi; numerisch |

**epistemic_status: inference**

Die Ergebnisse stützen numerisch die Koexistenz zweier lokal asymptotisch stabiler Fixpunkte. Voraussetzung der mathematischen Linearisierungsaussage ist ein tatsächlicher differenzierbarer Fixpunkt mit sämtlichen Eigenwertbeträgen unter eins. Hier sind Nullstellen und Spektren mit hoher numerischer Genauigkeit geprüft; eine intervallarithmetische Existenz-/Stabilitätsbescheinigung wird nicht behauptet. Keine globale Eindeutigkeit oder globale Anziehung, keine biologische Allgemeingültigkeit.

## 0. Modell, Provenienz und Plan

**epistemic_status: observation**

Task20-F-R1, `SteerableNCA('B')`, Update2500; Checkpoint-SHA-256:

`09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`

Originale Gewichte und originale `model.step`-Abbildung G. 24×24-Torus, 16 Komponenten pro Zelle; H hat9216 Freiheitsgrade, row-major `((row*24+col)*16+channel)`. θ bleibt0 und gehört **nicht** zum untersuchten Zustandsraum. Seed-relative Koordinaten: u=col mod24, v=−row mod24, ursprünglicher Seedort (0,0). Es wird **kein Seed hinzugefügt oder entfernt**, kein Zustand geclippt, kein Training und kein externer Antrieb verwendet. Readout>0 bedeutet schwarz; das gesamte 576-Pixel-Bild wird kontrolliert. Ziel-F:20 schwarze,556 weiße Pixel, ursprünglicher Seedort weiß.

Quellen sind die acht vollständig ab t=0 rekonstruierten float64-Paare aus Task34, Schlüssel `reconstruction64.npz/h_10000` mit Shape(2,8,24,24,16), gesäter Zweig Index1. Start der homogenen Nullstelle: `reference.npz/root` aus Task34. Die tatsächlichen Schlüssel wurden vor Implementierung gelesen. `plan.json` bindet Quellen, frühere Manifeste, Toleranzen, Spektralbudgets, Seeds und Störungsprotokoll **vor** den neuen Tests. Parameter und alle primären Zwischenwerte sind tatsächlich float64; 30 Hook-Prüfungen an Linear-/ReLU-Ausgaben bestätigen dies. Eigenrechnungen nutzen complex128.

Server `research-gpu`, CPU: Hauptrechnung zwei Threads, separater dichter Lauf maximal vier Threads,8GiB Adressraum und600s. GPU-Belegung wurde geprüft; für diese sparse/double- und Reproduktionsrechnungen wurde die CPU verwendet. Eigene Aufgaben-Umgebung `.venv-task35`, SciPy1.16.3, ursprüngliches Torch2.5.1+cu118 und NumPy2.5.4; keine Änderung an der bestehenden Morphogenesis-Umgebung. `environment.json` und `analysis_environment.json` halten die tatsächlichen Server-/Auswertungsversionen fest. Langlauf persistent in tmux `fixed35`.

## 1. Numerische Nullstellen — Frage1

**epistemic_status: observation**

Uniforme Abbildung g: Nachbarsummen, Laplace und Gradienten reduzieren sich exakt auf den uniformen Selbstvektor. Die erneute float64-Prüfung von g(hW)−hW startet an der Task34-Nullstelle. Uniforme L2-Restnorm **8.257552e-15**, Änderung gegenüber Task34 **0**. Der Start erfüllt bereits das Ziel <10⁻¹³; ein Newton-Schritt auf Rundungsniveau wurde deshalb nicht erzwungen. Danach wird hW auf das **gesamte** Gitter broadcastet und unabhängig mit G ausgewertet: L2=1.9903918e-13, Komponenten-RMS=2.0733248e-15, ∞=5.7731597e-15. Der größere Gesamt-L2-Wert enthält den Faktor√576 gegenüber einer einzelnen uniformen Zelle. Weiß-Marge 11.903655.

F-Akzeptanz vorab: RMS≤10⁻¹² und ∞≤10⁻¹⁰. Alle acht Ausgangsarrays bleiben erhalten; akzeptierte Rundungsreste werden nicht durch unnötige Newton-Korrekturen verändert. Falls ein Kandidat die Schwellen verfehlt hätte, waren weitere Originaliteration und gedämpfte Newton-Krylov-Verfeinerung vorgesehen. Die tatsächlich verwendete Methode steht für jeden Kandidaten in `roots.json`.

| ID | Rest L2 | Rest RMS | Rest ∞ | vollständiger Maskenfehler | minimale korrekte Logitmarge | Korrektur-RMS |
|---|---|---|---|---|---|---|
| 0 | 1.1674315e-16 | 1.2160745e-18 | 1.110223e-16 | 0 | 3.5151166 | 0 |
| 1 | 3.1080126e-17 | 3.2375131e-19 | 2.7755576e-17 | 0 | 3.5151166 | 0 |
| 2 | 4.8696009e-17 | 5.0725009e-19 | 2.7755576e-17 | 0 | 3.5151166 | 0 |
| 3 | 3.3458135e-17 | 3.4852224e-19 | 2.7755576e-17 | 0 | 3.5151166 | 0 |
| 4 | 4.391969e-17 | 4.5749678e-19 | 2.7755576e-17 | 0 | 3.5151166 | 0 |
| 5 | 2.0888837e-17 | 2.1759205e-19 | 1.3877788e-17 | 0 | 3.5151166 | 0 |
| 6 | 5.4636905e-17 | 5.6913443e-19 | 2.7755576e-17 | 0 | 3.5151166 | 0 |
| 7 | 3.2221058e-17 | 3.3563603e-19 | 2.7755576e-17 | 0 | 3.5151166 | 0 |

**Frage6: gemeinsamer F-Root?** Maximale paarweise Abstände der geprüften Endkandidaten: L2 **4.1434848e-14**, Komponenten-RMS **4.31613e-16**, maximale Komponente **1.1157741e-14**, maximale Zell-L2-Norm **1.1728627e-14**. Gruppierung nach beiden Kriterien RMS≤10⁻¹² und ∞≤10⁻¹⁰; Repräsentanten [0]. Das ist Übereinstimmung innerhalb numerischer Toleranzen, keine globale Einzigartigkeit. Übersetzte F-Zustände und andere Orientierungen sind nicht in diese Gruppierung verschoben worden.

### Unabhängige Update- und Differenzierbarkeitsprüfung

Ein separat implementiertes NumPy-G verwendet explizite periodische Nachbarn, dieselben Gewichte und ursprüngliche Tanh-/Residualskalierung. Es wurde zuerst auf W, F, allgemeinem Gaußfeld, ursprünglichem schwachem Hintergrund und gestörtem W gegen originales G validiert. Größter Root-Updateunterschied im unabhängigen Audit: **4.4408921e-16**. Die einzelnen allgemeinen Prüfzustände stehen in `roots.json/independent_equivalence`. Numerische Residuen sind kein exakter Existenzbeweis.

Alle64 ReLU-Präaktivierungen jeder der576 Zellen werden gespeichert. Keine exakt oder bis10⁻¹² mehrdeutige Knickstelle wurde gefunden.

| Root | kleinster absoluter Präwert | nächster Index row,col,Neuron | signierter Präwert | ausreichender knickfreier ∞-Radius |
|---|---|---|---|---|
| W | 0.0039106707 | [0, 0, 21] | 0.0039106707 | 0.00062071093 |
| F0 | 1.2391524e-05 | [3, 0, 52] | -1.2391524e-05 | 2.2379047e-06 |

Der Radius wird als min|aᵢq|/Lq aus der **exakten lokalen linearen Präaktivierung** bestimmt; Lq ist die Zeilensumme der absoluten Quellkoeffizienten über Selbst- und vier Nachbarzellen. Er beschreibt eine hinreichende offene Umgebung mit unveränderten ReLU-Aktivierungen, keine Attraktorbasis. Maximale Root-Korrekturkomponente F=0 liegt deutlich darunter. Größere Störungen können diesen konservativen Bereich verlassen; ihre tatsächlichen Aktivierungswechsel werden gemessen. Tanh ist glatt; `remainder` der Winkel ist bei Variante B vom Zustandsupdate entkoppelt, θ ist fest. Der binäre Readout ist nur Diagnose und fließt nicht in G zurück.

![Roots und ReLU-Abstände](04_roots_and_relu_margins.png)

## 2. Alle räumlichen W-Moden — Frage2

**epistemic_status: observation**

Für P=(h,L,gx,gy), K=W₂ diag(1[a>0]) W₁ und S=diag(1−(G/4)²) lauten die fünf16×16-Blöcke:

- B₀=S[I+0,2(Kh−KL)].
- B_E/W=0,2 S(0,25 KL ±0,5 Kx).
- B_N/S=0,2 S(0,25 KL ±0,5 Ky).

Dies ist DG, **nicht DG−I**. Residualterm und Tanh-Ableitung sind enthalten. Quelle relativ zur Ausgabe: E=(+u,0), W=(−u,0), N=(0,+v), S=(0,−v). Die plane Welle ist exp(i(kₓu+kᵧv)); somit J(k)=B₀+B_E exp(ikₓ)+B_W exp(−ikₓ)+B_N exp(ikᵧ)+B_S exp(−ikᵧ). k=2πn/24, n=0…23. Die gewöhnliche FFT-Zeilenfrequenz hat wegen v=−row das umgekehrte Vorzeichen.

Alle Blöcke sind an allen Zellen translationsgleich. Die576 Moden wurden jeweils vollständig mit16 Eigenwerten berechnet: **9216/9216 numerisch innerhalb des Einheitskreises: True**. Global ρ=0.95525116, Abstand zur Einheit 0.044748839. Dominante Mode: {'nx': 0, 'ny': 0, 'eigen_index': 0, 'real': 0.9552511607045773, 'imag': -4.956115919428326e-18, 'modulus': 0.9552511607045773}; bei k=0 ist die Wellenlänge unendlich, bei einem Nichtnullindex (nₓ,nᵧ) beträgt sie24/√(nₓ²+nᵧ²) in Gitterabständen nach Rückfaltung auf signierte Indizes. Größter Betrag unter den Nichtnullmoden: 0.95502319; uniforme Mode: 0.95525116. Die nächstliegende Mode ist damit vollständig räumlich erfasst, keine alleinige uniforme Stabilitätsannahme.

Langsamste nichtuniforme Mode: {'nx': 0, 'ny': 23, 'signed_nx': 0, 'signed_ny': -1, 'wavelength_lattice_spacings': 24.0, 'real': 0.9550213835196307, 'imag': 0.001855372434488245, 'modulus': 0.9550231857848375}, einschließlich Wellenlänge in Gitterabständen. Richtungsvergleich: maxρ auf kᵧ=0 ohne Ursprung 0.95483881, auf kₓ=0 ohne Ursprung 0.95502319. Nichtnullmoden und Richtungen bleiben separat; keine Behauptung über beliebige andere Gittergrößen. Das optionale kontinuierlich dichte Brillouin-Gitter wurde nicht benötigt und nicht gerechnet.

Kontrollen: k=0 gegen den AD-Jacobian der uniformen16D-Abbildung, konjugierte Symbole, sämtliche Eigenpaarreste, Fourierwirkung gegen Full-grid-AD-JVP und fünf reale Sinusmoden. Maximaler relativer Audit-Eigenpaarfehler **3.0069355e-15**, Symboldifferenz **1.2118257e-16**; FFT/JVP-Fehler 3.6688975e-16. Alle Werte und Moden stehen in `W_all_modes.tsv` / `W_fourier.npz`.

![Fourier-Stabilität](02_W_Fourier_stability.png)

## 3. Vollständige F-Stabilität und Gegencheck — Frage3

**epistemic_status: observation**

Der tatsächliche periodische9216×9216-Jacobian enthält fünf lokale16×16-Quellblöcke pro Zelle, insgesamt737280 strukturelle skalare Einträge. Sparse-Matrixwirkung und Transponierte wurden gegen unabhängige AD-JVP/VJP geprüft: relative Maximalfehler 4.5144517e-16 bzw. 3.7264551e-16. Jede Quell-/Ausgabezuordnung wurde auf Kardinalnachbarschaft und Torusrand geprüft. Zentrale Differenzen nutzen Schritte10⁻³,10⁻⁵,10⁻⁷,10⁻⁹ an global zufälligen und lokalisierten Richtungen, einschließlich tatsächlich gemessener ReLU-Grenzwechsel. Große Schritte über Knicke sind kein Gegenbeweis zum lokalen Jacobian; zu kleine Schritte zeigen Auslöschung. Vollständige Fehlerkurven: `derivative_checks.json`.

Arnoldi sucht largest modulus, tol10⁻¹⁰, maxiter10000, unabhängig deterministische Startvektoren. Jede Konfiguration besitzt ein300s-Limit; keine unbegrenzte nachträgliche Suche.

| k | Krylov ncv | RNG-Seed | konvergiert | zurückgegebene Paare | ρ | größter normalisierter Eigenpaarrest | Sekunden |
|---|---|---|---|---|---|---|---|
| 32 | 160 | 350200 | True | 32 | 0.98913129 | 1.871668e-13 | 1.6707053 |
| 64 | 256 | 350201 | True | 64 | 0.98913129 | 1.4836942e-11 | 8.1882113 |
| 128 | 400 | 350202 | True | 128 | 0.98913129 | 1.5551354e-11 | 32.992333 |

Die führenden32-Cluster stimmen zwischen den Konfigurationen bis zu nächster-Nachbar-Differenzen [2.4713564528155985e-13, 1.766364832178624e-13] überein. Residuum eines Paares: ||Jv−λv||/(||Jv||+|λ|·||v||). Komplexe konjugierte Paare und nahe Eigenwerte werden nicht zu unabhängigen Stabilitätsbelegen addiert. Ein kleiner Rest allein würde unentdeckte größere Eigenwerte nicht ausschließen.

Der unabhängige dichte LAPACK-Lauf berechnet **alle 9216 Eigenwerte** des vollständigen 9216×9216-Jacobians in 171.52794 Sekunden. Er ergibt ρ=0.98913129; alle Eigenwerte liegen numerisch innerhalb des Einheitskreises: **True**. Größter Abstand eines Arnoldi-Eigenwerts zum nächstliegenden dichten Eigenwert: 5.5187299e-12. Anzahl dichter Eigenwerte mit Betrag≥0,98: 11.

Der zusätzliche positive Vergleichsoperator |J| wurde über101 positive Gewichtungsvektoren auf eine gewichtete ∞-Norm-Kontraktionsschranke getestet. Beste numerische Schranke **1.5111511**, <1: **False**. Ein misslungener Normnachweis ist **keine Instabilität**. Auch eine numerische Schranke ohne auswärts gerundete Intervallarithmetik ist kein formales Zertifikat. Der dichte Gegencheck liefert dagegen ein unabhängiges **vollständiges numerisches Spektrum**, keine rigorose intervallarithmetische Obergrenze. Damit ist die Aussage stärker als reine partielle Arnoldi-Evidenz, bleibt aber numerisch.

Dominanter F-Eigenwert: {'real': 0.9891312868531352, 'imag': 0.0, 'modulus': 0.9891312868531352}; ρ=0.98913129, Stabilitätsabstand 0.010868713. Nonnormalität: ||JᵀJ−JJᵀ||F/||J||F²=0.0014299491; dieser von null verschiedene Kommutator und eventuelle transiente Normzunahmen werden nicht mit ρ verwechselt. Verschiebungen auf dem diskreten Torus erzeugen symmetrieverwandte Lösungen, keine notwendige kontinuierliche Null-/Neutralmode. Alle Vergleiche halten die Koordinaten fest.

![Vollständige Spektren](01_spectra.png)

![Dominante F-Moden](03_F_dominant_modes.png)

## 4. Rückkehr zum identischen mikroskopischen Zustand — Frage4

**epistemic_status: observation**

Je Root acht feste unabhängige Gaußrichtungen (Seeds350300…350307), auf **globales Komponenten-RMS=1** normiert, mit Amplituden10⁻⁷,10⁻⁵,10⁻³. Dieselben acht Richtungen werden gepaart an W und F verwendet; dadurch entstehen keine16 unabhängigen Richtungsziehungen. Hinzu kommen beide Vorzeichen reeller dominanter F-Richtungen; bei komplexen Paaren Real-/Imaginärteile mit dokumentierter Phasenwahl. W erhält k=0 und die langsamste nichtuniforme Mode, jeweils reale Raumrichtungen und beide Vorzeichen. Namen, tatsächliche Eigenwerte, Phasen-/Vorzeichenwahl und tatsächliche Anfangsnormen sind archiviert. Es gibt keine Seed-Manipulation.

Jeder Störungslauf besitzt einen gepaarten ungestörten Rootlauf. Aufgezeichnet werden Abstand zum **ursprünglichen identischen Root**, maximaler Zellabstand, maximale Komponente, gesamter Maskenfehler, minimale korrekte Logitmarge, ausgehender Schrittrest, Abweichung vom zeitgleichen Kontrolllauf und ReLU-Wechsel. Dichte vollständige Zustände t=0…128, danach vollständige Checkpoints bei256,512,1024,2048,4096; nur bei bis4096 ungelöster Rückkehr Verlängerung bis10000. Tatsächliche individuelle Horizonte stehen in den Dateien; keine nichtbeobachteten Daten als Erfolg gewertet.

Rückkehr = RMS≤10⁻¹⁰ **und** maximale Komponente≤10⁻⁸ für die letzten32 aufeinanderfolgenden Updates. „Erste Rückkehr“ ist Abschluss eines32er-Fensters, nicht bloß das erste Unterschreiten. Sensitivität: locker(10⁻⁹,10⁻⁷), streng(10⁻¹¹,10⁻⁹), jeweils identische32-Regel. Maskengleichheit genügt nicht.

| Root | Tests | Rückkehr primär | locker | streng | tatsächliche Horizonte | max. End-RMS | max. End-∞ | max. Maskenfehler | Tests mit ReLU-Wechsel |
|---|---|---|---|---|---|---|---|---|---|
| W | 42 | 42 | 42 | 42 | 4096 | 1.4054959e-14 | 4.9737992e-14 | 0 | 0 |
| F0 | 30 | 30 | 30 | 30 | 4096 | 1.0228724e-15 | 2.1260771e-14 | 0 | 10 |

| Root | max. ungestörtes Drift-RMS | max. ungestörte Drift-∞ | Präzisionsboden für linearen Vergleich, RMS |
|---|---|---|---|
| W | 1.3236122e-14 | 4.4408921e-14 | 1.3236122e-12 |
| F0 | 1.2991589e-18 | 1.110223e-16 | 1e-13 |

Der Boden max(10⁻¹³,100×ungestörter maximaler RMS-Drift) gilt nur für die Auswertung auflösbarer linearer Vergleiche; er ersetzt nicht das separat gesetzte Rückkehrkriterium. Es werden absolute und gepaarte Vektorabstände getrennt gespeichert. Das ist ein lokaler finite-Amplituden-Test, keine globale Basin-Studie.

Alle72 vorgesehenen Störungsproben erfüllen die Rückkehrregel bereits innerhalb4096; die bedingte Verlängerung auf10000 wurde deshalb nicht ausgelöst. Zehn F-Proben wechseln zeitweilig die ReLU-Aktivierungsregion, kehren aber ebenfalls zurück. In den untersuchten Richtungen wurde keine vorübergehende RMS-Zunahme über den Anfangswert beobachtet; das schließt solche Richtungen für die nonnormale Matrix allgemein nicht aus.

## 5. Lineare Theorie gegen volle Dynamik — Frage5

**epistemic_status: observation**

Für jede Störung wird parallel δHlin(t+1)=JδHlin(t) bis128 fortgeschrieben. Start ist die **tatsächlich im Gitter dargestellte** Differenz nach float64-Addition, nicht eine idealisierte ungerundete Sollamplitude. Gespeichert werden volle Vektorfehler gegenüber δHnl=H(t)−Hroot und gegenüber H(t)−Hcontrol(t), normiert auf den linearen Vektor oberhalb des Kontrollbodens. Einzelvektoren sind bei neun frühen Terminen archiviert; der Audit propagiert sie erneut aus δH0.

Die folgende Tabelle mittelt relative Vektorfehler pro Richtung über auflösbare t=1…32 und nimmt dann den Median der **acht Zufallsrichtungen**. Modenproben sind darin nicht als weitere Zufallsreplikate gezählt.

| Root | Amplitude | Zufallsrichtungen | relativer Vektorfehler | gepaarter relativer Fehler | Richtungen mit ReLU-Wechsel | maximale Normverstärkung |
|---|---|---|---|---|---|---|
| W | 1e-07 | 8 | 1.004905e-06 | 1.1932525e-07 | 0 | 1 |
| W | 1e-05 | 8 | 9.2621556e-06 | 9.2573354e-06 | 0 | 1 |
| W | 0.001 | 8 | 0.00092570544 | 0.00092570539 | 0 | 1 |
| F0 | 1e-07 | 8 | 9.8982993e-08 | 9.8985849e-08 | 0 | 1 |
| F0 | 1e-05 | 8 | 8.6152123e-06 | 8.6152123e-06 | 0 | 1 |
| F0 | 0.001 | 8 | 0.0045530991 | 0.0045530991 | 8 | 1 |

Bei kleineren Amplituden wird die lineare Näherung bis zum Rundungsboden genauer; große Amplituden können die Aktivierungsregion wechseln. Die tatsächlichen Kurven und Tabelle sind maßgeblich, keine pauschale Monotonie bei Unter-Rundungs-Signalen. Für reelle isolierte Eigenrichtungen ist |λ|ᵗ die Normvorhersage; komplexe Paare werden über die reale invarianten Unterraumdynamik Jᵗ erfasst, einschließlich Phasen und Nichtorthogonalität. Zufallsrichtungen mischen Moden und werden **nicht** auf eine einzige Exponentialfunktion gezwungen. Maximale beobachtete RMS-Verstärkung: W 1, F 1; ρ<1 verbietet transientes Wachstum bei nonnormalen Matrizen nicht.

![Relaxation und lineare Vorhersage](05_relaxation_and_linear_prediction.png)

![Signalgröße und ReLU-Wechsel](06_small_signal_and_activation_changes.png)

## 6. Schlussfolgerung, Unsicherheit und Audit

**epistemic_status: inference**

Im endlichen diskreten Zustandsraum ist die Linearisierungsaussage: Ist G in einer Umgebung eines exakten Fixpunkts stetig differenzierbar und liegen sämtliche Eigenwerte von DG strikt im Einheitskreis, dann ist der Fixpunkt lokal asymptotisch stabil. ReLU-Abstände zeigen hier eine offene glatte Aktivierungsregion um die numerischen Kandidaten; die beiden vollständigen numerischen Spektren und die unabhängigen nichtlinearen Rückkehrproben sind damit konsistent. Das unterstützt zwei koexistierende lokal stabile Zustände derselben Regel bei festem Orientierungsparameter, **nicht** die globale Anziehung jedes Zustands. Die Existenz eines mathematisch exakten nahen Fixpunkts und rigorose Spektralschranken wurden nicht intervallarithmetisch zertifiziert.

**epistemic_status: uncertainty**

Die acht Starts decken die vorgegebene Task34-Kohorte ab und nicht alle möglichen F-Lösungen. Andere Orte/Orientierungen und größere Störungen wurden nicht in einen globalen Eindeutigkeits-/Basinanspruch aufgenommen. Fehler der numerischen Eigenrechnungen werden durch Reste, mehrere Krylovräume und den dichten Gegencheck abgeschätzt; dies ersetzt keinen computerassistierten Beweis mit rigorosen Fehlerintervallen. θ ist fest; Stabilität in einem erweiterten Modell mit frei veränderlichen Winkeln wird nicht behauptet.

**epistemic_status: observation**

Unabhängiger Audit bestanden=True: Originalmodell, alle576 Fouriermoden und9216 Fourier-Eigenpaare, Sparse-/Transpose-/AD-Kontrollen, tatsächliche dtype, Anfangsnormierung, gespeicherte lineare Vektoren, alle vollständigen Binärmasken (303178), reale Horizonte und kein ausgelassener Störungslauf. Frühere Tasks20…34: **902 unveränderte Manifest-Dateieinträge**. Quell-/Code-/NPZ-Hashes stehen im Plan und Laufprotokoll, vollständiger Lieferumfang in `manifest.sha256`.

Der erste Programmstart der neuen virtuellen Umgebung scheiterte vor jeglicher wissenschaftlicher Rechnung am fehlenden NumPy-Import: ein venv übernimmt nicht automatisch die Pakete des verwendeten anderen venv. Der isolierte Suchpfad zur bestehenden Torch-/NumPy-Umgebung wurde ergänzt, der Fehler als `startup_import_failure.log` erhalten. Vor diesem technischen Startfehler wurde kein `SPECTRAL_STARTED.json` geschrieben.

Nach den vollständig gespeicherten42 W-Störungstests fehlte beim Übergang zum F die Datei `target.npz`; die F-Integration hatte noch nicht begonnen. Der Elternprozess brach entsprechend ab, Fehler bleiben in `failure.json`, `relaxation_failure.json` und Logs erhalten. `resume.py` erstellt die unveränderte Task34-Zielmaske und startet nur die fehlenden F-Tests. `prepare.py` wurde für zukünftige getrennte Reproduktionen um das Erzeugen der Zielmaske ergänzt.

Dieser F-Lauf erreichte4096, scheiterte aber beim Schreiben des komprimierten Archivs an **voller Systempartition (ENOSPC)**. Das unvollständige Archiv wurde samt Hash und Pfad im privaten Datenbereich erhalten. Ausschließlich die großen eigenen Task35-Dateien wurden nach `/data/claus/private/SymmetricMorpho/35_Fixed_Point_Verification_and_Spectral_Stability` verlagert; am Projektpfad liegen dafür Symlinks. `storage_recovery.py` wiederholt die30 F-Proben **einmal deterministisch mit identischen Startarrays, Seeds, Amplituden, Code und Horizont**, um das vollständige Archiv zu erzeugen. Die vorher protokollierten Fortschrittswerte stimmen überein; keine erfolgsabhängige Auswahl oder Ersetzung. W-Archiv, Roots und Spektren bleiben unverändert, W-SHA vor/nach identisch. `RECOVERY.json` und `STORAGE_RECOVERY.json` bestätigen die abgeschlossene Behebung. Alle ursprünglichen Fehlerdateien und Logs sind bewusst erhalten; die lokale Dropbox-Kopie enthält reguläre vollständige Dateien.

Ein anschließender reiner Grafikaufruf verwendete die Skalenoption `linthresh` zunächst an der falschen Matplotlib-Methode; die Option wurde an `set_yscale` verschoben. Dieser Darstellungsfehler und die abschließende Achsenkorrektur beeinflussen keine wissenschaftlichen Daten. Sechs fertige Abbildungen wurden visuell kontrolliert.

**epistemic_status: speculation**

Die Koexistenz kann ein dynamisches Bild eines weißen und eines organisierten F-Zustands motivieren. Aussagen über universelle Entwicklungsprogramme, biologische Multistabilität oder globale Attraktorlandschaften würden weitergehende Versuche benötigen und sind kein Ergebnis dieses Tasks.

Reproduktionsbefehle und Arrays siehe `README.md`. Lokal/Dropbox und Serverpfad `/home/claus/projects/SymmetricMorpho/35_Fixed_Point_Verification_and_Spectral_Stability` sind synchronisiert. Nach Task35 Stopp, kein automatischer Task36.
