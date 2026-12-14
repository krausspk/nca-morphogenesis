# -*- coding: utf-8 -*-
"""Self-contained German results, qualifications and reproducible archive guide."""
import json
import numpy as np
from common import ROOT,EXPECTED


def f(value):
  return f'{float(value):.8g}'


def main():
  s=json.loads((ROOT/'summary.json').read_text());v=json.loads((ROOT/'verification.json').read_text());r=s['roots'];W=s['W'];ws=json.loads((ROOT/'W_spectral.json').read_text())
  reps=s['root_representative_ids'];name=f'F{reps[0]}';F=s['F'][name];non=s['nonlinear'];root_F=r['F'][reps[0]]
  compact=[]
  for label,res,pre,rho,margin,mode in [('W',r['W_residual'],ws['ReLU']['min_abs'],W['rho'],W['margin'],str(W['dominant_mode'])),
    (name,root_F['residual'],F['ReLU']['min_abs'],F['rho'],F['margin'],str(F['dominant']))]:
    mode_text=f"k=({W['dominant_mode']['nx']},{W['dominant_mode']['ny']})" if label=='W' else f"λ={f(F['dominant']['real'])}{F['dominant']['imag']:+.3g}i"
    caveat='vollständige Fouriermoden; numerisch' if label=='W' else 'vollständig dicht + Arnoldi; numerisch'
    compact.append(f"| {label} | {f(res['component_RMS'])} | {f(res['infinity'])} | {f(pre)} | {f(rho)} | {f(margin)} | {mode_text} | {non[label]['returned']}/{non[label]['trials']} | {caveat} |")
  root_table='\n'.join(f"| {row['id']} | {f(row['residual']['L2'])} | {f(row['residual']['component_RMS'])} | {f(row['residual']['infinity'])} | {row['mask_errors']} | {f(row['min_correct_margin'])} | {f(row['correction']['component_RMS'])} |" for row in r['F'])
  configs='\n'.join(f"| {c['k']} | {c['ncv']} | {c['seed']} | {c['converged']} | {c['n']} | {f(c['rho'])} | {f(c['max_normalized_residual'])} | {f(c['elapsed'])} |" for c in F['Arnoldi_configs'])
  trial_table='\n'.join(f"| {label} | {n['trials']} | {n['returned']} | {n['returned_looser']} | {n['returned_stricter']} | {','.join(map(str,n['horizons']))} | {f(n['max_final_RMS'])} | {f(n['max_final_infinity'])} | {n['max_mask_error']} | {n['trials_crossing_ReLU']} |" for label,n in non.items())
  amp_table='\n'.join(f"| {x['root']} | {x['amplitude']:g} | {x['n_random']} | {f(x['median_early32_relative_error'])} | {f(x['median_early32_paired_relative_error'])} | {x['trials_crossing_ReLU']} | {f(x['max_amplification'])} |" for x in s['small_signal_groups'])
  floor_table='\n'.join(f"| {label} | {f(x['unperturbed_max_RMS'])} | {f(x['unperturbed_max_infinity'])} | {f(x['precision_floor_component_RMS'])} |" for label,x in s['precision'].items())
  kink_table='\n'.join(f"| {label} | {f(pre['min_abs'])} | {pre['closest_index']} | {f(pre['closest_value'])} | {f(s['activation_region_safe_infinity_radius'][label])} |" for label,pre in [('W',ws['ReLU']),(name,F['ReLU'])])
  dense=F['dense']
  dense_statement=(f"Der unabhängige dichte LAPACK-Lauf berechnet **alle {dense['n']} Eigenwerte** des vollständigen 9216×9216-Jacobians in {f(dense['elapsed'])} Sekunden. "
    f"Er ergibt ρ={f(dense['rho'])}; alle Eigenwerte liegen numerisch innerhalb des Einheitskreises: **{dense['all9216_inside']}**. "
    f"Größter Abstand eines Arnoldi-Eigenwerts zum nächstliegenden dichten Eigenwert: {f(dense['nearest_Arnoldi_to_dense'])}. "
    f"Anzahl dichter Eigenwerte mit Betrag≥0,98: {dense['count_abs_ge098']}.") if dense else "Ein vollständiges dichtes Spektrum steht nicht zur Verfügung; der Status des begrenzten Versuchs ist separat archiviert. Die F-Aussage bleibt partielle iterative Evidenz, keine globale obere Schranke."
  root_corrections=max(x['correction']['infinity'] for x in r['F'])
  text=f'''# Task35 — Fixpunktverifikation und spektrale Stabilität

## Kernergebnis und Vergleich

**epistemic_status: observation**

Der weiße homogene Zustand und das reife F sind zwei klar verschiedene numerische Nullstellen derselben unveränderten 9216D-Zustandsabbildung bei festem θ=0°. Die acht float64-F-Endpunkte aus Task34 bilden innerhalb der vorab gesetzten Toleranzen **{len(reps)}** unterscheidbare F-Kandidatengruppe(n). Für W sind alle räumlichen Moden berechnet, für F liegen mehrere Arnoldi-Rechnungen und der nachfolgend dokumentierte unabhängige vollständige Gegencheck vor.

| Root | Rest Komponenten-RMS | Rest ∞-Norm | kleinster abs(ReLU-Präwert) | ρ | 1−ρ | dominante Mode | mikroskopische Rückkehr / Tests | Gegencheck / Grenze |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(compact)}

**epistemic_status: inference**

Die Ergebnisse stützen numerisch die Koexistenz zweier lokal asymptotisch stabiler Fixpunkte. Voraussetzung der mathematischen Linearisierungsaussage ist ein tatsächlicher differenzierbarer Fixpunkt mit sämtlichen Eigenwertbeträgen unter eins. Hier sind Nullstellen und Spektren mit hoher numerischer Genauigkeit geprüft; eine intervallarithmetische Existenz-/Stabilitätsbescheinigung wird nicht behauptet. Keine globale Eindeutigkeit oder globale Anziehung, keine biologische Allgemeingültigkeit.

## 0. Modell, Provenienz und Plan

**epistemic_status: observation**

Task20-F-R1, `SteerableNCA('B')`, Update2500; Checkpoint-SHA-256:

`{EXPECTED}`

Originale Gewichte und originale `model.step`-Abbildung G. 24×24-Torus, 16 Komponenten pro Zelle; H hat9216 Freiheitsgrade, row-major `((row*24+col)*16+channel)`. θ bleibt0 und gehört **nicht** zum untersuchten Zustandsraum. Seed-relative Koordinaten: u=col mod24, v=−row mod24, ursprünglicher Seedort (0,0). Es wird **kein Seed hinzugefügt oder entfernt**, kein Zustand geclippt, kein Training und kein externer Antrieb verwendet. Readout>0 bedeutet schwarz; das gesamte 576-Pixel-Bild wird kontrolliert. Ziel-F:20 schwarze,556 weiße Pixel, ursprünglicher Seedort weiß.

Quellen sind die acht vollständig ab t=0 rekonstruierten float64-Paare aus Task34, Schlüssel `reconstruction64.npz/h_10000` mit Shape(2,8,24,24,16), gesäter Zweig Index1. Start der homogenen Nullstelle: `reference.npz/root` aus Task34. Die tatsächlichen Schlüssel wurden vor Implementierung gelesen. `plan.json` bindet Quellen, frühere Manifeste, Toleranzen, Spektralbudgets, Seeds und Störungsprotokoll **vor** den neuen Tests. Parameter und alle primären Zwischenwerte sind tatsächlich float64; {r['actual_float64_hooks']} Hook-Prüfungen an Linear-/ReLU-Ausgaben bestätigen dies. Eigenrechnungen nutzen complex128.

Server `research-gpu`, CPU: Hauptrechnung zwei Threads, separater dichter Lauf maximal vier Threads,8GiB Adressraum und600s. GPU-Belegung wurde geprüft; für diese sparse/double- und Reproduktionsrechnungen wurde die CPU verwendet. Eigene Aufgaben-Umgebung `.venv-task35`, SciPy1.16.3, ursprüngliches Torch2.5.1+cu118 und NumPy2.5.4; keine Änderung an der bestehenden Morphogenesis-Umgebung. `environment.json` und `analysis_environment.json` halten die tatsächlichen Server-/Auswertungsversionen fest. Langlauf persistent in tmux `fixed35`.

## 1. Numerische Nullstellen — Frage1

**epistemic_status: observation**

Uniforme Abbildung g: Nachbarsummen, Laplace und Gradienten reduzieren sich exakt auf den uniformen Selbstvektor. Die erneute float64-Prüfung von g(hW)−hW startet an der Task34-Nullstelle. Uniforme L2-Restnorm **{f(r['W_uniform_residual']['L2'])}**, Änderung gegenüber Task34 **{f(r['W_correction_from_Task34']['L2'])}**. Der Start erfüllt bereits das Ziel <10⁻¹³; ein Newton-Schritt auf Rundungsniveau wurde deshalb nicht erzwungen. Danach wird hW auf das **gesamte** Gitter broadcastet und unabhängig mit G ausgewertet: L2={f(r['W_residual']['L2'])}, Komponenten-RMS={f(r['W_residual']['component_RMS'])}, ∞={f(r['W_residual']['infinity'])}. Der größere Gesamt-L2-Wert enthält den Faktor√576 gegenüber einer einzelnen uniformen Zelle. Weiß-Marge {f(r['W_margin'])}.

F-Akzeptanz vorab: RMS≤10⁻¹² und ∞≤10⁻¹⁰. Alle acht Ausgangsarrays bleiben erhalten; akzeptierte Rundungsreste werden nicht durch unnötige Newton-Korrekturen verändert. Falls ein Kandidat die Schwellen verfehlt hätte, waren weitere Originaliteration und gedämpfte Newton-Krylov-Verfeinerung vorgesehen. Die tatsächlich verwendete Methode steht für jeden Kandidaten in `roots.json`.

| ID | Rest L2 | Rest RMS | Rest ∞ | vollständiger Maskenfehler | minimale korrekte Logitmarge | Korrektur-RMS |
|---|---|---|---|---|---|---|
{root_table}

**Frage6: gemeinsamer F-Root?** Maximale paarweise Abstände der geprüften Endkandidaten: L2 **{f(s['F_pairwise_max_L2'])}**, Komponenten-RMS **{f(s['F_pairwise_max_RMS'])}**, maximale Komponente **{f(s['F_pairwise_max_infinity'])}**, maximale Zell-L2-Norm **{f(s['F_pairwise_max_cell_L2'])}**. Gruppierung nach beiden Kriterien RMS≤10⁻¹² und ∞≤10⁻¹⁰; Repräsentanten {reps}. Das ist Übereinstimmung innerhalb numerischer Toleranzen, keine globale Einzigartigkeit. Übersetzte F-Zustände und andere Orientierungen sind nicht in diese Gruppierung verschoben worden.

### Unabhängige Update- und Differenzierbarkeitsprüfung

Ein separat implementiertes NumPy-G verwendet explizite periodische Nachbarn, dieselben Gewichte und ursprüngliche Tanh-/Residualskalierung. Es wurde zuerst auf W, F, allgemeinem Gaußfeld, ursprünglichem schwachem Hintergrund und gestörtem W gegen originales G validiert. Größter Root-Updateunterschied im unabhängigen Audit: **{f(v['independent_numpy_update_max_abs'])}**. Die einzelnen allgemeinen Prüfzustände stehen in `roots.json/independent_equivalence`. Numerische Residuen sind kein exakter Existenzbeweis.

Alle64 ReLU-Präaktivierungen jeder der576 Zellen werden gespeichert. Keine exakt oder bis10⁻¹² mehrdeutige Knickstelle wurde gefunden.

| Root | kleinster absoluter Präwert | nächster Index row,col,Neuron | signierter Präwert | ausreichender knickfreier ∞-Radius |
|---|---|---|---|---|
{kink_table}

Der Radius wird als min|aᵢq|/Lq aus der **exakten lokalen linearen Präaktivierung** bestimmt; Lq ist die Zeilensumme der absoluten Quellkoeffizienten über Selbst- und vier Nachbarzellen. Er beschreibt eine hinreichende offene Umgebung mit unveränderten ReLU-Aktivierungen, keine Attraktorbasis. Maximale Root-Korrekturkomponente F={f(root_corrections)} liegt deutlich darunter. Größere Störungen können diesen konservativen Bereich verlassen; ihre tatsächlichen Aktivierungswechsel werden gemessen. Tanh ist glatt; `remainder` der Winkel ist bei Variante B vom Zustandsupdate entkoppelt, θ ist fest. Der binäre Readout ist nur Diagnose und fließt nicht in G zurück.

![Roots und ReLU-Abstände](04_roots_and_relu_margins.png)

## 2. Alle räumlichen W-Moden — Frage2

**epistemic_status: observation**

Für P=(h,L,gx,gy), K=W₂ diag(1[a>0]) W₁ und S=diag(1−(G/4)²) lauten die fünf16×16-Blöcke:

- B₀=S[I+0,2(Kh−KL)].
- B_E/W=0,2 S(0,25 KL ±0,5 Kx).
- B_N/S=0,2 S(0,25 KL ±0,5 Ky).

Dies ist DG, **nicht DG−I**. Residualterm und Tanh-Ableitung sind enthalten. Quelle relativ zur Ausgabe: E=(+u,0), W=(−u,0), N=(0,+v), S=(0,−v). Die plane Welle ist exp(i(kₓu+kᵧv)); somit J(k)=B₀+B_E exp(ikₓ)+B_W exp(−ikₓ)+B_N exp(ikᵧ)+B_S exp(−ikᵧ). k=2πn/24, n=0…23. Die gewöhnliche FFT-Zeilenfrequenz hat wegen v=−row das umgekehrte Vorzeichen.

Alle Blöcke sind an allen Zellen translationsgleich. Die576 Moden wurden jeweils vollständig mit16 Eigenwerten berechnet: **9216/9216 numerisch innerhalb des Einheitskreises: {W['all9216_inside']}**. Global ρ={f(W['rho'])}, Abstand zur Einheit {f(W['margin'])}. Dominante Mode: {W['dominant_mode']}; bei k=0 ist die Wellenlänge unendlich, bei einem Nichtnullindex (nₓ,nᵧ) beträgt sie24/√(nₓ²+nᵧ²) in Gitterabständen nach Rückfaltung auf signierte Indizes. Größter Betrag unter den Nichtnullmoden: {f(W['maximum_nonzero_mode'])}; uniforme Mode: {f(W['k0_rho'])}. Die nächstliegende Mode ist damit vollständig räumlich erfasst, keine alleinige uniforme Stabilitätsannahme.

Langsamste nichtuniforme Mode: {W['slowest_nonzero_mode']}, einschließlich Wellenlänge in Gitterabständen. Richtungsvergleich: maxρ auf kᵧ=0 ohne Ursprung {f(W['directional_max_rho_kx_only'])}, auf kₓ=0 ohne Ursprung {f(W['directional_max_rho_ky_only'])}. Nichtnullmoden und Richtungen bleiben separat; keine Behauptung über beliebige andere Gittergrößen. Das optionale kontinuierlich dichte Brillouin-Gitter wurde nicht benötigt und nicht gerechnet.

Kontrollen: k=0 gegen den AD-Jacobian der uniformen16D-Abbildung, konjugierte Symbole, sämtliche Eigenpaarreste, Fourierwirkung gegen Full-grid-AD-JVP und fünf reale Sinusmoden. Maximaler relativer Audit-Eigenpaarfehler **{f(v['all9216_Fourier_eigenpair_maxrelative'])}**, Symboldifferenz **{f(v['all576_Fourier_symbols_max_abs'])}**; FFT/JVP-Fehler {f(ws['FFT_JVP_relative_error'])}. Alle Werte und Moden stehen in `W_all_modes.tsv` / `W_fourier.npz`.

![Fourier-Stabilität](02_W_Fourier_stability.png)

## 3. Vollständige F-Stabilität und Gegencheck — Frage3

**epistemic_status: observation**

Der tatsächliche periodische9216×9216-Jacobian enthält fünf lokale16×16-Quellblöcke pro Zelle, insgesamt737280 strukturelle skalare Einträge. Sparse-Matrixwirkung und Transponierte wurden gegen unabhängige AD-JVP/VJP geprüft: relative Maximalfehler {f(v['sparse_AD_JVP_maxrelative'])} bzw. {f(v['sparse_AD_VJP_maxrelative'])}. Jede Quell-/Ausgabezuordnung wurde auf Kardinalnachbarschaft und Torusrand geprüft. Zentrale Differenzen nutzen Schritte10⁻³,10⁻⁵,10⁻⁷,10⁻⁹ an global zufälligen und lokalisierten Richtungen, einschließlich tatsächlich gemessener ReLU-Grenzwechsel. Große Schritte über Knicke sind kein Gegenbeweis zum lokalen Jacobian; zu kleine Schritte zeigen Auslöschung. Vollständige Fehlerkurven: `derivative_checks.json`.

Arnoldi sucht largest modulus, tol10⁻¹⁰, maxiter10000, unabhängig deterministische Startvektoren. Jede Konfiguration besitzt ein300s-Limit; keine unbegrenzte nachträgliche Suche.

| k | Krylov ncv | RNG-Seed | konvergiert | zurückgegebene Paare | ρ | größter normalisierter Eigenpaarrest | Sekunden |
|---|---|---|---|---|---|---|---|
{configs}

Die führenden32-Cluster stimmen zwischen den Konfigurationen bis zu nächster-Nachbar-Differenzen {F['top32_cluster_nearest_differences']} überein. Residuum eines Paares: ||Jv−λv||/(||Jv||+|λ|·||v||). Komplexe konjugierte Paare und nahe Eigenwerte werden nicht zu unabhängigen Stabilitätsbelegen addiert. Ein kleiner Rest allein würde unentdeckte größere Eigenwerte nicht ausschließen.

{dense_statement}

Der zusätzliche positive Vergleichsoperator |J| wurde über101 positive Gewichtungsvektoren auf eine gewichtete ∞-Norm-Kontraktionsschranke getestet. Beste numerische Schranke **{f(F['weighted_infinity']['weighted_infinity_upper_bound'])}**, <1: **{F['weighted_infinity']['certifies_contraction']}**. Ein misslungener Normnachweis ist **keine Instabilität**. Auch eine numerische Schranke ohne auswärts gerundete Intervallarithmetik ist kein formales Zertifikat. Der dichte Gegencheck liefert dagegen ein unabhängiges **vollständiges numerisches Spektrum**, keine rigorose intervallarithmetische Obergrenze. Damit ist die Aussage stärker als reine partielle Arnoldi-Evidenz, bleibt aber numerisch.

Dominanter F-Eigenwert: {F['dominant']}; ρ={f(F['rho'])}, Stabilitätsabstand {f(F['margin'])}. Nonnormalität: ||JᵀJ−JJᵀ||F/||J||F²={f(F['nonnormal_commutator_Frobenius_over_JF_squared'])}; dieser von null verschiedene Kommutator und eventuelle transiente Normzunahmen werden nicht mit ρ verwechselt. Verschiebungen auf dem diskreten Torus erzeugen symmetrieverwandte Lösungen, keine notwendige kontinuierliche Null-/Neutralmode. Alle Vergleiche halten die Koordinaten fest.

![Vollständige Spektren](01_spectra.png)

![Dominante F-Moden](03_F_dominant_modes.png)

## 4. Rückkehr zum identischen mikroskopischen Zustand — Frage4

**epistemic_status: observation**

Je Root acht feste unabhängige Gaußrichtungen (Seeds350300…350307), auf **globales Komponenten-RMS=1** normiert, mit Amplituden10⁻⁷,10⁻⁵,10⁻³. Dieselben acht Richtungen werden gepaart an W und F verwendet; dadurch entstehen keine16 unabhängigen Richtungsziehungen. Hinzu kommen beide Vorzeichen reeller dominanter F-Richtungen; bei komplexen Paaren Real-/Imaginärteile mit dokumentierter Phasenwahl. W erhält k=0 und die langsamste nichtuniforme Mode, jeweils reale Raumrichtungen und beide Vorzeichen. Namen, tatsächliche Eigenwerte, Phasen-/Vorzeichenwahl und tatsächliche Anfangsnormen sind archiviert. Es gibt keine Seed-Manipulation.

Jeder Störungslauf besitzt einen gepaarten ungestörten Rootlauf. Aufgezeichnet werden Abstand zum **ursprünglichen identischen Root**, maximaler Zellabstand, maximale Komponente, gesamter Maskenfehler, minimale korrekte Logitmarge, ausgehender Schrittrest, Abweichung vom zeitgleichen Kontrolllauf und ReLU-Wechsel. Dichte vollständige Zustände t=0…128, danach vollständige Checkpoints bei256,512,1024,2048,4096; nur bei bis4096 ungelöster Rückkehr Verlängerung bis10000. Tatsächliche individuelle Horizonte stehen in den Dateien; keine nichtbeobachteten Daten als Erfolg gewertet.

Rückkehr = RMS≤10⁻¹⁰ **und** maximale Komponente≤10⁻⁸ für die letzten32 aufeinanderfolgenden Updates. „Erste Rückkehr“ ist Abschluss eines32er-Fensters, nicht bloß das erste Unterschreiten. Sensitivität: locker(10⁻⁹,10⁻⁷), streng(10⁻¹¹,10⁻⁹), jeweils identische32-Regel. Maskengleichheit genügt nicht.

| Root | Tests | Rückkehr primär | locker | streng | tatsächliche Horizonte | max. End-RMS | max. End-∞ | max. Maskenfehler | Tests mit ReLU-Wechsel |
|---|---|---|---|---|---|---|---|---|---|
{trial_table}

| Root | max. ungestörtes Drift-RMS | max. ungestörte Drift-∞ | Präzisionsboden für linearen Vergleich, RMS |
|---|---|---|---|
{floor_table}

Der Boden max(10⁻¹³,100×ungestörter maximaler RMS-Drift) gilt nur für die Auswertung auflösbarer linearer Vergleiche; er ersetzt nicht das separat gesetzte Rückkehrkriterium. Es werden absolute und gepaarte Vektorabstände getrennt gespeichert. Das ist ein lokaler finite-Amplituden-Test, keine globale Basin-Studie.

Alle72 vorgesehenen Störungsproben erfüllen die Rückkehrregel bereits innerhalb4096; die bedingte Verlängerung auf10000 wurde deshalb nicht ausgelöst. Zehn F-Proben wechseln zeitweilig die ReLU-Aktivierungsregion, kehren aber ebenfalls zurück. In den untersuchten Richtungen wurde keine vorübergehende RMS-Zunahme über den Anfangswert beobachtet; das schließt solche Richtungen für die nonnormale Matrix allgemein nicht aus.

## 5. Lineare Theorie gegen volle Dynamik — Frage5

**epistemic_status: observation**

Für jede Störung wird parallel δHlin(t+1)=JδHlin(t) bis128 fortgeschrieben. Start ist die **tatsächlich im Gitter dargestellte** Differenz nach float64-Addition, nicht eine idealisierte ungerundete Sollamplitude. Gespeichert werden volle Vektorfehler gegenüber δHnl=H(t)−Hroot und gegenüber H(t)−Hcontrol(t), normiert auf den linearen Vektor oberhalb des Kontrollbodens. Einzelvektoren sind bei neun frühen Terminen archiviert; der Audit propagiert sie erneut aus δH0.

Die folgende Tabelle mittelt relative Vektorfehler pro Richtung über auflösbare t=1…32 und nimmt dann den Median der **acht Zufallsrichtungen**. Modenproben sind darin nicht als weitere Zufallsreplikate gezählt.

| Root | Amplitude | Zufallsrichtungen | relativer Vektorfehler | gepaarter relativer Fehler | Richtungen mit ReLU-Wechsel | maximale Normverstärkung |
|---|---|---|---|---|---|---|
{amp_table}

Bei kleineren Amplituden wird die lineare Näherung bis zum Rundungsboden genauer; große Amplituden können die Aktivierungsregion wechseln. Die tatsächlichen Kurven und Tabelle sind maßgeblich, keine pauschale Monotonie bei Unter-Rundungs-Signalen. Für reelle isolierte Eigenrichtungen ist |λ|ᵗ die Normvorhersage; komplexe Paare werden über die reale invarianten Unterraumdynamik Jᵗ erfasst, einschließlich Phasen und Nichtorthogonalität. Zufallsrichtungen mischen Moden und werden **nicht** auf eine einzige Exponentialfunktion gezwungen. Maximale beobachtete RMS-Verstärkung: W {f(non['W']['max_amplification'])}, F {f(non[name]['max_amplification'])}; ρ<1 verbietet transientes Wachstum bei nonnormalen Matrizen nicht.

![Relaxation und lineare Vorhersage](05_relaxation_and_linear_prediction.png)

![Signalgröße und ReLU-Wechsel](06_small_signal_and_activation_changes.png)

## 6. Schlussfolgerung, Unsicherheit und Audit

**epistemic_status: inference**

Im endlichen diskreten Zustandsraum ist die Linearisierungsaussage: Ist G in einer Umgebung eines exakten Fixpunkts stetig differenzierbar und liegen sämtliche Eigenwerte von DG strikt im Einheitskreis, dann ist der Fixpunkt lokal asymptotisch stabil. ReLU-Abstände zeigen hier eine offene glatte Aktivierungsregion um die numerischen Kandidaten; die beiden vollständigen numerischen Spektren und die unabhängigen nichtlinearen Rückkehrproben sind damit konsistent. Das unterstützt zwei koexistierende lokal stabile Zustände derselben Regel bei festem Orientierungsparameter, **nicht** die globale Anziehung jedes Zustands. Die Existenz eines mathematisch exakten nahen Fixpunkts und rigorose Spektralschranken wurden nicht intervallarithmetisch zertifiziert.

**epistemic_status: uncertainty**

Die acht Starts decken die vorgegebene Task34-Kohorte ab und nicht alle möglichen F-Lösungen. Andere Orte/Orientierungen und größere Störungen wurden nicht in einen globalen Eindeutigkeits-/Basinanspruch aufgenommen. Fehler der numerischen Eigenrechnungen werden durch Reste, mehrere Krylovräume und den dichten Gegencheck abgeschätzt; dies ersetzt keinen computerassistierten Beweis mit rigorosen Fehlerintervallen. θ ist fest; Stabilität in einem erweiterten Modell mit frei veränderlichen Winkeln wird nicht behauptet.

**epistemic_status: observation**

Unabhängiger Audit bestanden={v['passed']}: Originalmodell, alle576 Fouriermoden und9216 Fourier-Eigenpaare, Sparse-/Transpose-/AD-Kontrollen, tatsächliche dtype, Anfangsnormierung, gespeicherte lineare Vektoren, alle vollständigen Binärmasken ({v['full_binary_masks_checked']}), reale Horizonte und kein ausgelassener Störungslauf. Frühere Tasks20…34: **{v['previous_manifest_entries']} unveränderte Manifest-Dateieinträge**. Quell-/Code-/NPZ-Hashes stehen im Plan und Laufprotokoll, vollständiger Lieferumfang in `manifest.sha256`.

Der erste Programmstart der neuen virtuellen Umgebung scheiterte vor jeglicher wissenschaftlicher Rechnung am fehlenden NumPy-Import: ein venv übernimmt nicht automatisch die Pakete des verwendeten anderen venv. Der isolierte Suchpfad zur bestehenden Torch-/NumPy-Umgebung wurde ergänzt, der Fehler als `startup_import_failure.log` erhalten. Vor diesem technischen Startfehler wurde kein `SPECTRAL_STARTED.json` geschrieben.

Nach den vollständig gespeicherten42 W-Störungstests fehlte beim Übergang zum F die Datei `target.npz`; die F-Integration hatte noch nicht begonnen. Der Elternprozess brach entsprechend ab, Fehler bleiben in `failure.json`, `relaxation_failure.json` und Logs erhalten. `resume.py` erstellt die unveränderte Task34-Zielmaske und startet nur die fehlenden F-Tests. `prepare.py` wurde für zukünftige getrennte Reproduktionen um das Erzeugen der Zielmaske ergänzt.

Dieser F-Lauf erreichte4096, scheiterte aber beim Schreiben des komprimierten Archivs an **voller Systempartition (ENOSPC)**. Das unvollständige Archiv wurde samt Hash und Pfad im privaten Datenbereich erhalten. Ausschließlich die großen eigenen Task35-Dateien wurden nach `/data/claus/private/SymmetricMorpho/35_Fixed_Point_Verification_and_Spectral_Stability` verlagert; am Projektpfad liegen dafür Symlinks. `storage_recovery.py` wiederholt die30 F-Proben **einmal deterministisch mit identischen Startarrays, Seeds, Amplituden, Code und Horizont**, um das vollständige Archiv zu erzeugen. Die vorher protokollierten Fortschrittswerte stimmen überein; keine erfolgsabhängige Auswahl oder Ersetzung. W-Archiv, Roots und Spektren bleiben unverändert, W-SHA vor/nach identisch. `RECOVERY.json` und `STORAGE_RECOVERY.json` bestätigen die abgeschlossene Behebung. Alle ursprünglichen Fehlerdateien und Logs sind bewusst erhalten; die lokale Dropbox-Kopie enthält reguläre vollständige Dateien.

Ein anschließender reiner Grafikaufruf verwendete die Skalenoption `linthresh` zunächst an der falschen Matplotlib-Methode; die Option wurde an `set_yscale` verschoben. Dieser Darstellungsfehler und die abschließende Achsenkorrektur beeinflussen keine wissenschaftlichen Daten. Sechs fertige Abbildungen wurden visuell kontrolliert.

**epistemic_status: speculation**

Die Koexistenz kann ein dynamisches Bild eines weißen und eines organisierten F-Zustands motivieren. Aussagen über universelle Entwicklungsprogramme, biologische Multistabilität oder globale Attraktorlandschaften würden weitergehende Versuche benötigen und sind kein Ergebnis dieses Tasks.

Reproduktionsbefehle und Arrays siehe `README.md`. Lokal/Dropbox und Serverpfad `/home/claus/projects/SymmetricMorpho/35_Fixed_Point_Verification_and_Spectral_Stability` sind synchronisiert. Nach Task35 Stopp, kein automatischer Task36.
'''
  (ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
  (ROOT/'README.md').write_text((ROOT/'README_TEMPLATE.md').read_text(encoding='utf-8'),encoding='utf-8')


if __name__=='__main__':
  main()
