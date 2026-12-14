# -*- coding: utf-8 -*-
"""German scientific report and an English manuscript-ready results paragraph."""
import csv
import json
import numpy as np
from common import ROOT,EXPECTED


def fmt(x):
  return f'{float(x):.6g}'


def pct(x):
  return f'{100*float(x):.3f}'


def main():
  s=json.loads((ROOT/'summary.json').read_text());v=json.loads((ROOT/'verification.json').read_text())
  data=np.load(ROOT/'modes.npz');units=json.loads((ROOT/'units.json').read_text());primary=[r for r in s['physical_units'] if r['primary']]
  rows=list(csv.DictReader((ROOT/'modes.tsv').open(encoding='utf-8'),delimiter='\t'));index=json.loads((ROOT/'figure_index.json').read_text())
  dynamic=[]
  for d in s['demonstrations']:
    for t in d['trials']:
      dynamic.append(f"| {d['unit']} | {t['amplitude']:g} | {'Task35 + Fortsetzung ab128' if d['reuse_Task35'] else 'neue kleine Probe'} | {fmt(t['mean_early32_relative_error'])} | {fmt(t['maximum_valid_relative_error'])} | {t['max_ReLU_switches']} | {t['max_mask_errors']} | {fmt(t['final_RMS'])} |")
  kinematics=[];regions=[];cumulative=[];coupling=[];alignment=[]
  for r in primary:
    members='/'.join(f'M{i:02d}' for i in r['members']);period='—' if r['period_updates'] is None else fmt(r['period_updates'])
    kinematics.append(f"| {r['unit']} ({members}) | {fmt(r['lambda_real'])}{r['lambda_imag']:+.6g}i | {fmt(r['modulus'])} | {fmt(r['decay_updates'])} | {period} | {fmt(r['N_eff'])} | {int(r['d50'])}/{int(r['d90'])}/{int(r['d95'])} |")
    regions.append(f"| {r['unit']} | {pct(r['energy_black'])} | {pct(r['energy_adjacent'])} | {pct(r['energy_other_white'])} | {fmt(r['enrichment_black'])} | {fmt(r['enrichment_adjacent'])} | {fmt(r['enrichment_other_white'])} | {fmt(r['mean_distance'])} |")
    cumulative.append('| '+r['unit']+' | '+' | '.join(pct(r[f'within_d{d}']) for d in [0,1,2,3,4,6,8])+' |')
    coupling.append(f"| {r['unit']} | {pct(r['parallel_energy'])} | {pct(r['orthogonal_energy'])} | {fmt(r['internal_entropy_rank'])} | {fmt(r['internal_participation_rank'])} | {fmt(r['stationary_energy_Pearson'])} | {fmt(r['stationary_energy_Bhattacharyya'])} |")
    if r['kind']=='real':
      raw=rows[units[[u['id'] for u in units].index(r['unit'])]['representative']]
      alignment.append('| '+r['unit']+' | '+' | '.join(fmt(raw['signed_alignment_'+region]) for region in ['black','adjacent','other_white'])+' |')
  displaced=min(primary,key=lambda r:r['within_d4']);i=int(displaced['mode'][1:]);peak=np.unravel_index(np.argmax(data['energy'][i]),(24,24));pu=(peak[1]+12)%24-12;pv=-((peak[0]+12)%24-12)
  white_min=1-max(r['energy_black'] for r in primary);parallel_min,parallel_max=s['primary_parallel_range'];Neff_min,Neff_max=s['primary_Neff_range']
  max_relative=max(t['maximum_valid_relative_error'] for d in s['demonstrations'] for t in d['trials'])
  max_small=max(t['maximum_valid_relative_error'] for d in s['demonstrations'] for t in d['trials'] if t['amplitude']==1e-7)
  phase_record=next(d for d in s['demonstrations'] if d['kind']=='complex_pair');phase=phase_record['phase_diagnostics']
  cluster_text='\n'.join(f"- {c['cluster_id']}: Mitglieder {','.join('M'+str(i).zfill(2) for i in c['members'])}, reeller Rang{c['rank']}, N_eff des normierten Projektors {fmt(c['statistics']['N_eff'])}; größter Hauptwinkel zwischen Arnoldi64/128 {fmt(c['max_principal_angle_rad'])} rad." for c in s['near_clusters']) or 'Keine zusätzlichen nahen Cluster nach der vorab bestimmten Regel.'
  period=next(r['period_updates'] for r in primary if r['unit']==phase_record['unit'])
  english=(f"At the mature F fixed point, eleven algebraic eigenmodes had |λ|≥0.98, comprising seven real modes and two conjugate pairs. "
    f"Their phase-invariant cell-energy envelopes had effective participation counts of {Neff_min:.2f}–{Neff_max:.2f} out of576 cells, compared with576 for homogeneous Fourier-mode envelopes. "
    f"At least {100*white_min:.1f}% of each slow mode's energy was supported by white cells. Localization relative to the target was heterogeneous: "
    f"{100*s['primary_energy_within4_range'][0]:.1f}–{100*s['primary_energy_within4_range'][1]:.1f}% of energy lay within four toroidal Manhattan steps of the F. "
    f"Only {100*parallel_min:.1f}–{100*parallel_max:.1f}% was parallel to the linear readout. "
    f"Six512-update local probes, including two reused Task35 perturbations, agreed with the full linear prediction to relative vector errors below{max_small:.2g} at component-RMS amplitude10⁻⁷, without ReLU switches or binary-mask changes. "
    f"The selected complex pair exhibited damped rotation in a validated real invariant subspace; its predicted period of{period:.1f} updates exceeded the observation window. "
    "These results establish spatially concentrated slow linear responses on this fixed24×24 torus, rather than infinite-domain bound states or biological function.")
  for a,b in [('of576','of 576'),('with576','with 576'),('Six512','Six 512'),('below'+f'{max_small:.2g}','below '+f'{max_small:.2g}'),('amplitude10','amplitude 10'),('of'+f'{period:.1f}','of '+f'{period:.1f}'),('fixed24','fixed 24')]:
    english=english.replace(a,b)
  appendices='\n'.join(f"- [{f['title']}]({f['png']})" for f in index if f['name'].startswith('appendix'))
  text=f'''# Task36 — Räumliche Struktur morphogenetischer Eigenmoden

## Ergebnis und Reichweite

**epistemic_status: observation**

Das reife F besitzt auf dem festen24×24-Torus sehr langsame, räumlich konzentrierte Relaxationsmoden. Alle **11 algebraischen Eigenwerte mit |λ|≥0,98** sind wiedergefunden und geprüft; sie entsprechen **sieben reellen Moden und zwei konjugierten Paaren**, also neun reellen Interpretationseinheiten. Ihre komplexen, phaseninvarianten Energiehüllen besitzen **N_eff={fmt(Neff_min)}…{fmt(Neff_max)}** statt576 Zellen für die homogenen Fourierhüllen.

Die Konzentration liegt überwiegend im **weißen Umfeld**, nicht auf den schwarzen F-Pixeln: Jede dieser langsamen Moden trägt mindestens **{pct(white_min)}%** ihrer Energie in weißen Zellen. Die Lage ist heterogen; der Anteil innerhalb von vier Gitterabständen zum F reicht von **{pct(s['primary_energy_within4_range'][0])}% bis {pct(s['primary_energy_within4_range'][1])}%**. Einzelne Moden sind deutlich versetzt. Der readout-parallele Anteil liegt nur bei **{pct(parallel_min)}…{pct(parallel_max)}%**; entsprechend ist der überwiegende Teil intern readout-orthogonal.

**epistemic_status: inference**

Das unterstützt eine räumlich konzentrierte langsame lineare Dynamik des organisierten Fixpunkts, die von den räumlich uniformen Energiehüllen des weißen Hintergrunds verschieden ist. Langsamer als W bedeutet zunächst längere lineare Relaxation; Lokalisierung folgt erst aus den separat gemessenen räumlichen Energien. Es wird weder eine biologische Funktion noch funktionale Notwendigkeit, Gedächtniskapazität, Regeneration oder ein universeller Mechanismus daraus abgeleitet.

## 1. Quellen, Modell und ressourcenschonender Ablauf

**epistemic_status: observation**

Unverändertes Task20-F-R1, `SteerableNCA('B')`, Update2500; Modell-SHA-256:

`{EXPECTED}`

Task35-W und F0 sowie deren verifizierte9216×9216-Jacobians werden unverändert übernommen. Zustände haben24×24×16 Komponenten, C-order mit schnellstem Kanalindex: `((row*24+col)*16+channel)`. θ=0 bleibt fester Parameter; alle Zustandsrechnungen sind float64, Eigenvektoren complex128. Keine Änderung an Architektur, Regel, Gewichten oder früheren Aufgaben.

Die tatsächlichen Archivschlüssel und Task35-Berichte wurden gelesen. `F0_arnoldi128.npz` enthält128 führende Eigenpaare, `F0_dense.npz` ausschließlich das bereits berechnete vollständige Referenzspektrum. **Keine neue dichte Spektralrechnung und keine neue Arnoldi-Rechnung waren nötig.** Alle Eigenpaare werden gegen den gespeicherten vollständigen Datensatz abgeglichen. `plan.json` hält Auswahl, Toleranzen, Unterraumregel, Störungen, Darstellungsboden und Ressourcengrenzen vor den neuen Dynamiktests fest.

Vor Rechenbeginn wurden Mounts, freie Bytes und Inodes geprüft. Die Systempartition hatte nur rund263MiB frei, der private Datenmount rund1,5TiB und mehr als98Millionen freie Inodes. Der **gesamte Task36-Serverordner** liegt deshalb unter `/data/claus/private/SymmetricMorpho/36_Spatial_Structure_of_Morphogenetic_Eigenmodes`; der Projektpfad `/home/claus/projects/SymmetricMorpho/36_Spatial_Structure_of_Morphogenetic_Eigenmodes` ist ein Verzeichnis-Symlink. Sicherheitsreserve5GiB und5000 Inodes; Speicherschätzung128MiB, harte Ausgabekontrolle512MiB, geschätzter RAM-Bedarf2GiB. Es werden keine dichten neuen Trajektorienarchive geschrieben. Umgebung und tatsächliche Datenpfade stehen in `environment.json` / `resource_audit.json`. CPU mit zwei Threads, eigene bestehende Task35-Umgebung, persistente tmux-Sitzungen. Die lokale Kopie enthält reguläre Dateien.

## 2. Vollständigkeit und Interpretation der Eigenpaare

**epistemic_status: observation**

Primär: **11/11** Eigenwerte mit |λ|≥0,98. Sekundär: **45/45** Eigenwerte mit |λ|>ρ(W)={fmt(s['W_rho'])}; vollständige Abdeckung auch dieses Sets, überprüft anhand des gespeicherten dichten Spektrums. Die45 algebraischen Paare entsprechen35 reellen Moden/Paaren. Größter normalisierter Eigenpaarrest **{fmt(s['maximum_eigenpair_residual'])}**, Ziel≤10⁻⁹. Maximaler Abstand zum eindeutig zugeordneten dichten Eigenwert **{fmt(s['maximum_dense_match_error'])}**, Matchingtoleranz10⁻⁸. Der dichte Datensatz dient nur als Referenz.

Jeder rechte Eigenvektor ist auf globales komplexes L2=1 normiert. Die erste Komponente maximalen Betrags im flachen Array wird reell positiv gedreht; exakte Gleichstände werden über den kleinsten Index gebrochen. Für konjugierte Paare wird die gleiche räumliche Hülle nur einmal interpretiert; Tabellen bewahren dennoch beide algebraischen Mitglieder. Unterschiedliche rechte Eigenvektoren werden nicht als orthogonale Basis behandelt.

τ=−1/ln|λ| ist die lineare Abklingzeit in Updates. Ein positiver reeller Eigenwert oszilliert nicht; negative reelle Werte würden alternieren. Bei komplexem Argument gilt die vorhergesagte Periode T=2π/|argλ|. Hier sind alle sieben primären reellen Eigenwerte positiv; die beiden komplexen Paare beschreiben gedämpfte Unterraumrotation.

| Einheit / algebraische IDs | λ des Repräsentanten | Betrag | τ [Updates] | T [Updates] | N_eff | d50/d90/d95 [Gitterabstände] |
|---|---|---|---|---|---|---|
{chr(10).join(kinematics)}

![Spektrale Auswahl](01_spectrum_selection.png)

## 3. Zellenergie, räumliche Konzentration und Lage zum F

**epistemic_status: observation**

Für v_i∈C¹⁶ gilt e_i=Σa|v_ia|², Σi e_i=1. √e_i ist die Amplitude. Bei komplexen Moden ist dies eine phaseninvariante Hülle, kein einzelner reeller Schnappschuss. IPR=Σi e_i², N_eff=1/IPR im Bereich1…576. N_eff zählt eine **effektive Beteiligung**, nicht exakt von null verschiedene Zellen. Kleine Fernanteile bleiben möglich.

Abstand ist das Minimum der periodischen Manhattan-Distanzen zur festen20-Zell-F-Zielmaske. d=0:20 schwarze Zellen; d=1:39 angrenzende weiße Zellen; d>1:517 übrige weiße Zellen. Die Basisanteile bei gleichförmiger Energie sind3,4722%,6,7708%,89,7569%. Enrichment bedeutet Energieanteil geteilt durch diesen Größenanteil, keine statistische Signifikanz.

| Einheit | Energie schwarz [%] | angrenzend weiß [%] | übriges Weiß [%] | Enrichment schwarz | Enrichment angrenzend | Enrichment übriges Weiß | energiegewichteter mittlerer Abstand |
|---|---|---|---|---|---|---|---|
{chr(10).join(regions)}

| Einheit | bis d=0 [%] | bis1 [%] | bis2 [%] | bis3 [%] | bis4 [%] | bis6 [%] | bis8 [%] |
|---|---|---|---|---|---|---|---|
{chr(10).join(cumulative)}

**Versetzte Moden werden nicht verschwiegen:** {displaced['unit']} ({displaced['mode']}) besitzt nur {pct(displaced['within_d4'])}% innerhalb d≤4 und einen energiegewichteten mittleren Abstand von {fmt(displaced['mean_distance'])}. Sein Energiepeak liegt bei(u,v)=({pu},{pv}), F-Abstand {int(data['distance_F'][peak])}. Kleine Beteiligungszahl bedeutet hier also lokale Konzentration in einem weißen Gewebebereich, nicht automatisch Unterstützung auf dem schwarzen Buchstaben oder dessen direkter Nachbarschaft. Zum Vergleich umfasst d≤4 schon {int((data['distance_F']<=4).sum())}/576 Zellen; ein geringer Überschuss über diese Größenbasis ist kein starker F-Nähenachweis.

![Alle langsamen Hüllen, pro Mode normalisiert](02_slow_modes_normalized.png)

![Gemeinsame absolute logarithmische Skala](03_slow_modes_absolute_log.png)

Die lineare Montage zeigt e_i/max(e) pro Mode; die logarithmische Montage zeigt log10(e_i) mit gemeinsamem Darstellungsboden10⁻¹² und gemeinsamem oberen Wert1. Der Boden verändert keine Rohwerte, IPR, Energiesummen oder Quantile. Rot=F-Kontur, Grün=ursprünglicher Seedbezug; u nach rechts, v nach oben, reiner Darstellungsroll um12 Zellen. Das Modell erhält dabei keinen Seed oder äußeren Antrieb.

`spatial_profiles.tsv` enthält **Schalenmasse und mittlere Energie je Zelle getrennt** und die wechselnden Schalen-Zellzahlen. Ein großer Schalenanteil allein kann aus einer großen Schale entstehen. Die Kartengeometrie bleibt anisotrop; Schalenmittel behaupten keine Radialsymmetrie. Auf dem24×24-Torus lässt sich kein unendlicher gebundener Zustand oder asymptotisches Abklinggesetz etablieren.

### Hintergrund und stationäre F−W-Abweichung

Die dominante uniforme W-Mode und die langsamste nichtuniforme W-Fouriermode besitzen als **komplexe Hüllen** e_i=1/576 und N_eff=576. Eine einzelne stehende reelle Quadratur könnte räumlich moduliert sein; das wäre kein Beleg einer lokalisierten Eigenmode. Es wird ausdrücklich die volle komplexe Hülle verglichen.

Die normierte stationäre Abweichung F−W besitzt N_eff={fmt(s['stationary_FW']['N_eff'])}; sie ist eine endliche Zustandsdifferenz und kein Eigenvektor. Die zusätzliche Task34-Referenz ist das vollständige float64-Paar0 bei10000. Maximale Differenz ihrer normierten Zellenergie zur Task35-F−W-Referenz: {fmt(s['stationary_reference_max_energy_difference'])}. Die räumlichen Pearson-Korrelationen, Bhattacharyya-Überlappungen Σ√(e_mode e_stat) und Energieintersektionen Σmin(e_mode,e_stat) stehen für alle45 Mitglieder in `modes.tsv`. Sie sind deskriptiv und beweisen keinen kausalen Zusammenhang zwischen stationärer Form und langsamer Mode.

![Lokalisierung, Referenzen und Profile](04_localization_summary.png)

## 4. Interne Struktur und Readoutkopplung

**epistemic_status: observation**

Mit ursprünglichem Readout w und u=w/||w|| gilt r_i=uᵀv_i, q_i=v_i−u r_i. Auch bei komplexem v ist u hier reell. Geprüft wird Σ|r_i|²+Σ||q_i||²=1. Die Logitänderung lautet wᵀv_i; eine nichtnull Änderung ist kein Binärpixelwechsel. `max_logit_to_margin_ratio_per_unit_L2` vergleicht die Einheitsvektor-Sensitivität mit den ursprünglichen korrekten lokalen Readoutmargen; dies wird **nicht als nichtlinearer Ausfallschwellenwert** interpretiert.

Pro Kanal werden Energieanteile gespeichert. C=Σi v_i v_iᴴ ist eine16×16-Hermitesche Matrix mit Spur1; Entropierang exp(−Σp ln p) und Partizipationsrang1/Σp² beschreiben die Verteilung ihrer Eigenwerte. Interne Kanäle erhalten keine biologische Identität.

| Einheit | parallel [%] | orthogonal [%] | interner Entropierang | interner Partizipationsrang | räumliches Pearson zu F−W | Bhattacharyya-Überlappung |
|---|---|---|---|---|---|---|
{chr(10).join(coupling)}

Die drei langsamsten Einheiten werden mit identischen absoluten Amplitudenskalen für Gesamt-, parallele und orthogonale Zellamplitude gezeigt. Bei komplexen Vektoren ist das signierte reale Logitbild eine ausdrücklich phasenfixierte Quadratur. Der vollständige Kopplungsatlas am Ende zeigt **alle35 reellen Einheiten**, also alle45 algebraischen Eigenpaare, nicht nur die optisch attraktivsten.

![Drei langsamste Einheiten](05_three_slowest_details.png)

Für die primären reellen Moden zeigt die folgende Tabelle den energiegewichteten mittleren signierten Kosinus lokaler16D-Vektoren zur lokalen Richtungsreferenz der Zelle mit maximaler Modeenergie. +1 bedeutet parallel, −1 antiparallel, Werte dazwischen heterogene Richtungen. Diese lokale Richtungsdiagnose ist keine Orthogonalitätsannahme zwischen verschiedenen rechten Eigenvektoren. Insbesondere besitzen schwarze Zellen hier oft sehr wenig Gesamtenergie; ihre normierte Richtungsstatistik wird nicht als große Wirkung ausgegeben. Für komplexe Moden verwenden die Hauptabbildung und Tabellen den phaseninvarianten quadrierten Hermiteschen Kosinus.

| reelle Einheit | schwarzer Bereich | angrenzendes Weiß | übriges Weiß |
|---|---|---|---|
{chr(10).join(alignment)}

![Interne Struktur](06_internal_structure.png)

![Komplexe Quadraturen](07_complex_quadratures.png)

## 5. Konjugierte Paare und nahe Eigenwertcluster

**epistemic_status: observation**

Jedes konjugierte Paar ist **ein reeller zweidimensionaler invarianter Unterraum**, keine zwei unabhängigen reellen Mechanismen. Zusätzlich zur komplexen Hülle werden aus einer SVD-orthonormalen reellen Basis Q die Zellbeiträge der Projektordiagonale berechnet und durch den Rang geteilt: Σa,basis Q_ia²/rank. Diese Karte summiert sich auf1 und ist unabhängig von der Wahl der orthonormalen Basis. Sie muss bei nichtorthogonalen Real-/Imaginärteilen nicht mit der komplexen Einzelvektorhülle übereinstimmen.

Vorab bestimmte Nähe-Regel: Eigenwertabstand≤10⁻⁴, danach Abschluss unter Konjugation. Numerische Matching-/Residuenfehler sind viel kleiner; die nahen Werte werden nicht als exakt degeneriert behauptet. Die zusätzliche Clusterkarte verhindert eine Interpretation einer beliebigen nichtorthogonalen Basis als eindeutige räumliche Struktur.

{cluster_text}

`subspaces.tsv` enthält für sämtliche35 Einheiten die separate Projektor-Lokalisierung und den Vergleich mit der unabhängig initialisierten Task35-Arnoldi64-Rechnung. `clusters.json` enthält zusätzliche nahe Gruppen. Hauptwinkel sind numerische Robustheitsdiagnostik, keine biologische oder statistische Konfidenzangabe.

![Unterraumkarten](10_invariant_subspaces.png)

## 6. Minimale dynamische Demonstration

**epistemic_status: observation**

Ausgewählt sind die drei langsamsten verschiedenen Einheiten U00, U01 und das komplexe Paar U02. Pro Einheit werden die reelle Phase0-Richtung auf **globales Komponenten-RMS=1** normiert und die Amplituden10⁻⁷/10⁻⁵ verwendet, insgesamt sechs Störungen. Die beiden positiven dominanten Task35-Läufe werden wiederverwendet: volle gespeicherte Zustände0…128; fehlende Zwischenzustände129…512 werden aus dem archivierten Zustand128 mit derselben ungetriebenen Regel fortgesetzt. Die Checkpoints256/512 werden unabhängig gegen die ursprünglichen Task35-Archive kontrolliert. Vier weitere Proben betreffen ausschließlich die beiden übrigen Einheiten. Dies ist keine erneute vollständige Task35-Testbatterie.

Gespeichert sind513 Zeitpunkte mit vollständigen Norm-/Fehler-/Masken-/ReLU-Messungen und nur neun ausgewählte räumliche Zustände0,1,4,16,32,64,128,256,512. Das lineare Feld wird exakt mit dem verifizierten sparse J fortgeschrieben, beginnend bei der tatsächlich dargestellten Anfangsdifferenz. Ein ungestörter Rootlauf bildet die gepaarte Referenz. Relative Fehler werden nur oberhalb max(10⁻¹³,100×maximalem Kontroll-Drift-RMS) ausgewertet.

| Einheit | Amplitude RMS | Herkunft | mittlerer Vektorfehler t1…32 | maximaler Vektorfehler bis512 | max. ReLU-Wechsel | max. Maskenfehler | Endabstand zum selben Root, RMS |
|---|---|---|---|---|---|---|---|
{chr(10).join(dynamic)}

Die Fehler sind ||δH_nl,gepaart−δH_lin||/||δH_lin||, nicht nur ein Vergleich skalarer Normkurven. Größter Fehler über alle sechs Fälle: {fmt(max_relative)}; für10⁻⁷ höchstens {fmt(max_small)}. Alle vollständigen576-Pixel-Masken bleiben korrekt, kein ReLU-Schaltwechsel tritt auf. Die vorab erlaubte Zusatzamplitude10⁻⁸ wurde nicht benötigt ({len(s['conditional_lower_amplitude_runs'])} Zusatzfälle). Nicht benötigte Varianten werden nicht nachträglich ausgeführt.

![Lineare und nichtlineare Dynamik](08_minimal_dynamics.png)

### Komplexe Phase ohne Orthogonalitätsannahme

Für v=Re(v)+i Im(v), λ=a+ib und B=[Re(v),Im(v)] lautet die reelle Koordinatenabbildung A=[[a,b],[−b,a]]. Es werden eine validierte Pseudoinverse B⁺ und eine Unterraumanpassung c=B⁺δH verwendet; B⁺B≈I und JB≈BA werden geprüft. Das ist **keine unabhängige Modenamplitudenzerlegung** eines beliebigen Felds durch einfache Skalarprodukte mit rechten Eigenvektoren. Anpassungsrest, Basis-Kondition und volle Vektorabweichung werden getrennt gespeichert.

Die U02-Phase wird als unwrap(atan2(−c₂,c₁)) gemessen. Vorhergesagte Periode **{fmt(period)} Updates**, Beobachtung512 Updates, also weniger als eine volle Periode. Für die kleine Amplitude beträgt die Phasenzunahme {fmt(phase[0]['observed_phase_advance_rad'])}rad gegenüber linear {fmt(phase[0]['predicted_phase_advance_rad'])}rad; maximaler gültiger Phasenfehler {fmt(phase[0]['maximum_phase_error_valid_rad'])}rad. Die Drehung gehört zur komplexen Zustandsmode; **der Orientierungswinkel θ bleibt0**.

![Dynamische Phase](09_complex_dynamical_phase.png)

## 7. Vollständiger Atlas, Audit und Grenzen

Alle weiteren Einheiten einschließlich versetzter oder schwächer F-naher Moden werden berichtet. Sekundäres Set: N_eff={fmt(s['secondary_Neff_range'][0])}…{fmt(s['secondary_Neff_range'][1])}; paralleler Energieanteil {pct(s['secondary_parallel_range'][0])}…{pct(s['secondary_parallel_range'][1])}%. Das sind Bereiche einer fest ausgewählten endlichen Eigenmodenmenge, keine unabhängigen Organismenstichproben; es werden keine künstlichen p-Werte oder Zell-Replikate erzeugt.

{appendices}

**epistemic_status: observation**

Unabhängige Prüfung bestanden={v['passed']}: Quellen und Originalmodell, vollständige Auswahl gegen das gespeicherte dichte Spektrum, Eigenpaarreste, Normierung, Konjugate, Projektionsidentität, BFS-Abstände und Regionszahlen, neu berechnete IPR/N_eff und Profile, Unterraumprojektoren, Kontrollläufe und gespeicherte Zustände. Prüfergebnis und Toleranzen stehen in `verification.json`. Frühere Tasks20…35: **{v['source_manifests_unchanged_entries']} unveränderte Manifest-Dateieinträge**. Die vollständige Lieferliste erhält `manifest.sha256`; SVG-Versionen der zehn Hauptabbildungen ergänzen PNG, sieben zusätzliche Atlasseiten zeigen sämtliche Kopplungskarten.

Beim ersten Start der Dynamikaufbereitung war eine technische Prüfung zu streng: Aus der Differenz nahezu gleicher Zustände wurde bei Amplitude10⁻⁷ die Einheitsrichtung zurückgerechnet, wodurch Rundung einen relativen Unterschied von1,1761·10⁻⁹ statt der gesetzten1·10⁻⁹ erzeugte. Die eigentlichen Anfangsarrays waren **bitidentisch**, der direkte Vergleich der erzeugenden Richtungen liegt bei1,68·10⁻¹⁶. Die Prüfung wurde deshalb auf die erzeugenden Richtungen und den schon vorgesehenen absoluten Zustandsvergleich umgestellt. Vor dem Abbruch hatte keine neue Dynamik begonnen; es wurde kein wissenschaftlicher Lauf verworfen oder ersetzt. Ursprünglicher Code, Log und Fehlerdatei sowie `DYNAMICS_RESUME.json` bleiben erhalten. Die ursprünglichen Planungsschwellen bleiben dokumentiert; die Bedeutung der Richtungsprüfung wird präzisiert, nicht eine wissenschaftliche Erfolgsschwelle aufgeweicht.

**epistemic_status: inference / uncertainty**

Die langsamen F-Moden sind auf diesem endlichen Gitter stark räumlich konzentriert und überwiegend readout-orthogonal. Ihre F-Nähe ist verschieden und liegt oft in weißen Zellen; der eigenwertbasierte Abstand zum W-Spektrum erklärt allein weder den Ort noch die biologische Funktion. Der Vergleich mit F−W ist ein Vergleich verschiedener Objekte: stationäre endliche Zustandsdifferenz gegen infinitesimale rechte Eigenrichtung. Eine phaseninvariante Hülle ist kein stehendes reelles Momentbild. Der24×24-Torus, vorgegebene Orientierung und geprüfte kleine Störungen begrenzen die Aussage; keine Behauptung über unendliche gebundene Zustände, asymptotische Abklinggesetze, Kritikalität oder universelle Mechanismen.

**epistemic_status: speculation**

Die konzentrierten, überwiegend verborgenen langsamen Richtungen können als Ansatzpunkte einer mechanistischen Beschreibung des trainierten Fixpunkts dienen. Ob sie funktional notwendig sind oder eine biologische Rolle besitzen, wurde nicht getestet und wird hier nicht behauptet.

## 8. Paper-ready results paragraph (English)

{english}

Reproduktion, Dateiachsen und Ressourcen siehe `README.md`. Vollständig lokal/Dropbox und im privaten Server-Datenpfad bereitgestellt. Abschluss nach Task36; keine automatische Task37, keine weiteren offenen Explorationen. Die nächste Phase bleibt die gesondert zu beauftragende Paperkonzeption.
'''
  (ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
  (ROOT/'README.md').write_text((ROOT/'README_TEMPLATE.md').read_text(encoding='utf-8'),encoding='utf-8')


if __name__=='__main__':
  main()
