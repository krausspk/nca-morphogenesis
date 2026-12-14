# -*- coding: utf-8 -*-
"""Scientific report with explicit observational, inferential and speculative status."""
import csv
import json
import re
import numpy as np
from prepare import ROOT,EXPECTED

def load(name):
  return json.loads((ROOT/name).read_text(encoding='utf-8'))

def rows(name):
  with (ROOT/name).open(encoding='utf-8') as f:
    return list(csv.DictReader(f,delimiter='\t'))

def readable_prose(value):
  """Restore spaces in prose while preserving inline code and file paths."""
  parts = re.split(r'(`[^`]*`)',value)
  for i in range(0,len(parts),2):
    part = parts[i]
    part = re.sub(r'\b(alle|der|die|den|diese|neuen|ausgewählten|kleinste|größere|richtige|über|unter|mit|bis|bei|von|enthält|vollständige|frühen|späten|Original|Realisierung|IDs|Tasks|Update|Logit)(?=\d)',r'\1 ',part)
    part = re.sub(r'(?<=[,;])(?=[A-Za-zÄÖÜäöü])',' ',part)
    part = re.sub(r'(?<=\d)(?=(?:Komponenten|Paare|Zellen|GiB|s)\b)',' ',part)
    part = part.replace('an(0,+1)','an (0,+1)').replace('um+2','um +2')
    part = part.replace('Effekt≥','Effekt ≥').replace('etwa4','etwa 4').replace('nicht2','nicht 2')
    parts[i] = part
  return ''.join(parts)


def main():
  result=load('summary.json');run=load('run.json');plan=load('plan.json');verification=load('verification.json');audit=load('audit.json')
  z=np.load(ROOT/'summaries.npz');s={k:z[k] for k in z.files};t=s['t'];maps=np.load(ROOT/'influence_maps.npz');Dlate=maps['late_D'][-1]
  front=rows('arrival_front_summary.tsv');tests=rows('anisotropy_tests.tsv');organisms=rows('organism_results.tsv');prec=rows('late_precision_residuals.tsv')
  source_count=sum(r['entries'] for r in load('source_manifest_audit.json')['tasks20_through32'])
  j1=int(np.flatnonzero(t==1)[0]);directions=np.linalg.norm(s['first_neighbor_vectors'],axis=-1);direction_logit=s['ray_delta_logit'][j1,:,:,0]
  confirmation=[int(r['SEED_confirmation']) for r in organisms if int(r['SEED_confirmation'])>=0]
  p64cases=verification['precision_arrival_cases'];no_seed64=[r for r in prec if r['branch']=='NO_SEED']
  text=f'''# Task33 — Hintergrund ohne Seed und Ausbreitung der Seedwirkung

## Kernergebnis

**epistemic_status: observation**

Ohne Seed entstehen in **keinem der64 Hintergründe** bis t=10.000 schwarze Pixel. Der anfangs intern stark aktive Hintergrund entwickelt sich zu einem nahezu räumlich homogenen weißen Zustand. Mit dem einmaligen Originalmarker bilden dagegen **64/64 gepaarte Kopien** das vollständige F. Der erste schwarze Pixel erscheint immer bei **t=2 an(0,+1)**; die erste vollständig richtige576-Pixel-F-Maske bei **t=26…29**.

Der verborgene Einfluss ist schon bei **t=1 richtungsabhängig**, also bevor eine binäre Änderung sichtbar ist. Er bleibt an allen geprüften Zeiten **exakt null außerhalb des periodischen Manhattan-Kausalkegels d_T≤t**. Im späten float32-Zustand liegen576/576 Zellen über D≥10⁻⁶,395 über D≥10⁻³ und175 über D≥0,1. **375 Zellen bleiben in beiden Zweigen weiß und besitzen trotzdem einen verborgenen Effekt≥10⁻³.**

**epistemic_status: inference**

Der Seed reorganisiert ein ohnehin intern relaxierendes Gewebe; er wird hier nicht erst in einen bereits fertigen ruhenden Hintergrund eingeführt. Verborgener Einfluss, linearer Logit-Effekt und sichtbare Schwellenüberschreitung sind verschiedene Vorgänge. Die Asymmetrie ist früh im festen Orientierungsrahmen vorhanden und entsteht nicht erst mit dem sichtbaren F. Daraus folgen weder spontane Symmetriebrechung noch ein Shannon-Informationsmaß oder ein mathematischer Attraktorbeweis.

## 1. Modell, Kohorte und exakte Paarung

**epistemic_status: observation**

Originales Task20-F-R1, `SteerableNCA('B')`, ausgewähltes Update2500. Checkpoint-SHA-256:

`{EXPECTED}`

Unveränderte Architektur und Regeln: 24×24-Torus,16 Komponenten je Zelle, vier kardinale Nachbarn,64D-Perzeption mit orientierungsrelativen Gradienten, konstantes θ=0°, linearer Logit-Readout. Ein Update ist genau ein Original-`model.step`; keine stochastischen Masken, keine Gewichtsänderung, kein Training und keine zusätzliche räumliche Vorgabe.

64 neue unabhängige Datenseeds **330000…330063**, je ein eigener `torch.Generator(cpu)`. Die unveränderte Funktion `initial(1,'cpu','fixed',rng,seeded=False)` erzeugt genau einen Hintergrund mit σ=0,05 und die ursprünglich gesampelte Seedposition. Dieser Hintergrund wird kopiert. Nur in `SEED` werden an dieser Position die ersten vier Komponenten um+2 erhöht. Die rekonstruierte Startbelegung stimmt bitweise mit dem Originalaufruf `seeded=True` überein. Alle übrigen Komponenten sind in beiden Zweigen bitgleich; die tatsächliche anfängliche Zell-L2-Differenz beträgt etwa4, nicht2.

Beide Zweige werden einmal identisch in Seedkoordinaten verschoben. Im ungesäten Zweig ist dieser Ursprung nur ein Referenzort zur Auswertung und kein Signal. Die Translation und die Original-Zielmaske wurden geprüft:20 schwarze,556 weiße Zellen; die Seedzelle selbst ist im fertigen F weiß. Ein Originalschritt vor/nach Translation sowie ein wiederholter identischer erster Schritt stimmen bitweise überein. Absolute Positionen, Hintergrund- und Seed-Hashes stehen in `organisms.json`; beide Startgitter sind archiviert.

GPU1 war bei der Ressourcenprüfung mit97% ausgelastet. Der vollständige Task33-Lauf wurde daher auf dem Research-PC mit **zwei CPU-Threads, float32 und deterministischen PyTorch-Algorithmen** ausgeführt. Beide Zweige haben identische numerische Bedingungen. Die CPU-Zufallsfolge ist dokumentiert und wird nicht als bytegleiche CUDA-Kohorte früherer Aufgaben ausgegeben. Alle Vergleiche hier sind innerhalb der neuen64 Paare; keine erfolgsbasierte Auswahl oder Ersatzinitialisierung.

## 2. Zeitfenster und gespeicherte Größen

**epistemic_status: observation**

Alle inneren16D-Felder und tatsächlichen Logits beider Zweige sind für **t=0…128 lückenlos** gespeichert. Dazu kommen vollständige Zwischen-/Spätzustände bei160,192,256,384,512,768,1024,1536,2048,3072,4096,6144,8192,9999 und10.000. Die optionale gesäte Langzeitarm wurde ebenfalls bis10.000 berechnet, ohne die frühe Speicherung einzuschränken.

Für **jeden** Schritt bis10.000 sind beide Binärmasken, die schwarzen Pixelanzahlen, der vollständige F-Maskenfehler des gesäten Zweigs sowie die jeweils ersten Schwellenübertritte gespeichert. Die übrigen Zusammenfassungen sind bis512 bei jedem Schritt und danach an den logarithmischen Checkpoints vorhanden. Späte Zwischenzustände wurden nicht fälschlich als dicht gespeicherte Vollfelder ausgegeben.

Einzelupdate-Normen am Zeitindex t≥1 bedeuten **h(t)−h(t−1)**. Der t=0-Eintrag ist ein undefinierter Platzhalter0 und wird nicht als Dynamikmessung interpretiert. Komponenten-RMS = Ganzgitter-L2/96; eine Zell-L2-Norm umfasst16 Komponenten. Logit-Einheiten werden getrennt davon berichtet. Kanalweise Mittel und Varianzen bleiben vollständig in den NPZ-Daten erhalten; `units.json` dokumentiert die Konventionen.

## 3. Autonomer Hintergrund: anfangs aktiv, später nahezu homogen weiß

**epistemic_status: observation**

Die folgende Tabelle zeigt Kohortenmittel, außer der letzten Spalte (kleinste Weiß-Marge über alle64 Gitter). V_h ist die räumliche Varianz nach Abzug des16D-Kanal-Mittelwerts. ||μ||₂ ist die Norm dieses Mittelwerts je Realisierung, anschließend über64 gemittelt.

| t | mittleres V_h | mittleres ||μ||₂ | Einzelupdate-Komponenten-RMS | kleinste Weiß-Marge |
|---:|---:|---:|---:|---:|
'''
  for time in [0,1,4,16,32,128,512,10000]:
    j=int(np.flatnonzero(t==time)[0]);step=f"{s['step_component_RMS'][j,0].mean():.6g}" if time else 'nicht definiert'
    text+=f"| {time} | {s['variance'][j,0].mean():.6g} | {np.linalg.norm(s['mu'][j,0],axis=-1).mean():.6g} | {step} | {s['white_margin_quantiles'][j,0,:,0].min():.6g} |\n"
  text+=f'''
Die schwache räumliche Anfangsvarianz wächst zunächst etwas, bevor sie abklingt. Gleichzeitig bewegt sich der räumliche Mittelwert stark: ||μ||₂ wächst von ungefähr0,0081 auf9,1673. Ein weißer Readout bedeutet somit keinen Nullzustand des inneren Gewebes. Die Nachbar-Kovarianzen zeigen vorübergehende räumliche Korrelation; es wird daraus keine Korrelationslänge abgeleitet. Normierte Korrelationen werden bei V_h<10⁻¹² als undefiniert gespeichert, damit Rundungsreste nicht durch eine winzige Varianz dividiert werden.

Spät liegt V_h zwischen **{result['NO_SEED_final_spatial_variance_range'][0]:.6g} und {result['NO_SEED_final_spatial_variance_range'][1]:.6g}**. Alle ungesäten Einzelschritt-RMS am Ende sind0. Die gespeicherten ungesäten Vollgitter bei512 und10.000 sind bitgleich. Innerhalb der float32-Arithmetik ist das ein klarer numerischer Stillstand; es ist kein Beweis für die exakte reellwertige NCA-Abbildung.

Die64 ungesäten Endfelder sind **nicht byteidentisch**:64 verschiedene Bitmuster bleiben erhalten. Ihre paarweisen Ganzgitter-Komponenten-RMS-Abstände betragen aber nur {result['NO_SEED_endpoint_pair_RMS_range'][0]:.6g}…{result['NO_SEED_endpoint_pair_RMS_range'][1]:.6g}. Das entspricht nahezu demselben makroskopischen weißen Zustand mit winzigen numerischen Unterschieden, nicht nachgewiesenen verschiedenen morphologischen Endmustern.

Schwarze ungesäte Zellen: **0**; betroffene Realisierungen: **0/64**; schwarze Episoden: **0**. Der Episodenkatalog enthält deshalb nur seine Spaltenüberschrift. Ein fehlender erster Black-Pixel-Zeitpunkt wird als−1, also bis10.000 nicht beobachtet, codiert. Es werden weder unendliche Ereignisfreiheit noch eine exakt verschwindende zukünftige Ausfallwahrscheinlichkeit behauptet.

![Autonome Hintergrunddynamik](01_background_dynamics.png)

Die Karten zeigen die **vorab bestimmte Realisierung0** zu allen geforderten Zeitpunkten. Kanal0 ist eine direkte Komponente, das räumliche RMS verwendet alle16 Komponenten, und der Readout ist der tatsächliche Logit. Es wird keine PCA an gemischten gesäten/ungesäten Daten angepasst. Alle Karten einer Zeile besitzen gemeinsame Farbgrenzen.

![Hintergrundkarten](02_background_maps.png)

## 4. Endliche kausale Antwort auf den Marker

**epistemic_status: observation**

Δh=h_SEED−h_NO_SEED, D_i=||Δh_i||₂. Δl=w·Δh wird aus den gespeicherten float32-Zuständen in float64 berechnet; der Bias fällt heraus. Die tatsächlichen beiden float32-Logits und Binärzustände sind separat archiviert. Ihre Differenz stimmt bis auf Rundung mit w·Δh überein; größte überprüfte Abweichung **{verification['readout_identity_max_abs']:.4g}**, unter der vorab angesetzten Toleranz10⁻⁵.

Der Ganzgitter-L2-Effekt wächst im Mittel von4 bei t=0 auf **{s['paired_whole_L2'][-1].mean():.6f}** bei10.000; Komponenten-RMS={s['paired_component_RMS'][-1].mean():.6f}. Diese Norm fasst räumliche Ausbreitung und Verstärkung zusammen. Sie ist weder eine erhaltene Energie noch eine Menge übertragener Bits.

Der Anteil readout-orthogonaler **quadratischer** Normenergie wird als1−Σ_i(Δl_i)²/(||w||²Σ_i||Δh_i||²) berechnet. Bei Nullenergie wäre er undefiniert; dieser Fall tritt in der realen Paarkohorte nicht ein. Der Anteil beträgt anfangs **{100*s['orthogonal_energy_fraction'][0].mean():.3f}%**, spät **{100*s['orthogonal_energy_fraction'][-1].mean():.3f}%**. Ein erheblicher Teil der verborgenen Seedantwort ist damit nicht direkt als linearer Readout ablesbar; daraus folgt keine informations- oder funktionstheoretische Bewertung dieser Komponenten.

![Karten der Seedantwort](03_seed_influence_maps.png)

Bei t=10.000 ergibt sich, in **jedem** der64 Paare:

| Schwelle für Zell-L2 D | Zahl betroffener Zellen |
|---:|---:|
| ≥10⁻⁶ |576|
| ≥10⁻³ |395|
| ≥0,1 |175|

Der kleinste späte Zell-L2-Effekt ist {Dlate.min():.6g}, der größte {Dlate.max():.6g}. Die sehr schwache Fernwirkung ist hinsichtlich numerischer Präzision vorsichtig zu behandeln. Bei der substanzielleren Schwelle10⁻³ sind181 Zellen praktisch schwächer betroffen als die gewählte Schwelle. „Das gesamte Gewebe verändert“ ist somit eine **schwellenabhängige** Aussage, kein Widerspruch zur räumlich begrenzten sichtbaren Figur.

375 Zellen haben D≥10⁻³ und sind **in beiden Zweigen weiß**. Zusammen mit den20 schwarzen F-Zellen ergeben sie die395 entsprechend betroffenen Zellen. Auch ein großer Logit-Effekt muss keine neue schwarze Zelle erzeugen: Ein zuvor stark negativer Logit kann sich erheblich ändern und weiterhin unter0 bleiben. Alle556 weißen Zielzellen gehören zur vollständigen F-Morphologie, nicht zu einem wissenschaftlich ausgeschlossenen Außenraum.

![Normwirkung, Readout und sichtbare Antwort](06_hidden_effect_and_visibility.png)

## 5. Kausalkegel, operative Fronten und Torus

**epistemic_status: observation**

Die periodische Manhattan-Distanz ist d_T=min(r,24−r)+min(c,24−c) in kanonischen Koordinaten. Pro synchronem Originalupdate kann eine Zelländerung höchstens einen kardinalen Nachbarschritt weiterwirken. Über alle64 Paare und alle noch nicht trivialen Kegelschnitte t=0…23 sind **Δh und Δl außerhalb d_T≤t exakt null**. Es gibt keine Ausnahme, die als Signal interpretiert werden müsste. Die vier float64-Präzisionsrekonstruktionen erfüllen denselben exakten Nulltest.

Die kinematische Obergrenze ist ein Gitter-Manhattan-Schritt pro Update. Sie ist von einer messbaren oder appreciablen Ankunft zu unterscheiden. Vorab festgelegte absolute Schwellen:10⁻⁶,10⁻³,0,1, getrennt in Zell-L2- und Logit-Einheiten. Alle Zell-Erstübertritte werden bei jedem Update bis10.000 erfasst. Zusätzlich sind bitweise erste Nichtnull-Differenz und erster Binärmismatch gespeichert; diese Größen werden nicht gleichgesetzt.

Als Schalenfront gilt der erste Zeitpunkt, an dem mindestens ceil(Schalengröße/2) Zellen dieser Distanz ihre Schwelle irgendwann erreicht haben. Tabellen berichten auch den Anteil der64 Paare, die diese Schalenbedingung erreichen; ein Median **unter erreichten Fällen** wird nicht als Median sämtlicher, teils nicht erreichter Fälle ausgegeben. −1 bedeutet im Beobachtungsfenster nicht erreicht, nicht Unmöglichkeit.

Folgende Werte sind bedingte Median-Frontzeiten, in Klammern Zahl erreichender Paare von64:

| d_T | η=10⁻⁶ | η=10⁻³ | η=0,1 | kausal frühestens |
|---:|---:|---:|---:|---:|
'''
  for d in [1,2,4,8,11,12,16,24]:
    vals=[]
    for eta in [1e-6,1e-3,.1]:
      row=next(r for r in front if r['family']=='hidden' and int(r['distance'])==d and float(r['threshold'])==eta)
      vals.append((row['median_time_if_reached'] or 'nicht erreicht')+f" ({row['reached_count']}/64)")
    text+=f'| {d} | '+' | '.join(vals)+f' | {d} |\n'
  text+='''
Eine große Schwelle kann eine fernere Schale gar nicht in mindestens der Hälfte ihrer Zellen erreichen, obwohl ein kleiner Effekt angekommen ist. Die Ankunftszeiten hängen deshalb stark von der Schwelle ab. Ein einzelner konstanter Frontspeed wird nicht angepasst. Die radialen NPZ/TSV-Daten enthalten je Realisierung Schalenmittel, Median und90%-Quantil sowie die Streuung der64 Realisierungen, ohne einzelne Zellen als unabhängige Stichproben zu zählen.

Auf dem24×24-Torus liegen kardinale Antipoden bei Abstand12; ab t=12 können gegenüberliegende Wege zusammenwirken. Der maximale periodische Manhattan-Abstand ist24; danach ist der reine Kausalkegeltest überall erfüllt. Auch eine Auswertung bei d≤11 kann zu **späten Zeiten≥12** bereits durch Umlaufwege beeinflusst sein. Die späten radialen Frontwerte sind daher keine Messung einer unendlich ausgedehnten Ebene.

![Radiale Effekte und schwellenabhängige Fronten](04_radial_and_arrival_fronts.png)

## 6. Richtungsasymmetrie vor Sichtbarkeit und F-Geometrie

**epistemic_status: observation**

Schon am ersten Nachbarupdate bei t=1 ist die Antwort asymmetrisch. Zu diesem Zeitpunkt ist in keinem Zweig ein schwarzer Pixel vorhanden. Die festen vier Richtungen beziehen sich auf u rechts und v oben:

| Richtung | mittleres D bei t=1,d=1 | mittlere ΔLogit bei t=1,d=1 |
|---|---:|---:|
'''
  for j,label in enumerate(['+u (rechts)','−u (links)','+v (oben)','−v (unten)']):
    text+=f"| {label} | {directions[:,j].mean():.6f} | {direction_logit[:,j].mean():.6f} |\n"
  text+='''
Die größte anfängliche verborgene Normantwort liegt links, nicht an der Position der später ersten schwarzen Zelle. Der anfängliche Logit-Effekt ist dagegen am größten oben. Damit ist direkt sichtbar, warum die Norm des16D-Effekts und die schwarze Aktivierung verschiedene räumliche Prioritäten haben können.

Die drei vorab festgelegten gepaarten Tests bei t=1 vergleichen +u gegen−u, +v gegen−v und das horizontale gegen das vertikale Mittel. In allen64 Paaren hat jeder Kontrast dasselbe Vorzeichen. Die Unterschiede sind deutlich größer als die beobachteten numerischen Präzisionsfehler. Effektgrößen, Stichproben-SD, exakte zweiseitige Vorzeichentest-p-Werte und Holm-Korrektur für genau drei Tests sind vollständig archiviert:

| Kontrast | mittlere gepaarte D-Differenz | SD | Holm-p |
|---|---:|---:|---:|
'''
  for row in tests:
    text+=f"| {row['contrast']} | {float(row['mean_difference']):.6f} | {float(row['SD']):.6f} | {float(row['Holm_p']):.4g} |\n"
  text+=f'''
Die erste sichtbare Aktivierung liegt in allen64 Fällen bei **t=2, (u,v)=(0,+1)**, wie mit der Originalkonvention erwartet. Die vollständige F-Maske wird erstmals zwischen26 und29 Updates korrekt; die zusätzliche16-Schritt-Bestätigung endet zwischen{min(confirmation)} und{max(confirmation)}. Kein Organismus wurde ausgeschlossen oder ersetzt. Der direkte lineare Readout erhält währenddessen das asymmetrische F-Muster, während die gesamte verborgene Normkarte räumlich breiter ist. Der Kontrast ΔLogit auf den20 schwarzen Zielzellen gegenüber den556 weißen und die deskriptive D-Templatekorrelation werden zeitlich berichtet; aus einem einzelnen positiven Kontrast wird kein objektiver „Geburtszeitpunkt“ eines versteckten F postuliert.

![Richtungsvergleiche](05_directional_anisotropy.png)

**epistemic_status: inference**

Die frühe Asymmetrie ist nicht erst ein Nebenprodukt schon schwarz gewordener Pixel. Sie ist bereits in der dynamischen Antwort des fest orientierten und auf ein gerichtetes F trainierten Regelwerks vorhanden. θ=0° und die unterschiedlichen g_x/g_y-Gewichte stellen einen bevorzugten Bezugsrahmen bereit. Dieses Design demonstriert daher **keine spontane Symmetriebrechung eines rotations- oder spiegelungssymmetrischen Ausgangsmodells**. Die genaue Zerlegung in einzelne Perzeptionsgewichte oder interne Schaltkreise wurde hier nicht kausal ablatiert.

## 7. Präzision, numerische Stationarität und Grenzen

**epistemic_status: observation**

Vorab ausgewählte IDs0…3 wurden aus denselben float32-Startzuständen in float64 bis128 rekonstruiert. Größter Unterschied einer gespeicherten Komponente gegenüber float32: **{verification['float32_float64_dense_h_max_abs']:.5g}**. Deshalb ist die unterste Schwelle10⁻⁶ nicht vollständig robust: Je Validierungspaar unterscheiden sich bei dieser Schwelle zwischen68 und77 versteckte Zell-Ankunftszeiten, beim Logit zwischen67 und81; unter beidseitig erreichten Zellen sind Verschiebungen bis6 bzw.9 Updates vorhanden. Diese Schwelle wird als numerische Erkennungsoperation, nicht als präziser physikalischer Frontzeitpunkt ausgegeben.

Für die größeren **verborgenen** Schwellen10⁻³ und0,1 stimmen alle frühen Zell-Ankunftszeiten der vier Präzisionspaare überein. Für Logit10⁻³ weichen in einem Paar zwei Zellen um einen Schritt ab, für Logit0,1 keine. Der strikte Kausalkegel bleibt in32 und64Bit unverletzt. Alle Details einschließlich nicht bis128 erreichter Zellen stehen in `precision64_arrival_checks.tsv`; die vier Präzisionsfälle werden nicht als neue unabhängige64er-Stichprobe behandelt.

Die float32-ungesäten Endpunkte haben Residuum0. Eine unveränderte mathematische Ein-Schritt-Auswertung mit float64-Arithmetik auf denselben Werten ergibt jedoch ein Komponenten-RMS von **{min(float(r['D64_component_RMS']) for r in no_seed64):.5g}…{max(float(r['D64_component_RMS']) for r in no_seed64):.5g}**. Kleinstes Residuum, räumliche Homogenisierung und Konvergenz des Mittelwerts wurden getrennt gemessen. Die Endpunktunterschiede im Bereich einiger10⁻⁷ sind deshalb nicht als verschiedene physikalisch aufgelöste Hintergrundstrukturen auszulegen.

Die vorab festgelegte Voraussetzung für eine optionale homogene Diagnose war erfüllt: V_h<10⁻¹² und Schritt-Komponenten-RMS<10⁻⁷ bei allen64 ungesäten Endpunkten. Für den jeweiligen räumlichen Mittelzustand wurde der16×16-Jacobian der **uniformen Mode** berechnet, bei der alle Zellen denselben16D-Vektor gemeinsam ändern. Der größte Eigenwertbetrag liegt etwa bei0,955251; das float64-Ein-Schritt-Residuum dieser Mittelzustände liegt bei ungefähr1,6×10⁻⁷. Es wurde kein Root gesucht. Dieser Jacobian ist ausdrücklich weder ein Test aller räumlichen Wellenmoden noch der Fixed-neighbor-Jacobian aus Task32.

**epistemic_status: inference**

Beobachtet wird eine robuste numerische Relaxation in die Nähe eines homogenen weißen Kandidatenzustands, keine bewiesene Existenz oder globale Attraktion eines mathematischen Fixpunkts. Die begrenzte uniforme Spektraldiagnose ist damit vereinbar, ersetzt aber keinen räumlichen Stabilitätsnachweis. Im gesäten Arm ist die Figur spät erhalten und die interne Aktivität ebenfalls sehr klein; die Seedantwort bleibt als stationär wirkende **Differenz zweier verschiedener Endzustände** vorhanden. Es wird weder endlose weitere Ausbreitung noch ein unvergänglicher Einfluss behauptet.

## 8. Zusammenführung und Audit

**epistemic_status: inference**

Der Seed setzt eine endliche lokale Intervention in ein anfangs aktives weißes Gewebe. Das Regelwerk verstärkt und verbreitet diese Antwort in einem kausal begrenzten, früh anisotropen Prozess. Die Projektion auf den Readout macht daraus zunächst einen schwarzen Pixel oberhalb des Seeds und anschließend das vollständige F. Das verborgene Einflussfeld reicht weit in weiterhin weiße Zellen hinein. Ein numerisch schwacher Einfluss, ein appreciabler Zustandsunterschied und ein Binärmismatch dürfen deshalb nicht durch denselben „Front“-Begriff ersetzt werden.

**epistemic_status: speculation**

Eine Keim-/Nukleationsmetapher könnte den Kontrast zwischen beinahe homogenem Weiß und dem nach Markerzugabe erreichten F beschreiben. Energiebarrieren, globale Attraktorbasen, Transferentropie oder ein infinitesimales Green-Funktionsmodell wurden damit nicht rekonstruiert. Eine weitergehende mechanistische Interpretation müsste separat getestet werden; sie ist kein Ergebnis dieses Tasks.

**epistemic_status: observation**

Der einzige vollständige Primärlauf enthält64 Paare ohne fehlende oder ersetzte Realisierung, bis10.000 in beiden Armen. Die Laufzeit für Simulation, Verdichtung und vorgesehene Präzisionsdiagnostik betrug **{run['elapsed_seconds']:.3f}s** auf zwei CPU-Threads. Dichte frühe Vollfelder, logarithmische Zustände und Zusammenfassungen sind komprimiert archiviert; der gesamte Lieferumfang bleibt unter1GiB. `simulation_environment.json` und `analysis_environment.json` nennen die tatsächlichen Python-/Bibliotheksversionen der Simulation und der lokalen Auswertung. Die reine Auswertung wurde für effizientes einmaliges Laden komprimierter Arrays überarbeitet; keine Primärtrajektorie musste dafür neu gerechnet werden.

Die nach Plan ausdrücklich vorgesehene unabhängige Wiederholung aus den Seeds reproduziert alle64 Anfangspaare bitweise und die vollständigen frühen Verläufe0…128 der IDs0…3 bitweise im Original128er-Batch. Alle Initialpaarungen, der Originalmarker, Translation, θ, Gewichte und Zielkonventionen sind geprüft. Unabhängige NumPy-Ein-Schritt-Fehler an den späten Zuständen: float32 **{verification['late_map_numpy_error32']:.4g}**, float64 **{verification['late_map_numpy_error64']:.4g}**. Der zusätzliche float64-Frühvergleich wird ebenfalls algebraisch geprüft. Alle Binärmasken und die frühen Schwellenübertritte wurden neu aus den gespeicherten Daten kontrolliert; spätere Übertritte sind mit allen gespeicherten Checkpoints konsistent. Diese Auditgrenzen sind im Prüfbericht explizit, nicht als vollständige zweite10.000-Schritt-Simulation ausgegeben.

Die Original-SHA-Manifeste der Tasks20…32 umfassen **{source_count} unveränderte Dateieinträge**. Originalcheckpoint und ältere Daten blieben unverändert. Keine neue PCA, kein Training, keine externen Schäden oder Stabilitätsterme. Sechs Abbildungen wurden visuell geprüft; Hypothesen, Schwellen und die drei Richtungsvergleiche standen vor Ergebnissichtung fest. `epistemic_status` trennt Messung, begrenzte Folgerung und Spekulation.

Bereitstellung lokal/Dropbox und unter `/home/claus/projects/SymmetricMorpho/33_Seedless_Background_and_Seed_Propagation`. `manifest.sha256` sichert den vollständigen Lieferumfang. Nach Task33 Stopp ohne automatische Folgeexperimente.
'''
  (ROOT/'ERGEBNISSE.md').write_text(readable_prose(text),encoding='utf-8')
  readme='''# Task33 — Gepaarter Seedversuch und autonomer Hintergrund

Wissenschaftliche Auswertung mit `epistemic_status`: [ERGEBNISSE.md](ERGEBNISSE.md).64 unabhängige Hintergründe, Original-F-R1 aus Task20; zwei exakte Kopien je Hintergrund, nur eine erhält den ursprünglichen Marker. Kein Training, keine neue PCA, keine Änderung an Tasks20…32.

## Prospektiver Plan und Originale

`Task33.md` ist die unveränderte Aufgabenbeschreibung. `plan.json`/`seeds.json` wurden vor Ausführung geschrieben. Datenseeds330000…330063 mit je eigenem CPU-Generator. `organisms.json` archiviert absolute Positionen und Anfangshashes. Originale `model.py`, `protocol.py`, `targets.py` sind bytegleich zu Task20. `RUN_STARTED.json` und `run.json` binden Plan-/Code-/Quell- und Rohdatenhashes.

Die Originalfunktion `initial(...,seeded=False)` erzeugt das gemeinsame0,05-Gauss-Feld und die zufällige Seedposition. Die gesäte Kopie erhält+2 in den ersten vier Kanälen dieses Ortes; sie wird gegen den Originalaufruf `seeded=True` bitweise geprüft. Beide Zweige werden identisch seedrelativ verschoben, Seed bei row0,col0; der Ursprung im NO_SEED-Zweig ist nur ein Analysebezug. v zeigt nach oben: row=−v mod24,col=u mod24. Die Standard-F-Zielmaske hat20 schwarze und556 weiße Zellen, der Seed ist weiß. Die Darstellung verschiebt den Torus nur optisch um12 Zeilen/Spalten.

GPU1 war bei der Prüfung97% ausgelastet. Es wurde kein anderer Job unterbrochen: Rechnung auf CPU mit zwei Threads, deterministisches Original-`model.step`, float32, θ=0° unverändert und keine stochastischen Masken. Beide Zweige haben identische numerische Einstellungen. Die CPU-Zufallsfolge ist nicht dieselbe Bytefolge wie bei gleichem Seed auf CUDA; originale Initialisierungssemantik und vollständige h0-Arrays sind eindeutig archiviert.

## Arrays und Achsen

- `initial_states.npz/h`: (2,64,24,24,16), Zweige immer NO_SEED,SEED; zusätzlich Originalpositionen, Seeds und unveränderte Zielmaske.
- `dense/organism_00.npz`…`organism_63.npz`: vollständiges `h` (2,129,24,24,16), tatsächliche `logits` (2,129,24,24), Zeiten0…128 und Organismus-ID. Alle16 Komponenten, keine räumliche oder zeitliche Ausdünnung.
- `checkpoints/state_*.npz`: vollständige beide Kohorten `h` (2,64,24,24,16), `logits` (2,64,24,24) und Zeit. Checkpoints160,192,256,384,512,768,1024,1536,2048,3072,4096,6144,8192,9999,10000.
- `visibility.npz`: `packed_masks` (10001,2,64,72), `np.unpackbits(...,axis=-1)` liefert576 row-major-Pixel pro Maske; `black_counts` (10001,2,64), `seeded_target_errors` (10001,64), `t`. Binärzustand ist exakt Logit>0. Die vollständigen Masken und Erstübertritte wurden in jedem Update geprüft, nicht nur zu Checkpointzeiten.
- `summaries.npz`:523 Zeiten, t0…512 dicht und danach die zehn späten Checkpoints. `mu`/`channel_variance`: (523,2,64,16); `variance`: (523,2,64), Mittel der16 räumlichen Kanalvarianzen. `step_mean_L2`, `step_max_L2`, `step_component_RMS`, `drift0_component_RMS`, `mean_vector_drift0`: (523,2,64). Eingehender Einzelupdate am Index t bedeutet h(t)−h(t−1); t0 enthält nur Platzhalter0. `white_margin_quantiles`: (523,2,64,5), Quantile0/0,05/0,5/0,95/1 von−Logit. Für SEED sind schwarze Zielpixel dabei absichtlich negative Weiß-Margen; das sind keine F-Maskenfehler.
- In denselben Summaries `neighbor_covariance` und `neighbor_correlation` (523,2,64,2), Ost/Nord, über Kanal und Zelle gemittelt. Korrelation=Kovarianz/V_h, bei V_h<10⁻¹² NaN. Kein Längenmaß. `paired_whole_L2`, `paired_component_RMS`, `orthogonal_energy_fraction`: (523,64), ohne Branchachse, da Paargrößen. Orthogonalanteil ist quadratische Normenergie, nicht Anteil von Bits oder eine direkte Funktionsbewertung. Nullgesamtenergie≤10⁻²⁰ wäre NaN.
- `hidden_cell_counts`/`logit_cell_counts`: (523,64,3), absolute Schwellen10⁻⁶/10⁻³/0,1 in Zell-L2- bzw.Logit-Einheiten; `binary_mismatch_count`: (523,64). `template_logit_contrast` und `hidden_template_correlation` sind deskriptive Vorlagenmaße, keine Definition eines versteckten F-Geburtszeitpunkts.
- `radial_D`: (523,64,25,3), periodischer Manhattan-Abstand0…24 und innerhalb der Schale Mittel/Median/90%-Quantil. `ray_D`/`ray_delta_logit`: (523,64,4,11), Reihenfolge +u,−u,+v,−v, Entfernungen1…11; `first_neighbor_vectors`: (64,4,16), tatsächliche16D-Antwort bei t=1.
- `arrivals.npz`: `hidden`/`logit` (3,64,24,24), erster Zeitpunkt des ≥-Übertritts bis10000. `exact_hidden` und `binary` (64,24,24), erster exakt nichtnull16D-Effekt und erster Binärmismatch. −1 bedeutet nicht beobachtet, nicht unendlich. `distance` ist die unveränderte periodische Manhattan-Distanz. Ab t12 können antipodale Wege zusammenwirken, maximaler d_T ist24; spätere Werte selbst bei d≤11 sind nicht von Toruseffekten frei.
- `arrival_summary.npz/front`: (2,3,64,25), Familien hidden/logit, Schwellen, Paare, Distanz. Frontzeit=erstmals mindestens ceil(Schalenzellzahl/2) Zellen irgendwann über Schwelle. Fronttabellen/Plots nennen bedingte Mediane der erreichten Fälle und den erreichten Anteil; nicht erreichte Fälle sind explizit begrenzt bis10000.
- `influence_maps.npz`: `dense_D`/`dense_delta_logit` (64,129,24,24); spätere Felder (15,64,24,24) mit `late_t`. D undΔLogit werden nur als abgeleitete Karten kompakt float32 gespeichert; Berechnung und Projektion erfolgten in float64. Actual Logits bleiben in Originalarchiven. Die Datei enthält auch die Zahl weiterhin beidseits weißer Zellen mit D≥10⁻³, früh und spät.
- `precision64_dense.npz`: vorab IDs0…3, h (2,4,129,24,24,16), Logits, Zeiten und IDs. Identische float32-Startwerte in float64 repräsentiert, keine neuen Hintergrundrealisierungen. `late_precision.npz`: beide64 Endpunkte, jeweilige float32- und float64-Ein-Schritt-Werte. Der ausgewertete Punkt10000→10001 ist eine Residualdiagnostik, kein weiterer Langzeitarm.
- `NO_SEED_endpoint_variation.npz`:64×64-Matrix paarweiser Komponenten-RMS-Distanzen und räumliche Mittelwerte. `homogeneous_probe.json`: falls Voraussetzung erfüllt, uniforme16D-Mode am räumlichen Mittel, nicht volles räumliches Stabilitätsspektrum. `checkpoint_drifts.json` trennt echte Checkpointdifferenzen von einem Einzelupdate.

`units.json` fasst Normierungen zusammen. Komponenten-RMS=L2 über9216 Komponenten/96. Räumliche Varianz und Drift des Mittelwerts sind verschiedene Messgrößen. Ein vom Readout unsichtbarer Anteil oder fehlende Binäränderung bedeutet keinen fehlenden inneren Effekt.

## Tabellen und Grafiken

`organism_results.tsv` enthält alle64 Paare ohne Auswahl; `NO_SEED_black_episodes.tsv` würde alle Schwarzepisoden mit Ort, Dauer und Endbegrenzung auflisten, hier ist es korrekt leer bis auf die Spaltenüberschrift. Keine Ereignisse wurden entfernt. `background_individual_time.tsv` und `paired_individual_time.tsv` behalten die64 Einzelwerte je Zeitpunkt; `background_cohort_time.tsv` liefert n=64,Mittel,SD,Min/Max. Alle16 räumlichen Mittel und Kanalvarianzen bleiben in der NPZ-Datei verfügbar.

`radial_summary.tsv`, `arrival_front_summary.tsv`, `anisotropy_tests.tsv`, `first_neighbor_responses.tsv`, `late_precision_residuals.tsv`, `precision64_arrival_checks.tsv` und `summary.json` sichern die verwendeten Kennzahlen. Exakte zweiseitige gepaarte Vorzeichentests wurden nur für die drei vorab bestimmten t1-Richtungskontraste durchgeführt; Holm-Korrektur für diese drei, n=64 Paare. Keine Zell-/Zeit-Pseudoreplikation.

Sechs PNG-Abbildungen zeigen autonome Zeitkurven, repräsentative Hintergrundkarten, Seedantwort-Karten, radiale Profile/Fronten, Richtungsasymmetrie und versteckte gegenüber sichtbarer Wirkung. Repräsentative Realisierung0 und Kartentermine standen vorab fest. Gemeinsame Farbgrenzen innerhalb jeder Vergleichszeile; logarithmische Böden betreffen ausschließlich die Darstellung, nicht Rohwerte, Ankunftszeiten oder Tests. Keine PCA verwendet.

## Programme und Audit

Alle Python-Dateien haben zwei Leerzeichen je Einrückungsstufe; textreiche Dateien eine UTF-8-Deklaration. `prepare.py` erstellt Plan/Seeds einmalig und prüft Originalhashes. `experiment.py` hat einen Startmarker und schreibt Fehler explizit, falls sie auftreten. Der wissenschaftliche Lauf war vollständig und musste nicht wiederholt werden. `analysis.py` und `figures.py` erzeugen alle abgeleiteten Dateien und Bilder ausschließlich aus gespeichertem Material. Komprimierte Arrays werden dabei einmal geladen und wiederverwendet. `report.py` erzeugt README und Ergebnisbericht aus den gespeicherten Kennzahlen.

`verify.py --read-only` prüft sämtliche Rohdatei-SHAs, Paarung, alle frühen Kegelschnitte, frühe Schwellenzeiten, sämtliche sichtbaren Masken, Kontrollcheckpoints, Readoutidentität, float64- und späte Ein-Schritt-Rechnung unabhängig in NumPy. Späte Erstübertritte werden auf Konsistenz mit allen Vollcheckpoints geprüft; das ist keine heimliche zweite vollständige10000er-Simulation. `--rerun` regeneriert zusätzlich alle64 Anfangspaare und prüft die vier geplanten repräsentativen frühen0…128-Verläufe im Original128er-Batch bitweise. Diese ausdrücklich geplante QC wurde auf dem Server durchgeführt. Nicht erforderlich, um Grafiken erneut zu erzeugen.

Die ausgewählten float64-Daten zeigen: die kleinste10⁻⁶-Frontschwelle ist präzisionsempfindlich. Größere verborgene Schwellen sind in den vier Prüfbeispielen identisch; ein Logit10⁻³-Fall betrifft zwei Zellen um einen Schritt. Der Bericht verschweigt diese Unterschiede nicht. `verification.json` nennt Fehler und Prüfumfang, darunter die Bit-Reproduktion. Code- und Datenversionen sind über Hashes gebunden; Byte-Reproduzierbarkeit gilt für dokumentierte PyTorch-/CPU-Umgebung, nicht stillschweigend für beliebige Geräte/Versionen. `simulation_environment.json` und `analysis_environment.json` protokollieren beide tatsächlichen Umgebungen; `environment.py` erzeugt solche Versionsaufzeichnungen ohne Simulation.

`source_audit.py --read-only` prüft die vorhandenen Originalmanifeste der Tasks20…32. Ohne Flag schreiben die beiden Prüfprogramme ihre JSON-Berichte. `python manifest.py --check` verifiziert das ganze fertige Paket; ohne Flag nur bei bewusster Neupaketierung verwenden. Caches und das Manifest selbst sind ausgenommen. CPU-Analyse benötigt NumPy, Matplotlib und PyTorch zum Lesen der Originalgewichte. `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2` genügen; keine GPU erforderlich. Originalumgebung steht in `audit.json`; `experiment.log`, `run.json`, `verification.json`/`.log`, `source_manifest_audit.json`/`source_audit.log` und `manifest.sha256` dokumentieren Durchführung und Integrität.

Serverkopie: `/home/claus/projects/SymmetricMorpho/33_Seedless_Background_and_Seed_Propagation`. Persistenter Start in tmux `seedless33`, vollständig beendet. Beide Zweige bis10000, keine fehlenden Paare, alte Aufgaben unverändert. Anschließend Stopp.
'''
  (ROOT/'README.md').write_text(readable_prose(readme),encoding='utf-8')

if __name__=='__main__':
  main()
