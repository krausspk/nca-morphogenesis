"""German report and measured English captions, no new experiment."""
from collections import Counter
import csv
import json
import numpy as np
from common import ROOT,sha,write,safe

def main():
  coarse=json.loads((ROOT/'coarse.json').read_text());allrows=json.loads((ROOT/'all_runs.json').read_text())
  refinements=json.loads((ROOT/'refinements.json').read_text());selection=json.loads((ROOT/'selection.json').read_text());pair=json.loads((ROOT/'pair_complete.json').read_text())
  audit=json.loads((ROOT/'verification.json').read_text()) if (ROOT/'verification.json').exists() else {}
  robustness=json.loads((ROOT/'robustness_attempts.json').read_text());z=np.load(ROOT/'figure_data.npz')
  c=dict(Counter(r['outcome'] for r in coarse));ac=dict(Counter(r['outcome'] for r in allrows))
  others=[r for r in allrows if r['outcome'] not in ['W','F0']]
  fields=['id','alpha','outcome','horizon','hamming_W','hamming_F0','step_rms','step_inf','rms_W','rms_F0']
  with (ROOT/'stationary_candidates.tsv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=fields,delimiter='\t');writer.writeheader()
    for r in others:
      writer.writerow(dict(id=r['id'],alpha=format(r['alpha'],'.17g'),outcome=r['outcome'],horizon=r['horizon'],**{k:r['final'][k] for k in fields[4:]}))
  maskpatterns={}
  for r in coarse:
    if r['outcome'] not in ['W','F0']:
      packed=np.load(ROOT/'trajectories'/f"{r['id']}.npz")['packed_masks'][-1]
      key=packed.tobytes().hex();maskpatterns.setdefault(key,[]).append(r['id'])
  initial_error=max(r['initial']['interpolation_max_error'] for r in allrows)
  summary=dict(epistemic_status='observation; no global basin theorem or stability classification of other candidates',coarse_counts=c,all_counts=ac,coarse_count=len(coarse),all_count=len(allrows),horizons=sorted(set(r['horizon'] for r in allrows)),primary_adjacent_W_F0_bracket=selection['primary'],refinements=refinements,selected_pair=pair,independent_replay=robustness,
    other_coarse_final_mask_patterns=len(maskpatterns),other_coarse_mask_groups=list(maskpatterns.values()),initial_interpolation_max_error=initial_error,
    root_separation_rms=pair['root_separation_rms'],strict_sensitivity_failures_at_primary_stop=[r['id'] for r in allrows if r['outcome'] in ['W','F0'] and r['outcome'] not in r['sensitivity']['strict']],
    endpoint_controls=[r for r in coarse if r['alpha'] in [0,1]],figure_data_sha256=sha(ROOT/'figure_data.npz'),recommendation='B quantitative-first; intermediate stationary outcomes prevent a tiny W/F0 boundary claim' if selection['primary'] is None else 'A storyboard-first',resources=safe())
  write('summary.json',summary)
  alpha0,alpha1=pair['alpha'];h=pair['horizon'];ts=', '.join(str(t) for t in pair['snapshot_times'])
  missing=selection['primary'] is None
  lead=('**Kein direkt benachbartes W/F₀-Paar im groben Scan.** Zwischen den bekannten Fixpunkt-Rückkehrern liegt ein Bereich anderer stationärer Kandidaten. Der nächste bestätigte W/F₀-Vergleich hat deshalb einen endlichen Abstand; diese Rechnung liefert **keinen Nachweis zweier beliebig naher Starts mit W- und F₀-Endzustand**.' if missing else '**Ein verfeinertes W/F₀-Intervall wurde gefunden.**')
  lines=['# Task37 — Schnitt durch morphogenetische Einzugsbereiche','',lead,'','## 1. Beobachtung und unverändertes System','','**epistemic_status: observation**','',
    'Unverändertes Task20 F-R1, SteerableNCA B, Update2500, Checkpoint SHA-256 `09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`. Exakt gespeicherte Task35-W-/F₀-Roots, θ=0, 24×24-Torus, 16 Komponenten, float64. Keine Seeds, kein Rauschen, kein Clipping, keine neuen Gewichte. Alle Berechnungen mit der originalen deterministischen Schrittregel; NumPy ausschließlich unabhängiger Gegencheck des ausgewählten Vergleichs. Koordinaten und Zielmaske sind unverändert.','',
    'H(α)=(1−α)W+αF₀. 101 gleichmäßig verteilte Starts; Abbruch ausschließlich nach32 aufeinanderfolgenden Updates mit RMS≤10⁻¹⁰ UND maximaler Komponentenabweichung≤10⁻⁸ zu einem ursprünglichen Root. Nicht erfüllte Fälle laufen über4096 bis10000; stationäre Zwischenmuster werden nicht vorzeitig abgebrochen. Jeder Skalar und jede vollständige gepackte576-Pixelmaske ist zu jedem tatsächlichen Zeitpunkt archiviert.','',
    '| Grobe Klassifikation | Anzahl |','|---|---:|']
  lines += [f'| {name} | {c.get(name,0)} |' for name in ['W','F0','shifted_F_candidate','other_stationary_candidate','unresolved']]
  lines += ['',f'Alle insgesamt **{len(allrows)}** Starts einschließlich begrenzter Verfeinerung: `{ac}`. Die vollständigen Klassifikationen und individuellen Horizonte stehen unten und in `alpha_scan.tsv`, `refinement.tsv` sowie `all_runs.json`. Der Interpolations-Gegencheck ergibt maximalen Fehler {initial_error:g}. Beide Endpunkte sind exakt die gespeicherten Arrays und bleiben nahe ihren jeweiligen Roots; Messwerte in `summary.json` und `verification.json`.','',
    'Die Kategorie „other_stationary_candidate“ verlangt für die letzten32 Zustände RMS-Schrittweite≤10⁻¹⁰ UND maximale Schrittkomponente≤10⁻⁸. Alle576 Verschiebungen des F₀ werden für stationäre Nicht-Rückkehrer explizit mikroskopisch gegen die gespeicherten letzten32 Zustände geprüft. Ein anderes stationäres Muster ist damit weder ein verschobenes F₀ noch ein nachgewiesen stabiler zusätzlicher Attraktor. Es wurden keine Stabilitätstests dieser Kandidaten gestartet.','',
    f'Die {sum(r["outcome"] not in ["W","F0"] for r in coarse)} groben Zwischenfälle besitzen {len(maskpatterns)} verschiedene endgültige Binärmasken. Die Maske ist somit selbst innerhalb dieser Sammelkategorie heterogen. `stationary_candidates.tsv` dokumentiert Rest, Rootabstände und vollständige Maskenfehler; Arrays enthalten sämtliche tatsächlichen Endzustände und letzten32 Zustände. Konstante Masken erzeugen bei der Periodensuche alle passenden Perioden; dies ist kein Nachweis einer Zustandsoszillation.','',
    '![Alle groben Zwischenmuster](paper_figures/Supplement_stationary_candidates.png)','',
    '## 2. Übergänge und ausgewählter Vergleich','','**epistemic_status: observation**','']
  lookup={r['id']:r for r in allrows}
  for r in refinements:
    a,b=lookup[r['left']],lookup[r['right']]
    lines.append(f'- {r["kind"]}: α={a["alpha"]:.17g} ({a["outcome"]}, t={a["horizon"]}) bis α={b["alpha"]:.17g} ({b["outcome"]}, t={b["horizon"]}); Breite {r["width"]:.12g}; Stopp `{r["reason"]}`. Dies ist eine Grenze numerischer Ergebniskategorien, keine vollständig rekonstruierte Basin-Grenze.')
  lines += ['',('Das vorgeschriebene primäre W/F₀-Intervall existiert nicht unter direkt benachbarten groben Starts. Deshalb wurde das nächstgelegene aufgelöste W/F₀-Paar gewählt; dazwischen liegen andere Ergebnisse. Es wurde keine W/F₀-Bisektion durch diesen Zwischenbereich erzwungen.' if missing else 'Das primäre Intervall wurde unabhängig von der visuellen Auswahl erhalten.'),'',
    f'Für beide Abbildungsvarianten exakt dasselbe Paar: **α₁={alpha0:.17g} ({pair["outcomes"][0]})**, **α₂={alpha1:.17g} ({pair["outcomes"][1]})**. Δα={pair["delta_alpha"]:.17g}; tatsächliche initiale Komponenten-RMS-Separation **{pair["separation_rms"]:.12g}**, gegenüber RMS(F₀−W)={pair["root_separation_rms"]:.12g}. Die Erwartung Δα·RMS(F₀−W)={pair["predicted_separation_rms"]:.12g} stimmt bis {pair["separation_abs_discrepancy"]:.3g} absolut überein.','',
    f'Initiale Masken: **{pair["initial_different_pixels"]} von576 Pixeln verschieden**. Maximale initiale Logitdifferenz {pair["initial_logit_difference_max"]:.12g}. Erste unterschiedliche Masken t={pair["first_mask_divergence"]}; erstes Überschreiten von max(10×Anfangs-RMS,10⁻⁸): {pair["first_micro_growth"]}. `None` bedeutet im tatsächlichen Fenster nicht beobachtet; kein fehlender Messwert wird als Übergang ergänzt. Die einzelnen Anfangsabstände und Anfangsmargen stehen in `all_runs.json`.','',
    f'Gemeinsamer Figurhorizont **{h}** Updates; beide exakten Starts werden ohne frühen Stopp bis dorthin fortgeschrieben. Momentbilder t={ts}. Die ursprünglich vorab geplante gleichmäßige Bildauswahl wird unverändert in `figure_data_original_spacing.npz` erhalten. Für die Manuskriptkandidaten wurde ausschließlich die Darstellung nachträglich um deterministische Maskenereignisse verbessert: erste beliebige Maskenänderung, erster Zeitpunkt maximaler Schwarzpixelzahl der W-Trajektorie, erste persistente korrekte Masken beider Trajektorien, t0, halber und gemeinsamer Endhorizont, jeweils dedupliziert. `figure_selection_revision.json` dokumentiert diese posthoc-Darstellungsentscheidung. Keine wissenschaftliche Auswahl, Klassifikation oder Trajektorie wurde verändert. Ursprüngliche Auswahl: t0, letztes Bild vor erster Maskendivergenz soweit vorhanden, erste Divergenz, Zwischenzeit zum gemeinsamen Ende und gemeinsames Ende; bis zu sieben eindeutige Zeiten mit gleichmäßig verteilten Zeiten ergänzt. Wenn die Masken schon bei t0 verschieden sind, gibt es kein vorgetäuschtes gemeinsames Anfangsbild oder langes gemeinsames Phänotypstadium. Keine Kurve wird über tatsächlich simulierte Zeiten verlängert.','',
    '## 3. Numerische Robustheit und Sensitivität','','**epistemic_status: observation**','',
    f'Unabhängige Wiederholung aus gespeicherten exakten Starts: Original-Torch-float64 und die unabhängig geprüfte NumPy-Regel aus Task35. {len(robustness)} Paarversuch(e); ursprüngliche, wiederholte und NumPy-Endklassifikationen: {robustness[-1]["expected"]}, {robustness[-1]["original_outcomes"]}, {robustness[-1]["numpy_outcomes"]}. Maximaler NumPy-/Torch-Checkpoint-RMS-Unterschied {robustness[-1]["numpy_checkpoint_rms_max"]:.6g}; maximaler skalarer Unterschied {robustness[-1]["numpy_scalar_max_abs"]:.6g}; vollständige Masken bitgleich={robustness[-1]["numpy_masks_exact"]}. Ein präzisionsempfindliches enges Paar wurde nicht versteckt: alle Versuche werden in `robustness_attempts.json` und NPZ erhalten. Float32 wurde nicht benötigt.','',
    f'Lockerere Kriterien10⁻⁹/10⁻⁷ und strengere10⁻¹¹/10⁻⁹ werden am gleichen32er-Endfenster ausgewertet. {len(summary["strict_sensitivity_failures_at_primary_stop"])} frühe Root-Rückkehrer erfüllen dort die strengere Bedingung noch nicht. Das ist eine Sensitivität des Abbruchzeitpunkts, kein umetikettiertes Basin-Ergebnis. Vollständige Listen pro Fall in JSON; es werden für diese Sensitivität keine zusätzlichen Läufe erzeugt.','',
    '## 4. Kandidatenabbildungen und Empfehlung','','Beide Layouts verwenden **identische Daten**, identische Zeitpunkte, Koordinaten, Binärfarbskala und den gemeinsamen realen Horizont. 180mm Breite; PDF/SVG mit Vektortext und -linien, PNG360dpi. Binärmasken ausschließlich schwarz/weiß. Blau kennzeichnet W, Orange F₀, zusätzliche Kandidaten und offene Ergebnisse erhalten separate Symbole/Farben. Nur tatsächlich gemessene α-Punkte werden gezeigt, keine erfundene gefüllte Basinlandschaft. Logarithmische RMS-Kurven werden bei10⁻¹³ für die Darstellung abgeschnitten und entsprechend beschriftet.','',
    '- **A — Storyboard zuerst:** Die zwei Maskenreihen stehen im Mittelpunkt, darunter beide Rootabstände. [PDF](paper_figures/Fig_basin_boundary_A.pdf), [SVG](paper_figures/Fig_basin_boundary_A.svg), [PNG](paper_figures/Fig_basin_boundary_A.png).',
    '- **B — Quantitativer Vergleich zuerst:** Scan und Rootabstände dominieren die obere Hälfte; darunter stehen die gleichen Maskenreihen. [PDF](paper_figures/Fig_basin_boundary_B.pdf), [SVG](paper_figures/Fig_basin_boundary_B.svg), [PNG](paper_figures/Fig_basin_boundary_B.png).','',
    '**Empfehlung: '+summary['recommendation']+'**. Der tatsächlich beobachtete Zwischenbereich muss sichtbar bleiben. Die Daten rechtfertigen keine dramatische Abbildung einer winzigen W/F₀-Anfangsdifferenz; die transparentere quantitative Version ist für dieses Ergebnis informativer. Englische druckfertige Bildunterschriften: `paper_figures/captions.md`.','',
    '## 5. Audit, technische Ereignisse und Grenzen','','**epistemic_status: observation**','',
    f'Unabhängiger Audit: bestanden={audit.get("passed","noch ausstehend")}; {audit.get("previous_manifest_entries_verified","ausstehend")} unveränderte frühere Manifest-Dateieinträge. Geprüft werden Originalcheckpoint/Rootresiduen, jeder Start und Interpolationsendpunkt, alle tatsächlichen Horizonte, sämtliche Maskenfehler/Maskenwechsel, die ersten erfüllten32er-Fenster, strengere/lockerere Kriterien, erste Original-/NumPy-Schritte, exakte Wiederholungsstarts und die Verbindung der Figurarrays mit Replay-Checkpoints. Abschließende Lieferprüfung und SHA-256-Manifest ergänzen diese Kontrollen.','',
    'Beim ersten Vorbereitungslauf führte die Auflösung des Projekt-Symlinks zum privaten Daten-Elternordner. Weil dort auch Task35 liegt, wurde dieser fälschlich als vollständiger Projektroot erkannt; der Checkpointpfad fehlte und die Vorprüfung brach ab, bevor Plan oder Simulation erstellt wurden. Die Root-Erkennung prüft nun das Vorhandensein von Task20. Danach wurden Plan und Provenienz vor allen neuen Ergebnissen eingefroren. Kein wissenschaftlicher Lauf wurde verworfen oder ersetzt. Dokumentation: `technical_events.json`.','',
    'Die gesamte Serveraufgabe liegt auf `/data/claus/private/SymmetricMorpho/37_Morphogenetic_Basin_Boundary`; im Projekt liegt ausschließlich der Verzeichnislink. Speicher-/Inodereserve wird vor Archivschreibvorgängen geprüft. Dateien alter Aufgaben sowie das Manuskript und dessen Abbildungen bleiben unverändert.','',
    '**epistemic_status: inference**','',
    'Der untersuchte eindimensionale Schnitt ist auf der gemessenen Skala nicht durch eine einzige direkt benachbarte W/F₀-Trennung beschrieben. Die Zwischenkandidaten unterscheiden sich phänotypisch von beiden ursprünglichen Roots. Diese Beobachtung erfordert eine vorsichtigere Darstellung der Koexistenz als ein einfaches Zwei-Basin-Bild.','',
    '**epistemic_status: uncertainty / speculation**','',
    'Stationarität entlang dieser Trajektorien beweist keine lokale Stabilität oder Robustheit dieser zusätzlichen Kandidaten. Unaufgelöste feinere Übergänge können zwischen Stichproben liegen. Die begrenzten Kategorienschwellen liefern keine globale Basin-Geometrie, kein Volumen, keine eindeutige glatte Separatrix, keinen instabilen Sattel und keinen kritischen Exponenten. Eine spätere Untersuchung zusätzlicher Fixpunkte wäre eine gesonderte Fragestellung und wird nicht automatisch begonnen.','',
    '## 6. English Results paragraph','',
    f'Along the interpolation H(α)=(1−α)W+αF₀, {c.get("W",0)} of 101 uniformly sampled starts returned to W and {c.get("F0",0)} returned to the original F₀ root under a 32-update microscopic criterion (component RMS≤10⁻¹⁰ and maximum component deviation≤10⁻⁸). The remaining {sum(v for k,v in c.items() if k not in ["W","F0"])} coarse starts produced other stationary candidates after 10,000 updates, with {len(maskpatterns)} distinct binary masks. Thus, no directly adjacent sampled W/F₀ bracket was available. The nearest confirmed W/F₀ comparison used α={alpha0:.12g} and {alpha1:.12g}, separated by component RMS {pair["separation_rms"]:.6g}; their initial masks differed at {pair["initial_different_pixels"]} pixels. Independent float64 Torch and NumPy replays reproduced both outcomes. These observations characterize a finite one-dimensional slice and do not establish a unique separatrix or stability of the additional stationary states.','',
    '## 7. Vollständige Laufübersicht','',
    '| ID | α (volle Präzision) | Kategorie | tatsächliches Ende t | Maskenfehler W/F₀ am Ende | RMS W/F₀ am Ende |','|---|---:|---|---:|---:|---:|']
  for r in allrows:
    lines.append(f'| {r["id"]} | {r["alpha"]:.17g} | {r["outcome"]} | {r["horizon"]} | {int(r["final"]["hamming_W"])}/{int(r["final"]["hamming_F0"])} | {r["final"]["rms_W"]:.6g}/{r["final"]["rms_F0"]:.6g} |')
  lines += ['', '## 8. Visuelle Prüfung und Bereitstellung', '', 'Beide PNG-Renderings wurden in voller Auflösung und bei einer typischen Manuskriptansicht (661 Pixel Breite, entsprechend175mm bei96dpi) geprüft. Achsenbeschriftung, Paarüberschrift und der Titel der Zusatzabbildung wurden räumlich getrennt; die Scanpunkte haben sichtbare Abstände. Ergebnis und Bildprüfsummen: `visual_verification.json`. `delivery_verification.json` prüft zusätzlich alle verfeinerten Intervallhistorien, die Auswahl des nächsten gemessenen W/F₀-Paars, Links, eingefrorene Codes/Arrays und die lokale Bereitstellung. Beide Server-/Dropbox-Kopien erhalten dasselbe vollständige SHA-256-Manifest. Die Ausgabe bleibt unter256MiB.', '', 'Stopp nach Task37. Keine Manuskriptänderung, kein Training, keine automatische Folgeaufgabe.']
  (ROOT/'ERGEBNISSE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
  cap=[]
  for layout,order in [('A','(A) sampled line and selected-pair zoom; (B) binary phenotype storyboard; (C) RMS distances to the two original roots'),('B','(A) sampled line and selected-pair zoom; (B) RMS distances to the two original roots; (C) binary phenotype storyboard')]:
    cap += [f'## Layout {layout}','',f'**A sampled microscopic line intersects multiple outcome categories.** {order}. Each point denotes an actual simulated start; unmeasured intervals are not assigned a basin. Blue and orange identify trajectories returning to W and F₀, respectively; additional stationary candidates are shown separately. The selected starts are α={alpha0:.12g} and α={alpha1:.12g}, with initial component-RMS separation {pair["separation_rms"]:.8g} and {pair["initial_different_pixels"]} initially different pixels. '+('They are the nearest confirmed W/F₀ pair among the sampled starts, with intervening other stationary outcomes; they do not constitute a directly adjacent W/F₀ basin bracket. ' if missing else '')+f'Snapshots show the same 24×24 coordinate frame and update times ({ts}) in both rows. Both trajectories were explicitly replayed to t={h}; no curves are extrapolated. RMS distances use a labeled display floor of 10⁻¹³. Root return requires both component RMS≤10⁻¹⁰ and maximum component deviation≤10⁻⁸ for 32 consecutive updates. Other stationary candidates were observed through t=10000 and were not tested for stability. Independent original Torch and NumPy float64 replays reproduced the selected outcomes. The experiment characterizes one finite slice and does not establish a global basin boundary.','']
  (ROOT/'paper_figures/captions.md').write_text('\n'.join(cap),encoding='utf-8')
  (ROOT/'README.md').write_text('''# Task37 — reproduction and file axes

Read `ERGEBNISSE.md` for the result and limitations. No manuscript files were edited. Server data directory: `/data/claus/private/SymmetricMorpho/37_Morphogenetic_Basin_Boundary`; project alias is a directory symlink. Environment: `/home/claus/projects/.venv-task35/bin/python`. Deterministic original Torch float64, two CPU threads. No GPU allocation needed; GPU/RAM/mount preflight recorded in `environment.json`.

Execution, in a NEW directory with the unchanged inputs (never overwrite completed experiments):
```
python prepare.py
python -u experiment.py > experiment.log 2>&1
python -u pair.py > pair.log 2>&1
python refine_storyboard.py  # presentation-only event snapshots; original dataset retained
python figures.py
python verify.py > verification.log
python report.py
python verify.py --final > verification.log
python report.py
python manifest.py
python manifest.py --check
```
Use OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 and persistent tmux sessions. `STARTED.json` freezes scientific code and plan hashes. Files in previous tasks are read-only dependencies.

`trajectories/ID.npz`: alpha scalar; initial/final(24,24,16); metrics(T+1,12), columns stored; packed_masks(T+1,72), unpackbits big order ->(T+1,24,24). tail_states(32,24,24,16) only for non-W/F0 outcomes, otherwise empty. Each record has its own actual horizon, no padding. Step metrics at t are the outgoing original G(H_t)−H_t, including final t. Thus final stationarity is explicitly checked. JSON per trajectory contains return sensitivity, final diagnostics and persistent-mask times. Persistent mask means correct through the observed horizon, not a guarantee for all future time.

`figure_data.npz` is a SELF-CONTAINED styling dataset: W,F0,target,exact selected initial/final arrays,alphas, metrics(T+1,2,12), packed_masks(T+1,2,72), snapshot_times(K), snapshot_h(K,2,24,24,16), snapshot_logits(K,2,24,24), pair_rms(T+1), initial_logit_difference(24,24), all sampled scan_alphas/outcomes/horizons. Figure generation requires no dynamics/checkpoint. Index j matches pair_complete.json; colors follow actual outcome. Original coordinates row,col,channel; u=col,v=−row; figure masks rolled by(12,12) only for display.

`robustness_attempt_NN.npz`: exact starts; original and independent NumPy scalar/mask traces; checkpoint states and times. No dense full-grid trajectory archive. All attempts retained, including any failed comparison. `selection.json` retains primary bracket separately and documents fallback if no adjacent W/F0 pair. `refinements.json` stores every bracket history. `stationary_candidates.tsv` includes every non-W/F0 result, with no stability claim.

`paper_figures/`: two distinct 180mm layouts, vector PDF/SVG, 360dpi PNG, English captions, array/code provenance; an informative supplemental montage shows every coarse intermediate result. `figures.py` can restyle from figure_data.npz alone for main figures; supplementary montage additionally reads coarse final masks. No interpolated/artificial potential landscape. `verification.json` is an independent audit. `manifest.sha256` covers every deliverable except itself and Python caches.

Resource and technical events: environment.json, summary.json, technical_events.json. Entire directory is copied into Dropbox and hashes checked on both copies. Stop after Task37.
''',encoding='utf-8')

if __name__=='__main__':
  main()
