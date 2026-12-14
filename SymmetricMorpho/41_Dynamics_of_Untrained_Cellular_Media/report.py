"""Readable Task41 results and reproducibility notes from measured outcomes."""
from pathlib import Path
import json
import csv
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(name):return json.loads((ROOT/name).read_text())

def main():
  s=read('summary.json');env=read('environment.json');complete=read('complete.json')
  archive=np.load(ROOT/'figure_data.npz');z={key:archive[key] for key in ['all_metrics','stationary','endpoint_pair_RMS']};models=read('models.json');records=[];tri=np.triu_indices(4,1)
  for i,model in enumerate(models):
    for j,condition in enumerate(['A','B','C','D']):
      values=z['all_metrics'][i,-1,4*j:4*j+4];row=dict(model=model['id'],kind=model['kind'],condition=condition,stationary_fields=int(z['stationary'][i,j].sum()))
      for k,key in enumerate(['activity_RMS','step_infinity','spatial_variance','neighbor_MSE_x','neighbor_MSE_y','correlation_x','correlation_y','state_RMS','black_count','F_Hamming']):
        finite=values[:,k][np.isfinite(values[:,k])];row[key+'_field_mean']=float(finite.mean()) if len(finite) else None
      row['endpoint_pair_RMS_mean']=float(z['endpoint_pair_RMS'][i,j][tri].mean());records.append(row)
  with (ROOT/'per_model_condition.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
  lines=['# Task41: Dynamik untrainierter zellulärer Medien','',
    '## Beobachtungen','',
    'Alle 256 primären untrainierten Verläufe (16 Gewichtsinitialisierungen × vier gemeinsame Felder × vier Bedingungen), 16 trainierten Referenzverläufe und 16 zusätzlichen R1-Anfangsgewichtsverläufe wurden bis t=4096 in float64 ausgewertet. Es gab keine Optimierung.','',
    '| Bedingung | Stationäre untrainierte Verläufe /64 | Modelle mit 4/4 stationären Feldern /16 | Trainierte Felder stationär /4 | Exaktes F irgendwann, untrainiert /64 |',
    '|---|---:|---:|---:|---:|']
  for j,name in enumerate(['A: σ=.05, ohne Organizer','B: σ=.05, mit Organizer','C: σ=.5, ohne Organizer','D: σ=2, ohne Organizer']):
    lines.append(f'| {name} | {s["untrained_stationary_counts_by_condition"][j]} | {s["untrained_models_all4_stationary_by_condition"][j]} | {s["trained_stationary_counts"][j]} | {s["untrained_any_exact_F_runs_by_condition"][j]} |')
  lines+=['','Stationarität bedeutet ausschließlich: alle 32 letzten ausgehenden Updates mit Komponenten-RMS ≤1e−10 und maximaler Komponente ≤1e−8. Die F-Zählung verlangt die vollständige 576-Pixel-Zielmaske am gemeinsamen festen Bezugspunkt; sie ist keine Suche nach beliebigen F-Fragmenten.','',
    f'Die vier trainierten Felder erreichen die exakte F-Maske je Bedingung in {s["trained_any_exact_F_fields_by_condition"]} Fällen. Die separate historische R1-Initialisierung hat Stationaritätszahlen {s["R1_initial_stationary_counts"]} und F-Trefferzahlen {s["R1_initial_any_exact_F_fields_by_condition"]}.','',
    'Endaktivität: Median der zunächst über vier Felder gemittelten Modellwerte, A–D: '+str(s['untrained_end_activity_median_of_model_means'])+'.',
    'Endheterogenität: entsprechende Mediane A–D: '+str(s['untrained_end_variance_median_of_model_means'])+'.','',
    'Ausgewählte Beispiele (regelgebunden, keine Kohortenauswahl): '+json.dumps(s['selection'])+'.','',
    '## Interpretation und Grenzen','',
    'Die Kontrolle untersucht, welche Relaxation, räumliche Heterogenität und Organizerantwort die ursprüngliche Architektur mit zufälligen Gewichten zulässt. Ein Organizer-Effekt ist zunächst eine Zustandsdifferenz und wird nicht automatisch als Morphogenese gewertet. Die zufälligen Originalreadouts haben keine mit dem trainierten Readout gleichwertige semantische Bedeutung. Hauptaussagen beruhen deshalb auf Aktivität, Varianz und gepaarten Zustandsdistanzen.','',
    'Nur die 16 unabhängigen Gewichteseeds bilden die primäre Modellkohorte. Vier Felder je Modell werden zuerst innerhalb dieses Modells gemittelt. Die trainierte Referenz und die historische R1-Initialisierung sind jeweils ein einzelnes Modell; ihre vier Felder sind keine vier unabhängigen Modelle. Kein p-Wert oder allgemeiner kausaler Trainingseffekt wird aus diesem Vergleich abgeleitet. Numerische Stationarität beweist keine lokale Stabilität; nichtstationäre Verläufe beweisen weder Chaos noch einen Grenzzyklus. Die Aussagen sind auf 4096 Updates begrenzt.','',
    '## Ressourcen und Prüfung','',
    f'Physische GPU 1, {env["GPU_name"]}, Torch {env["torch"]}. Privater Datenmount: {env["private_data_path"]}. Hauptlauf {complete["seconds"]:.1f} Sekunden einschließlich Speicherung; maximal belegter CUDA-Speicher {complete["peak_cuda_allocated_bytes"]/2**30:.3f} GiB. Freier Platz vor Start: {env["free_bytes"]/2**30:.1f} GiB. Persistente Sitzung task41; experiment.log und progress.json dokumentieren den Verlauf.','',
    'verification.json prüft unabhängig Originalinitialisierung, Feldpaarung, alle gespeicherten Schnappschuss-Messgrößen, Originalreadouts, alle letzten 32 Aktivitätsschritte und Endfeld-Abstände. Eine unabhängig formulierte NumPy-Regel kontrolliert die Originalupdates an gespeicherten Feldern. Ein-Schritt-Vergleiche zwischen vmap und direktem Originalaufruf waren vor Beginn für alle 18 Modelle bitgleich. Keine frühere Aufgabe wurde verändert.','',
    'Die PDF-Vorgabe untersagt standardmäßig automatische Manuskriptintegration. Der ausdrückliche Nutzerauftrag verlangt hier die Umsetzung im Supplemental; daher werden nur dort Methoden und die nächste Supplemental Figure ergänzt.']
  diagnostics=['','## Räumliche Kohärenz und Reproduzierbarkeit','',
    'Die vollständige Tabelle per_model_condition.csv enthält Aktivität, Varianz, Nachbardifferenzen, Nachbarkorrelationen und Endfeld-Abstände für jedes der 18 Modelle und jede Bedingung. Alle Korrelationen der trainierten homogenen A-Endfelder sind wegen Varianz unter 1e−24 als undefiniert markiert.','',
    '| Bedingung | Untrainierte Median-Nachbarkorrelation x/y (Modellmittel) | Untrainierter Median des mittleren Endfeld-Abstands | Trainierter mittlerer Endfeld-Abstand |',
    '|---|---|---:|---:|']
  for j,name in enumerate(['A','B','C','D']):
    group=[r for r in records[:64] if r['condition']==name];trained=records[64+j]
    cx=np.median([r['correlation_x_field_mean'] for r in group]);cy=np.median([r['correlation_y_field_mean'] for r in group]);dist=np.median([r['endpoint_pair_RMS_mean'] for r in group])
    diagnostics.append(f'| {name} | {cx:.4g} / {cy:.4g} | {dist:.6g} | {trained["endpoint_pair_RMS_mean"]:.6g} |')
  lines+=diagnostics
  (ROOT/'ERGEBNISSE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
  (ROOT/'README.md').write_text('''# Task41 — Dynamics of untrained cellular media

Read ERGEBNISSE.md for measured outcomes and scope, plan.json for the frozen protocol, and verification.json for independent checks. Figure S23 uses all 16 independent untrained weight initializations. The trained checkpoint and the archived initial R1 weights are each separate single-model references. No optimization, spectral analysis, PCA or basin mapping was performed.

## Data

weights/m00..m15.pt contain the 16 original-constructor initializations; m16 is trained F-R1 and m17 is the archived initial R1. models.json records seeds, kinds and hashes. initial_fields.npz retains four independent standardized float64 Gaussian fields and all four A–D starts. Fields and conditions are identical across models; only B receives the one-time +2 marker at (0,0) in channels 0..3.

raw/mNN.npz: metrics (4097,16,10), order condition A/B/C/D then field0..3; columns named in each archive. Every time0..4096 is recorded. pair_RMS (4097,4) compares B with A. snapshots (7,16,24,24,16) at0,4,16,64,256,1024,4096. tail_states (32,16,24,24,16) are actual t4065..4096; next_final is the single outgoing residual diagnostic G(H4096). first_exact_F and exact_F_samples use full fixed-coordinate masks. Endpoint pair distances use absolute coordinates; no translation minimization. figure_data.npz contains summary arrays and selected actual fields.

Spatial variance uses the per-channel spatial mean, then averages squared deviations across cells and channels. Neighbor correlations pool per-channel spatially centered covariances and divide by this variance; variance<=1e-24 is undefined. Neighbor MSEs remain defined. Model summary curves first average four fields, then show median and10–90% across16 weight seeds. These bands are empirical spread, not confidence intervals. The trained reference's four fields are plotted separately. R1-initial dotted curves show its field means. Own original readouts are illustrative only.

## Reproduction

Python indentation is two spaces. experiment.py --prepare constructs the original initializations and freezes plan.json. The original model.py is byte-identical to Task20. Run experiment.py only in a new directory with original inputs, never over the finished experiment. CUDA_VISIBLE_DEVICES=1 selects physical GPU1. Batched torch.func.vmap wraps the original step/logits and was checked against direct calls. There are no optimizer or gradient steps. Atomic checkpoints every256 updates support explicit --resume only; no automatic retry.

On Research-GPU, Python is /home/claus/projects/.venv-task35/bin/python; run directory is /data/claus/private/SymmetricMorpho/41_Dynamics_of_Untrained_Cellular_Media. The main run uses persistent tmux task41. analyze_verify.py audits and analyzes existing archives without new trajectories; its independent one-step computations are numerical checks. plot_figure.py restyles only verified arrays. report.py writes human-readable reports. manifest.sha256 excludes itself, temporary caches, and the large redundant restart checkpoint. No later task is started.
''',encoding='utf-8')

if __name__=='__main__':main()
