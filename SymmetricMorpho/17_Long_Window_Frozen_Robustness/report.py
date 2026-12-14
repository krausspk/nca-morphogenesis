"""Read existing data only: compact verification, paired tables and one diagram."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiment import score,SHA


ROOT = Path(__file__).resolve().parent


def read(name):
  return json.loads((ROOT/name).read_text(encoding='utf-8'))


def tsv(name,rows):
  keys = list(dict.fromkeys(k for row in rows for k in row))
  with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
    writer = csv.DictWriter(f,keys,delimiter='\t')
    writer.writeheader()
    writer.writerows(rows)


def table(headers,rows):
  return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|',
    *['| '+' | '.join('—' if x is None else str(x) for x in row)+' |' for row in rows]])


def main():
  history,best,final,audit = read('history.json'),read('best.json'),read('final_test.json'),read('audit.json')
  results = final['results']
  assert audit['passed'] and audit['proceed']
  assert hashlib.sha256((ROOT/'source_B.pt').read_bytes()).hexdigest()==SHA
  assert best==max(history,key=lambda row:score(row,history[0]))
  assert best['update']==final['selected_update']
  for name,item in read('provenance.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==item['sha256']
  for name,digest in read('hashes.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
  end = final['total_updates']
  state = torch.load(ROOT/f'state_{end}.pt',map_location='cpu',weights_only=False)
  assert state['update']==end and len(state['losses'])==end
  assert set(state['rng'])=={'h','pose','z','mixture'}
  assert state['pose_counts']==[end*2]*4 and sum(state['mix_counts'])==end*8
  assert all(int(s['step'])==end for s in state['optimizer']['state'].values())
  assert read('initial.json')['optimizer_moments_zero']
  source = torch.load(ROOT/'source_B.pt',map_location='cpu',weights_only=True)
  for name in ('update.2.weight','update.2.bias'):
    assert torch.equal(state['model'][name][16],source[name][16])
  reference_inputs = results['original']['0']['paired_input_hashes']
  for model in results:
    for sigma,r in results[model].items():
      assert r['paired_input_hashes']==reference_inputs and r['angles_bitwise_frozen_all_steps']
      rows = [v for v in final['individuals'] if v['model']==model and str(v['sigma_degrees'])==sigma]
      assert len(rows)==64
      for phi in ('all','0','90','180','270'):
        selected = rows if phi=='all' else [v for v in rows if v['phi']==int(phi)]
        aggregate = r['overall'] if phi=='all' else r['per_phi'][phi]
        assert len(selected)==aggregate['samples']
        assert sum(v['formed48'] for v in selected)==aggregate['formed48']
        assert sum(v['continuous_to128'] for v in selected)==aggregate['continuous_to128']
        assert sum(v['errors128']==0 for v in selected)==aggregate['exact128']
  validation_rows = []
  for row in history:
    for sigma,r in row['validation'].items():
      for phi,values in [('all',r['overall']),*r['per_phi'].items()]:
        validation_rows.append(dict(update=row['update'],source_candidate=row['source_candidate'],
          eligible_zero_gate=score(row,history[0])[0]>=0,sigma_degrees=int(sigma),phi=phi,**values))
  tsv('validation.tsv',validation_rows)
  final_rows = []
  for name,cases in results.items():
    for sigma,r in cases.items():
      for phi,values in [('all',r['overall']),*r['per_phi'].items()]:
        final_rows.append(dict(model=name,sigma_degrees=int(sigma),phi=phi,**values))
  tsv('final_summary.tsv',final_rows)
  tsv('test_organisms.tsv',final['individuals'])
  tsv('history.tsv',[dict(update=r['update'],mean_total_loss_last50=r.get('mean_loss_last50'),
    early_loss_last_batch=r.get('early_loss'),late_loss_last_batch=r.get('late_loss'),
    train_seconds=r.get('train_seconds',0),source_candidate=r['source_candidate'],
    eligible_zero_gate=score(r,history[0])[0]>=0,
    continuous0=r['validation']['0']['overall']['continuous_to128'],
    continuous5=r['validation']['5']['overall']['continuous_to128'],
    continuous10=r['validation']['10']['overall']['continuous_to128']) for r in history])
  tsv('training.tsv',[dict(update=i+1,total_loss=v) for i,v in enumerate(state['losses'])])
  discordance = []
  for sigma in (0,5,10,15):
    before = {r['organism']:r for r in final['individuals'] if r['model']=='original' and r['sigma_degrees']==sigma}
    after = {r['organism']:r for r in final['individuals'] if r['model']=='finetuned' and r['sigma_degrees']==sigma}
    for i in before:
      assert (before[i]['phi'],before[i]['seed_position'])==(after[i]['phi'],after[i]['seed_position'])
    b = np.array([before[i]['continuous_to128'] for i in range(64)])
    a = np.array([after[i]['continuous_to128'] for i in range(64)])
    discordance.append(dict(sigma_degrees=sigma,both_success=int((a&b).sum()),
      original_only=int((b&~a).sum()),finetuned_only=int((a&~b).sum()),neither=int((~a&~b).sum()),
      net_success_change=int(a.sum()-b.sum())))
  tsv('paired_outcomes.tsv',discordance)
  fig,axes = plt.subplots(1,2,figsize=(11,4.3),constrained_layout=True)
  for sigma,color in zip(('0','5','10'),('#444444','#0072b2','#009e73')):
    axes[0].plot([r['update'] for r in history],
      [r['validation'][sigma]['overall']['continuous_to128'] for r in history],
      'o-',label=f'σ={sigma}°',color=color,ms=4)
  axes[0].axvline(best['update'],color='#9c3587',ls=':',label=f'gewählt: Update {best["update"]}')
  axes[0].set(title='Feste Validierung · 32 Starts je σ',xlabel='Neue Adam-Updates',ylabel='Durchgehend exakt bis t=128',ylim=(0,34))
  axes[0].legend(fontsize=9)
  for i,(name,label,color) in enumerate((('original','Original B','#777777'),('finetuned','Langes Fenster','#9c3587'))):
    x = np.arange(4)+(i-.5)*.34
    y = [results[name][str(sigma)]['overall']['continuous_to128'] for sigma in (0,5,10,15)]
    bars = axes[1].bar(x,y,width=.32,color=color,label=label)
    for bar,value in zip(bars,y):
      axes[1].text(bar.get_x()+bar.get_width()/2,value+.6,str(value),ha='center',va='bottom',fontsize=9)
  axes[1].set_xticks(np.arange(4))
  axes[1].set_xticklabels(('0°','5°','10°','15°'))
  axes[1].set(title='Neuer gepaarter Test · 64 Starts je σ',xlabel='SD des eingefrorenen Winkelrauschens',ylabel='Durchgehend exakt bis t=128',ylim=(0,71))
  axes[1].legend(fontsize=9)
  for ax in axes:
    ax.grid(axis='y',alpha=.2)
  fig.suptitle(f'Ein Ausgangsnetz · {end} Updates · BPTT bis128 · gewählter Checkpoint: Update {best["update"]}',fontsize=12)
  fig.savefig(ROOT/'paired_robustness.png',dpi=150,facecolor='white')
  plt.close(fig)
  timing = dict(audit_seconds=audit['elapsed_seconds'],discarded_dry_updates=3,
    dry_seconds_included_in_audit=audit['dry_seconds'],regular_updates=end,
    update_wall_seconds=state['train_seconds'],
    training_process_wall_seconds_approx=12,training_log_birth_unix_seconds=1795093820,
    training_complete_mtime_unix_seconds=1795093832,
    process_timing_method='Server stat %W for train.log to stat %Y for phase_100.json; ~1s resolution, includes startup/capture/validation/output.',
    final_test_seconds=final['elapsed_seconds'],validation_trajectories=len(history)*3*32,final_test_trajectories=512,
    gpu='physical GPU1, GTX TITAN X',torch_training='2.5.1+cu118',numpy_training='2.5.4',sequential=True)
  (ROOT/'timing.json').write_text(json.dumps(timing,indent=2)+'\n',encoding='utf-8')
  (ROOT/'verification.json').write_text(json.dumps(dict(passed=True,checkpoint_hashes=True,
    source_copy_hashes=True,predeclared_selection=True,actual_optimizer_updates=end,
    frozen_unused_angle_row_unchanged=True,paired_final_inputs=True,recounted_individual_outcomes=True),indent=2)+'\n',encoding='utf-8')
  rows = []
  for sigma in (0,5,10,15):
    b = results['original'][str(sigma)]['overall']
    a = results['finetuned'][str(sigma)]['overall']
    rows.append([f'{sigma}°',f"{b['formed48']} → {a['formed48']}",
      f"{b['continuous_to128']} → {a['continuous_to128']}",f"{b['exact128']} → {a['exact128']}",
      f"{b['mean_errors128']:.5g} → {a['mean_errors128']:.5g}",
      f"{b['max_errors128']} → {a['max_errors128']}",
      f"{b['mean_soft_iou128']:.6f} → {a['mean_soft_iou128']:.6f}"])
  lines = ['# Task17: längere Supervision verbessert die beobachtete Formerhaltung','',
    '**Der kurze Pilot erreicht einen beobachteten Robustheitsgewinn bei geringem Winkelrauschen.** Nach100 Updates mit vollständigem Gradientenpfad bis128 steigt im einmaligen unabhängigen gepaarten Test die durchgehende5°-Erhaltung von41/64 auf52/64; bei0° bleiben beide Modelle in64/64 Starts exakt.10° steigt von3/64 auf17/64. Das ist eine Verbesserung der geforderten pixelgenauen Erhaltung, nicht allein der Soft-IoU. Die verbleibenden Fehlschläge schließen eine vollständig robuste Lösung weiterhin aus.','',
    '## Festgelegter Eingriff und Auswahl','',
    'Ausgangspunkt war ausschließlich das originale Task11-B-Modell aus Task14/16. Der400er-Zustand von Task16 und dessen200er-Kandidat wurden nicht zum Training verwendet. Ein Nachtrainingsarm, frischer Adam, LR0,0001, Batch8, Clip1. Architektur, h-Anfangszustand, vorgegebene vier F-Posen und die Winkelrauschmischung25%0°/50%5°/25%10° bleiben wie in Task16. Alle576 Winkel einschließlich Seed bleiben unverändert.','',
    'Einzige Änderung des Morphologieziels:0,5×Mittel der Losses bei32,36,40,44,48 plus0,5×Mittel bei64,80,96,112,128. Jede Gruppe ist separat gemittelt. Verwendet wurden alle fünf späten Zeiten und volles BPTT über alle128 Schritte, ohne Detach, No-Grad-Zwischenstück, Snapshot-Unterauswahl oder Batchreduktion. Keine zusätzlichen Winkel-/h-Verluste.','',
    'Die Quelle beiUpdate0 ist verpflichtender Kandidat. Vorab festgelegt: Kandidaten ohne0°-Regression der durchgehenden Validierungserhaltung, dann5°-Erhaltung maximieren, dann10°-Erhaltung, dann frühe5°-/10°-Formation, dann frühere Updates. Die festen32er-Validierungskohorten sind von Training und finalem Test getrennt.','',
    table(['Update','Mean Gesamt-Loss letzte50','Früh-Loss letzter Batch','Spät-Loss letzter Batch',
      '0° Bildung / erhalten','5° Bildung / erhalten','10° Bildung / erhalten','0°-Gate'],
      [[r['update'],f"{r['mean_loss_last50']:.6g}" if r.get('mean_loss_last50') is not None else None,
        f"{r['early_loss']:.6g}" if r.get('early_loss') is not None else None,
        f"{r['late_loss']:.6g}" if r.get('late_loss') is not None else None,
        *[f"{r['validation'][s]['overall']['formed48']} / {r['validation'][s]['overall']['continuous_to128']}" for s in ('0','5','10')],
        'zulässig' if score(r,history[0])[0]>=0 else 'nicht zulässig'] for r in history]),'',
    f"Jeweils32 Starts, acht jeφ. Die Regel wählt Update{best['update']}; keine0°-Regression und deutliche Verbesserung gegenüber Quelle0 bei5° und10°. Die Auswahl und der Trainingsstopp wurden vor dem unabhängigen Test in `pilot_decision.json` festgehalten. Der geplante100er-Pilot wurde nicht automatisch auf200 erweitert. Der vorab gesetzte Sicherheitsstopp bei50 (mehr als8/32 Verlust bei0°) trat nicht ein.",'',
    '## Neuer gepaarter Kurztest bis128','',
    'Einmal64 neue Starts,16 jeφ, mit denselben h-Feldern, Seedorten, φ und standardnormalen Winkelstörfeldern für Original und gewählten Kandidaten sowie alleσ. Die Testdaten aus Task15/16 wurden nicht verwendet. Alle Erfolgsnenner der folgenden Tabelle sind64.','',
    table(['σ (SD)','Formation ≤48: Original → neu','Durchgehend bis128: Original → neu',
      'Exakt128: Original → neu','Endfehler Mittel: Original → neu','Endfehler Max: Original → neu',
      'End-Soft-IoU: Original → neu'],rows),'',
    'Bei5° ist die frühe Formation mit56 statt58 Starts etwas schwächer. Nach erster Bildung fallen aber nur4 statt17 Starts aus. Die bedingte Erhaltung der früh gebildeten F steigt damit von41/58 auf52/56, während der primäre unbedingte Erfolg von41/64 auf52/64 steigt (+17,2Prozentpunkte). Das zeigt die wichtige Trennung zwischen bloßer Bildung und anschließender Erhaltung. Es bleiben bei5° zwölf von64 Starts ohne durchgehend korrekte frühe Form; der Fehler wurde somit nicht vollständig behoben.','',
    table(['σ','Beide erhalten','Nur Original erhalten','Nur Kandidat erhalten','Keines erhalten','Nettoänderung'],
      [[r[k] for k in ('sigma_degrees','both_success','original_only','finetuned_only','neither','net_success_change')] for r in discordance]),'',
    'Die Gewinne und Verluste sind pro Start gepaart, nicht aus zwei verschiedenen Rauschkohorten abgeleitet.15° war nicht trainierte Extrapolation und bleibt mit2/64 Erhaltung schwach. Höhere Soft-IoU oder Endexaktheit werden nicht als durchgehender Erfolg umgedeutet.','',
    '### Ausfälle und Erholung','',
    table(['Modell','σ','Früh gebildet','Nach Bildung ausgefallen','Erholt','Median erste Bildung',
      'Median erster Fehler','Falsche exakte Pose irgendwann'],
      [[name,sigma,r['overall']['formed48'],r['overall']['failed_after_formation'],r['overall']['recovered'],
        r['overall']['first_exact_median'],r['overall']['first_failure_median'],r['overall']['wrong_pose_exact_ever']]
        for name,cases in results.items() for sigma,r in cases.items()]),'',
    'Bildungsmediane beziehen sich auf alle bis128 irgendwann exakt gebildeten Starts, frühe Formation separat auf≤48. Erster Verlust wird ab der allerersten Exaktheit gezählt. Eine spätere Erholung löscht diesen Fehler nicht. Endfehler und Soft-IoU werden bei128 gemessen. Nicht beobachtete Ereignisse stehen als—bzw. in den individuellen Daten als−1.','',
    '### Ergebnisse je vorgeschriebener Pose','',
    table(['σ','φ','Original: Bildung / erhalten / Endexakt','Langes Fenster: Bildung / erhalten / Endexakt'],
      [[sigma,phi,*[' / '.join(str(results[name][str(sigma)]['per_phi'][str(phi)][key])
        for key in ('formed48','continuous_to128','exact128')) for name in ('original','finetuned')]]
        for sigma in (0,5,10,15) for phi in (0,90,180,270)]),'',
    'Jeweils16 Starts pro Gruppe. Es wird strikt die durchφ vorgegebene seed-relative Pose geprüft, niemals die beste nachträglich gewählte Orientierung. Die kleinen Posegruppen sind keine unabhängigen Trainingsreplikate und erlauben keine belastbare allgemeine Aussage über Orientierungsasymmetrie.','',
    '## Audit und tatsächlicher Aufwand','',
    f"Quellhash, striktes B-Laden, bitgleiche verrauschte Winkel über128 Schritte, gemeinsamer C4-Schritt und Torusmaskenrotation bestanden. Beiσ0 stimmt der48er-Rollout bitgenau mit dem Archivmodell überein. Der Loss bei t=128 allein ist an das anfängliche h angeschlossen (Gradientennorm {audit['late_gradient']['initial_h_gradient_norm']:.6g}); die h-Ausgangszeilen erhalten Gradienten der Norm {audit['late_gradient']['h_update_gradient_norm']:.6g}, die unbenutzte Winkelausgangszeile exakt keine. Der späte Loss besitzt `requires_grad=True`. Das prüft den tatsächlich durchgängigen langen Gradientenpfad.",'',
    f"Drei verworfene Dry-Updates: {audit['dry_seconds']:.3f}s, {audit['seconds_per_update']:.5f}s/Update, CUDA-Peak {audit['peak_allocated_mib']:.1f}MiB. Die Freigabegrenzen lagen vorab bei0,5s/Update und9000MiB. Batch8 und alle späten Snapshots konnten unverändert bleiben. Graph-Warmup/Capture setzen Quellgewichte, Adam-Momente und Schrittzähler vollständig zurück; sie zählen nicht als reguläre Updates.",'',
    f"Audit einschließlich Dry-Run und Setup: {audit['elapsed_seconds']:.3f}s. Reguläre{end} Updates: {state['train_seconds']:.3f}s gemessene Update-Walltime. Gesamter Trainingsprozess inklusive Initialisierung, Capture, Validierungen und Ausgabe: etwa12s, aus serverseitiger Log-Erstellung bis Abschlussdatei rekonstruiert (ca.1s-Auflösung). Finaler Test: {final['elapsed_seconds']:.3f}s für512 kurze Trajektorien. Validierung: {len(history)*3*32} Trajektorien, im Trainingsprozess enthalten. Dies sind Walltimes serieller GPU-Nutzung, keine profilerbasierten reinen Kernelzeiten.",'',
    f"Training: {end*8} Beispiele, σ0°/5°/10° tatsächlich{state['mix_counts']}; Posen jeweils{state['pose_counts']}. Smoke175710, Training175720, Validierung175730, Test175740; separate Posestreams jeweils+2000000, Winkelstandardnormalfelder+2, Mischungsstream+3. Alle vier für das Training verwendeten RNG-Zustände sowie Adam und Historie liegen im Fortsetzungszustand. Es wurde keine Fortsetzung ausgeführt.",'',
    f"Quelle SHA-256 `{SHA}`. Gewählter Checkpoint `best.pt`, Update{best['update']}, SHA-256 `{read('hashes.json')['best.pt']}`. Die CPU-Konsistenzprüfung kontrolliert Quell-/Checkpointhashes, Auswahl, tatsächliche Optimizerupdates, unveränderte unbenutzte Winkelzeile, gepaarte Testeingaben und die individuellen Erfolgszahlen. `manifest.sha256` sichert alle gelieferten Ein-/Ausgabedateien einschließlich Code und Aufgabenhash. Es werden dabei keine zusätzlichen Trajektorien simuliert.",'',
    '## Interpretation und Grenzen','',
    'Die Hypothese längerer zeitlicher Beaufsichtigung wird in diesem kurzen Fine-Tuning-Pilot durch bessere durchgehende Erhaltung bei5° unterstützt. Die saubere0°-Leistung bleibt erhalten. Der Effekt ist jedoch unvollständig und für15° nur gering; weder eine vollständig winkelrobuste Lösung noch eine neue Langzeit-Stabilitätsgarantie wurde erreicht.','',
    'Es wurde ein einziges Ausgangsnetz nachtrainiert. Gegenüber Task16 unterscheiden sich neben dem Supervisionsfenster auch Pilotbudget und Zufallsstreams; es gibt keinen neuen, gleichzeitig gepaarten Trainingsarm mit kurzem Fenster. Der Original-vs-Kandidat-Test belegt deshalb den beobachteten Nutzen dieser Intervention, isoliert aber nicht abschließend deren Ursache. Insbesondere ist eine Attraktoränderung eine mögliche Erklärung, kein gemessener oder bewiesener Mechanismus.','',
    't=128 ist zugleich das späteste beaufsichtigte Zeitfenster und der Testhorizont. Generalisierung über neue Rauschfelder wurde geprüft, zeitliche Extrapolation über128 dagegen nicht. Keine Aussage über512/4096, Regeneration, dynamische Winkel oder allgemeine Erfolgswahrscheinlichkeit unabhängig trainierter Netze.','',
    '**Nach100 Updates und genau einem unabhängigen gepaarten Kurztest wurde vollständig gestoppt.** Kein Neutraining, keine zweite Replikation, Hyperparametersuche, weitere Checkpointauswahl oder16D-/Spektralanalyse. Der optionale gespeicherte Task16-Kandidat wurde zur Kostenbegrenzung nicht zusätzlich evaluiert.','',
    '![Validierung und gepaarter Kurztest](paired_robustness.png)','']
  (ROOT/'ERGEBNISSE.md').write_text('\n'.join(lines),encoding='utf-8')
  print('One figure, compact results and CPU consistency verification written; no new simulations.')


if __name__=='__main__':
  main()
