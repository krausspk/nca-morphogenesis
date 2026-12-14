"""CPU-only consistency checks, complete compact tables and one figure."""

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
  history,best,final,audit = [read(p) for p in ('history.json','best.json','final_test.json','audit.json')]
  gate = read('pilot_decision.json')
  end = final['total_updates']
  first_end = 200 if gate['safety_stop'] else 400
  phases = [read(f'phase_{first_end}.json')]
  if gate['continue']:
    phases.append(read('phase_800.json'))
  selection = read('selection.json')
  assert best==max(history,key=lambda row:score(row,history[0]))
  assert selection['selected_update']==best['update']==final['selected_update']
  assert not gate['continue'] and not gate['qualifying_updates']
  assert selection['finalized_before_test']
  assert hashlib.sha256((ROOT/'source_B.pt').read_bytes()).hexdigest()==SHA
  for name,entry in read('provenance.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==entry['sha256']
  for name,digest in read('hashes.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
  source = torch.load(ROOT/'source_B.pt',map_location='cpu',weights_only=True)
  states = {}
  for update in [0,*[r['update'] for r in history[1:]]]:
    state = torch.load(ROOT/f'state_{update}.pt',map_location='cpu',weights_only=False)
    assert state['update']==update and len(state['losses'])==update
    assert state['pose_counts']==[update*2]*4 and sum(state['mix_counts'])==update*8
    assert state['optimizer']['param_groups'][0]['lr']==.0001
    assert all(int(s['step'])==update for s in state['optimizer']['state'].values())
    assert all(torch.equal(state['model'][name][16],source[name][16]) for name in ('update.2.weight','update.2.bias'))
    states[update] = state
  assert read('initial.json')['optimizer_step']==0 and read('initial.json')['optimizer_moments_zero']
  for name,digest in read('state_hashes.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
  assert all(int(s['step'])==0 and int(s['exp_avg'].count_nonzero())==0 and int(s['exp_avg_sq'].count_nonzero())==0 for s in states[0]['optimizer']['state'].values())
  assert all(torch.equal(states[0]['model'][k],v) for k,v in source.items())
  data = final['results']
  inputs = data['source']['0']['paired_input_hashes']
  raw = final['individuals']
  for model,cases in data.items():
    for sigma,r in cases.items():
      assert r['steps']==256 and r['angles_bitwise_frozen_all_steps'] and r['paired_input_hashes']==inputs
      rows = [v for v in raw if v['model']==model and str(v['sigma_degrees'])==sigma]
      assert len(rows)==64
      for phi in ('all','0','90','180','270'):
        group = rows if phi=='all' else [v for v in rows if v['phi']==int(phi)]
        a = r['overall'] if phi=='all' else r['per_phi'][phi]
        assert len(group)==a['samples'] and sum(v['formed48'] for v in group)==a['formed48']
        for horizon in (128,256):
          assert sum(v[f'continuous_to{horizon}'] for v in group)==a[f'continuous_to{horizon}']
          assert sum(v[f'errors{horizon}']==0 for v in group)==a[f'exact{horizon}']
          assert sum(0<=v['first_failure']<=horizon for v in group)==a[f'failed_after_formation{horizon}']
      assert all(not v['continuous_to256'] or v['continuous_to128'] for v in rows)
  val_rows = []
  for row in history:
    for sigma,r in row['validation'].items():
      for phi,a in [('all',r['overall']),*r['per_phi'].items()]:
        val_rows.append(dict(update=row['update'],sigma=int(sigma),phi=phi,
          source_candidate=row['source_candidate'],eligible=score(row,history[0])[0]>=0,**a))
  tsv('validation.tsv',val_rows)
  tsv('history.tsv',[dict(update=r['update'],mean_total_loss_last100=r.get('mean_loss_last100'),
    early_loss_last_batch=r.get('early_loss'),late_loss_last_batch=r.get('late_loss'),
    cumulative_update_seconds=r.get('train_seconds',0),
    continuous0=r['validation']['0']['overall']['continuous_to128'],
    continuous5=r['validation']['5']['overall']['continuous_to128'],
    continuous10=r['validation']['10']['overall']['continuous_to128'],eligible=score(r,history[0])[0]>=0) for r in history])
  summary = []
  for model,cases in data.items():
    for sigma,r in cases.items():
      for phi,a in [('all',r['overall']),*r['per_phi'].items()]:
        summary.append(dict(model=model,sigma=int(sigma),phi=phi,**a))
  tsv('final_summary.tsv',summary)
  tsv('test_organisms.tsv',raw)
  pairs = []
  for sigma in (0,5,10,15):
    source_rows = {r['organism']:r for r in raw if r['model']=='source' and r['sigma_degrees']==sigma}
    new_rows = {r['organism']:r for r in raw if r['model']=='continued' and r['sigma_degrees']==sigma}
    assert all((source_rows[i]['phi'],source_rows[i]['seed_position'])==(new_rows[i]['phi'],new_rows[i]['seed_position']) for i in range(64))
    for horizon in (128,256):
      a = np.array([source_rows[i][f'continuous_to{horizon}'] for i in range(64)])
      b = np.array([new_rows[i][f'continuous_to{horizon}'] for i in range(64)])
      pairs.append(dict(sigma=sigma,horizon=horizon,both_success=int((a&b).sum()),
        source_only=int((a&~b).sum()),continued_only=int((b&~a).sum()),neither=int((~a&~b).sum()),net_gain=int(b.sum()-a.sum())))
  tsv('paired_outcomes.tsv',pairs)
  losses = [r for r in raw if r['continuous_to128'] and not r['continuous_to256']]
  tsv('late_losses.tsv',losses)
  regressions = []
  for sigma in (0,5):
    for horizon in (128,256):
      src = {r['organism']:r for r in raw if r['model']=='source' and r['sigma_degrees']==sigma}
      new = {r['organism']:r for r in raw if r['model']=='continued' and r['sigma_degrees']==sigma}
      for i in range(64):
        if src[i][f'continuous_to{horizon}'] and not new[i][f'continuous_to{horizon}']:
          regressions.append(dict(sigma=sigma,horizon=horizon,organism=i,phi=src[i]['phi'],
            source_first=src[i]['first_exact'],new_first=new[i]['first_exact'],new_first_failure=new[i]['first_failure']))
  tsv('protected_regressions.tsv',regressions)
  fig,axes = plt.subplots(1,3,figsize=(14,4.2),constrained_layout=True)
  for sigma,color in zip(('0','5','10'),('#444444','#0072b2','#009e73')):
    axes[0].plot([r['update'] for r in history],
      [r['validation'][sigma]['overall']['continuous_to128'] for r in history],
      'o-',color=color,label=f'σ={sigma}°',ms=4)
  axes[0].axhline(16,color='#777777',ls=':',label='PhaseII:10° mindestens16')
  axes[0].set(title='Feste Validierung bis128',xlabel='Neue Task19-Updates',ylabel='Durchgehend exakt /32',ylim=(0,34))
  axes[0].legend(fontsize=8)
  for ax,horizon in zip(axes[1:],(128,256)):
    for i,(model,label,color) in enumerate((('source','Task18-Quelle','#777777'),('continued','Task19-Kandidat','#9c3587'))):
      y = [data[model][str(s)]['overall'][f'continuous_to{horizon}'] for s in (0,5,10,15)]
      bars = ax.bar(np.arange(4)+(i-.5)*.34,y,width=.32,color=color,label=label)
      for bar,value in zip(bars,y):
        ax.text(bar.get_x()+bar.get_width()/2,value+.5,str(value),ha='center',fontsize=9)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(('0°','5°','10°','15°'))
    ax.set(title=f'Gepaarter Test bis{horizon}',xlabel='SD des festen Winkelrauschens',ylabel='Durchgehend exakt /64',ylim=(0,71))
    ax.legend(fontsize=8)
  for ax in axes:
    ax.grid(axis='y',alpha=.2)
  fig.suptitle(f'{end} neue Updates · gewählt: Update{best["update"]} · Training nur bis t=128; Extrapolation bis t=256',fontsize=12)
  fig.savefig(ROOT/'paired_10deg.png',dpi=150,facecolor='white')
  plt.close(fig)
  timing = dict(audit_seconds=audit['elapsed_seconds'],dry_updates_discarded=3,
    dry_seconds_included_in_audit=audit['dry_seconds'],dry_seconds_per_update=audit['seconds_per_update'],
    peak_allocated_mib=audit['peak_allocated_mib'],regular_updates=end,
    stage1=phases[0],stage2=phases[1] if len(phases)>1 else None,total_update_wall_seconds=phases[-1]['train_seconds'],
    training_process_seconds=sum(p['stage_process_seconds'] for p in phases),
    final_test_seconds=final['elapsed_seconds'],validation_trajectories=len(history)*3*32,
    final_trajectories=512,train_horizon=128,test_horizon=256,sequential=True,
    gpu='physical GPU1 GTX TITAN X',torch_training='2.5.1+cu118',numpy_training='2.5.4')
  (ROOT/'timing.json').write_text(json.dumps(timing,indent=2)+'\n',encoding='utf-8')
  checks = dict(passed=True,source_and_checkpoint_hashes=True,predeclared_selection=True,
    fresh_adam_step0=True,phase2_started=gate['continue'],
    optimizer_updates=end,paired_inputs=True,individual_metrics_recounted=True,
    frozen_angle_output_row_unchanged=True,selection_before_test=True)
  (ROOT/'verification.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
  text_report(history,best,final,data,pairs,losses,regressions,audit,timing,states)
  print('One figure, complete compact tables and CPU consistency checks written.')


def text_report(history,best,final,data,pairs,losses,regressions,audit,timing,states):
  metric = lambda model,sigma:data[model][str(sigma)]['overall']
  lines = ['# Task19: gezieltes10°-Nachtraining erreicht das primäre Ziel nicht','',
    '**Kein beobachteter Zugewinn der durchgehenden10°-Erhaltung bis256:** Die Task18-Quelle erreicht auf den neuen gepaarten Starts22/64, der vorab gewählte Task19-Kandidat21/64. Bis128 verbessert sich die Erhaltung zwar23→26/64; danach verliert der Kandidat fünf zuvor erhaltene Formen, die Quelle eine. Höhere Soft-IoU und bessere frühe Formation sind daher kein Erfolg im primären Stabilitätskriterium.','',
    'Bei0° bleiben beide Modelle64/64 durchgehend exakt. Bei5° verbessert sich die Gesamterhaltung bis256 von53/64 auf57/64; zwei zuvor erfolgreiche Starts der Quelle scheitern jedoch beim Kandidaten. Die geschützte Leistung ist somit auf diesem Test insgesamt erhalten, aber nicht für jedes individuelle5°-Beispiel.','',
    '## Neuer Vorher/Nachher-Test auf denselben Starts','',
    'Je64 neue Starts,16 jeφ, gekoppelte h-Felder, Seedorte,φ und standardnormale z-Felder über beide Modelle und alleσ. Quelle ist unverändertes Task18 best.pt. Die älteren Task18-Zahlen16/64 bei10° und60/64 bei5° gehören zu einer anderen Testkohorte; der gültige Vergleich hier lautet22→21 bzw.53→57. Alle Nenner sind64, sofern nicht ausdrücklich die frühe Formation als bedingter Nenner genannt wird.','',
    table(['σ (SD)','Formation≤48: Quelle → neu','Erhaltung128: Quelle → neu','Erhaltung256: Quelle → neu','Bedingte Erhaltung256'],
      [[f'{s}°',f"{metric('source',s)['formed48']} → {metric('continued',s)['formed48']}",
        f"{metric('source',s)['continuous_to128']} → {metric('continued',s)['continuous_to128']}",
        f"{metric('source',s)['continuous_to256']} → {metric('continued',s)['continuous_to256']}",
        f"{metric('source',s)['continuous_to256']}/{metric('source',s)['formed48']} → {metric('continued',s)['continuous_to256']}/{metric('continued',s)['formed48']}"] for s in (0,5,10,15)]),'',
    'Erhaltung verlangt: allererste exakte vorgegebene Pose≤48 und danach null Fehlerpixel in jedem Schritt bis zum jeweiligen Horizont. Eine Erholung löscht den ersten Fehler nicht. Die128er-Ergebnisse sind Präfixe derselben einmaligen256er-Trajektorien.15° ist nicht trainierte Extrapolation und beeinflusste keine Auswahl.','',
    table(['σ','bis t','Beide erhalten','Nur Quelle','Nur Kandidat','Keines','Netto'],
      [[r[k] for k in ('sigma','horizon','both_success','source_only','continued_only','neither','net_gain')] for r in pairs]),'',
    'Bei10° bis256 gewinnt der Kandidat drei zuvor erfolglose Starts und verliert vier zuvor erfolgreiche. Die Nettoänderung−1/64 ist klein und beweist keine allgemeine Verschlechterung über andere Trainingsläufe, erfüllt aber ausdrücklich nicht das Verbesserungsziel dieses Experiments.','',
    '## Extrapolation jenseits des Lossfensters','',
    table(['Modell','σ','Bis128 erhalten','Erster Verlust nach128','Bis256 erhalten'],
      [[model,s,metric(model,s)['continuous_to128'],metric(model,s)['continuous_to128']-metric(model,s)['continuous_to256'],metric(model,s)['continuous_to256']]
        for model in ('source','continued') for s in (0,5,10,15)]),'',
    'Der Kandidat verliert nach128 bei5° eine, bei10° fünf und bei15° vier zuvor durchgehend exakte Formen. Bei10° sind das5/26 zuvor erhaltene Starts; die Quelle verliert1/23. Späte Verluste tragen damit wesentlich zum Scheitern des primären10°-Ziels bei. Dies ist begrenzte zeitliche Extrapolation trotz besserer Passung im beaufsichtigten Fenster, kein Nachweis robuster Langzeitstabilität. Alle ersten Verluste dieser Klasse stehen in `late_losses.tsv`.','',
    table(['Modell','σ','t','Endexakt /64','Mittlere Fehlpixel','Maximale Fehlpixel','Mittlere Soft-IoU','Minimale Soft-IoU'],
      [[model,s,h,metric(model,s)[f'exact{h}'],f"{metric(model,s)[f'mean_errors{h}']:.6g}",metric(model,s)[f'max_errors{h}'],
        f"{metric(model,s)[f'mean_soft_iou{h}']:.6f}",f"{metric(model,s)[f'min_soft_iou{h}']:.6f}"] for model in ('source','continued') for s in (0,5,10,15) for h in (128,256)]),'',
    'Besonders bei10° bis256: mittlere Soft-IoU0,916185→0,937908 und mittlere Endfehler1,875→1,265625 verbessern sich, die strenge Erhaltung22→21/64 aber nicht. Endexaktheit25→27/64 ist ebenfalls kein Ersatz für ununterbrochene Exaktheit.','',
    '## Schutz von0° und5° und einzelne Regressionsfälle','',
    'Auf der festen Validierung wurde jeder neue Kandidat mit0°≠32/32 oder5° unter der Quellzahl30/32 ausgeschlossen. Im unabhängigen Test hat0° keinerlei diskordante Verluste. Bei5° stehen bis256 sechs individuellen Gewinnen zwei Verlusten gegenüber. Die zwei Verluste sind trotz netto besserer Quote ausdrücklich zu nennen.','',
    table(['σ','Horizont','Organismus','φ','Quelle: erste Form','Kandidat: erste Form','Kandidat: erster Fehler'],
      [[r[k] for k in ('sigma','horizon','organism','phi','source_first','new_first','new_first_failure')] for r in regressions]),'',
    'Mehrfach gelistete Organismen beziehen sich auf unterschiedliche Horizonte. Vollständige Paardaten und Ereignisse: `protected_regressions.tsv`, `paired_outcomes.tsv`, `test_organisms.tsv`.','',
    '## Auswahl und Laufentscheidung vor dem Test','',
    'Quelle0 ist obligatorischer Kandidat. Rangfolge unter zulässigen neuen Kandidaten:10° durchgehend bis128, dann5° durchgehend, dann10°-Formation≤48, dann früherer Trainingsupdate. Regeln und Seeds wurden vor der Optimierung in `criteria.json` gespeichert.','',
    table(['Neue Updates','Mean Loss letzte100','0° Formation / erhalten128','5° Formation / erhalten128','10° Formation / erhalten128','Zulässig'],
      [[r['update'],f"{r['mean_loss_last100']:.6g}" if r.get('mean_loss_last100') is not None else None,
        *[f"{r['validation'][s]['overall']['formed48']} / {r['validation'][s]['overall']['continuous_to128']}" for s in ('0','5','10')],
        'ja' if score(r,history[0])[0]>=0 else 'nein'] for r in history]),'',
    'Die neue feste Validierung ergibt bei Quelle0 zehn Grad7/32 und fünf Grad30/32. Die historische Task18-Validierung13/32 bei10° nutzte andere Starts. Der absolute, vorab festgelegte Fortsetzungsgrenzwert16/32 wurde nicht nachträglich an die neue Ausgangsquote angepasst.','',
    'Das200er-Sicherheitsgate ist bestanden (0°32/32≥28). Nach400 besteht der letzte Zustand auch die ersten PhaseII-Bedingungen (0°32/32≥31 und5°30/32≥29). Die zusätzliche erforderliche Bedingung eines zulässigen neuen Checkpoints mit10°≥16/32 scheitert: Maximum12/32. Daher kein PhaseII-Training und insgesamt400 neue Updates. `pilot_decision.json` dokumentiert dies vor dem finalen Test.','',
    f"Update200 und400 sind zulässig und erreichen beide10°12/32 sowie5°30/32. Das vorab definierte dritte Kriterium wählt Update{best['update']}:24 statt18 frühe10°-Formationen. Update100 und300 verletzen den5°-Schutz. Auswahl und Checkpointhash wurden vor der einmaligen Testkohorte in `selection.json` festgeschrieben. Nach dem negativen256er-Ergebnis wurde kein Checkpoint ausgetauscht.",'',
    '### Trend oder Sättigung?','',
    'Die10°-Validierungserhaltung steigt von7/32 der Quelle auf9/32 bei100 und12/32 bei200. Danach12→11→12/32: kein klarer weiterer Aufwärtstrend der strengen Zielgröße. Gleichzeitig steigt die10°-Soft-IoU von0,9418 bei200 auf0,9522 bei300, während die Erhaltung12→11 sinkt. Bei400 beträgt die Soft-IoU0,9621, ohne Überschreiten des Erhaltungsplateaus12/32. Der sinkende Trainingsloss allein rechtfertigt daher keine Fortsetzung.','',
    'Das spricht für eine Sättigung dieses kurzen Fine-Tuning-Protokolls und weiterhin begrenzte zeitliche Robustheit. Es beweist nicht, dass Neutraining von Grund auf erforderlich oder überlegen wäre; das wurde nicht verglichen. Eine solche Aussage wäre aus einem einzigen Fortsetzungslauf nicht ableitbar. Es wurde kein neues Experiment angeschlossen.','',
    '## Ereignisse und vier vorgegebene Posen','',
    table(['Modell','σ','Median erste Form','Ausfälle≤128 / ≤256','Erholt≤128 / ≤256','Median erster Fehler≤128 / ≤256','Falsche exakte Pose irgendwann'],
      [[model,s,metric(model,s)['first_exact_median'],f"{metric(model,s)['failed_after_formation128']} / {metric(model,s)['failed_after_formation256']}",
        f"{metric(model,s)['recovered128']} / {metric(model,s)['recovered256']}",
        f"{metric(model,s)['first_failure_median128']} / {metric(model,s)['first_failure_median256']}",metric(model,s)['wrong_pose_exact_ever']]
        for model in ('source','continued') for s in (0,5,10,15)]),'',
    'Bildungsmediane umfassen alle irgendwann bis256 exakten Formen, die frühe Erfolgsquote separat nur≤48. Ausfälle/Erholungen zählen auch spät gebildete Formen und lassen sich deshalb nicht einfach von der frühen Formation abziehen. Nicht beobachtet ist None/—bzw.−1 in den Einzelereignissen. Fehlermediane gelten nur unter den tatsächlich ausgefallenen Starts.','',
    table(['σ','φ','Frühbildung: Quelle → neu','Erhaltung128: Quelle → neu','Erhaltung256: Quelle → neu'],
      [[s,phi,*[f"{data['source'][str(s)]['per_phi'][str(phi)][k]} → {data['continued'][str(s)]['per_phi'][str(phi)][k]}" for k in ('formed48','continuous_to128','continuous_to256')]] for s in (0,5,10,15) for phi in (0,90,180,270)]),'',
    'Je16 Starts pro Posegruppe. Andere Orientierungen zählen niemals als Erfolg. Alle Endfehler-/IoU-/Ereignismaße jeσ undφ stehen in `final_summary.tsv`. Die kleinen Gruppen erlauben keine allgemeine Aussage über Orientierungsasymmetrie oder Erfolgsraten unabhängig trainierter Netze.','',
    '## Audit, Herkunft und tatsächlicher Aufwand','',
    f"Quellhash `{SHA}` vor Verwendung geprüft. B-Variante, striktes Laden, statische verrauschte Winkel über128 Schritte, C4-/Torusmasken, bitgleicher Regelabgleich und voller128er-Gradientenpfad bestanden. Gradient zum anfänglichen h:{audit['late_gradient']['initial_h_gradient_norm']:.6g}; h-Ausgangszeilen:{audit['late_gradient']['h_update_gradient_norm']:.6g}; unbenutzte Winkelzeile exakt null. Im Test blieben alle576 Winkel nach jedem Schritt bis256 bitgenau unverändert. Modell, Masken und Loss sind unveränderte Task18-Implementierungen.",'',
    f"Drei verworfene Dry-Updates:{audit['dry_seconds']:.3f}s, {audit['seconds_per_update']:.5f}s/Update, CUDA-Peak{audit['peak_allocated_mib']:.1f}MiB. Vorab gesetzte Schutzgrenzen0,2s/Update und1024MiB eingehalten. Audit samt Dry/Setup:{audit['elapsed_seconds']:.3f}s. Reguläre{final['total_updates']} Update-Walltime:{timing['total_update_wall_seconds']:.3f}s; gesamter Trainingsprozess inklusive Setup/Validierung/Ausgabe:{timing['training_process_seconds']:.3f}s. Finaler Test:{final['elapsed_seconds']:.3f}s für512 kurze Trajektorien. Validierung:{timing['validation_trajectories']} Trajektorien bis128. Serielle zugewiesene GPU1; keine reinen Kernelzeiten behauptet.",'',
    f"Tatsächliche3200 Trainingsbeispiele nachσ0°/5°/10°:{states[400]['mix_counts']}, Posen jeweils800. Feste Mischung20%/30%/50% und LR0,0001 wurden nicht geändert. Frischer Adam zu Beginn, tatsächlich Schritt0/100/200/300/400 geprüft; keine Übernahme der Task18-Momente. Graph-Warmups/Capture werden vollständig zurückgesetzt. Alle vier verwendeten RNG-Streams und Adam-Momente liegen in den hashgeprüften Zuständen abUpdate0. Es wurde kein Resume oder zweiter Arm ausgeführt.",'',
    'Getrennte Streams: Audit195710, Training195720, Validierung195730, Test195740; Pose jeweils+2000000, z+2, Mischung+3. Kein Task18-Validierungs-/Testset wurde zur Auswahl benutzt. Gleiche neue Finalinputs über Modelle undσ wurden mit SHA-256 dokumentiert und CPU-seitig gepaart geprüft.','',
    f"Gewähltes `best.pt` nach{best['update']} neuen Task19-Updates SHA-256 `{read('hashes.json')['best.pt']}`. `state_hashes.json` und `hashes.json` sichern Zwischen-/Quell-/Bestzustände; `manifest.sha256` die gelieferten Ein-/Ausgaben. Die CPU-Prüfung kontrolliert Quellen, Optimizerzähler/LR, Quelle0-Nullmomente, Auswahlregel, eingefrorene unbenutzte Ausgangszeile und individuelle Erfolgszahlen. Ergebnis:`verification.json`. Alte Task11–18-Dateien bleiben unangetastet.",'',
    '## Antworten auf die Abschlussfragen','',
    '1. **10° bis256 verbessert?** Nein:22→21/64 auf genau denselben Starts, trotz23→26/64 bis128 und besserer mittlerer Endqualität.','2. **0°/5° bewahrt?**0° ja,64/64.5° insgesamt verbessert53→57/64, aber zwei individuell erfolgreiche Quellenstarts regressieren.','3. **Verluste nach128?** Ja: Kandidat bei10° fünf von26 zuvor erhaltenen Starts, Quelle einer von23; bei5° ein neuer später Verlust, bei15° vier.','4. **Weiterer Trend?** Strenge10°-Validierung nach200 weitgehend auf12/32 gesättigt. Kein Grund für automatische Fortsetzung und kein Beweis, dass Neutraining notwendig wäre.','',
    '**Nach400 neuen Updates, fester Checkpointwahl und einem gepaarten256er-Test vollständig gestoppt.** Keine zweite Stufe, Nachtests, Reparatur, Hyperparametersuche, neue Forschungsaufgabe oder512er-/4096er-Simulation. Die Schlussfolgerung gilt für dieses eine bereits gelernte Netz und diese Verteilungen/Horizonte.','',
    '![10°-Validierung und zeitliche Erhaltung](paired_10deg.png)','']
  (ROOT/'ERGEBNISSE.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
  main()

