"""Verify saved results and report both new initializations without GPU simulation."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiment import RUNS,score


ROOT = Path(__file__).resolve().parent


def read(path):
  return json.loads((ROOT/path).read_text(encoding='utf-8'))


def tsv(path,rows,columns=None):
  keys = columns or list(dict.fromkeys(key for row in rows for key in row))
  with (ROOT/path).open('w',newline='',encoding='utf-8') as f:
    writer = csv.DictWriter(f,keys,delimiter='\t')
    writer.writeheader()
    writer.writerows(rows)


def table(headers,rows):
  return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|',
    *['| '+' | '.join('—' if x is None else str(x) for x in row)+' |' for row in rows]])


def digest(weights):
  return hashlib.sha256(b''.join(v.numpy().tobytes() for v in weights.values())).hexdigest()


def main():
  audit,decisions,selection,final = [read(p) for p in ('audit.json','stage_decisions.json','selection.json','final_test.json')]
  assert audit['passed'] and audit['proceed'] and audit['reference_weights_never_loaded_for_training']
  for name,item in read('provenance.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==item['sha256']
  reference = read('reference_F_Task20.json')
  reference_protocol = read('reference_F_protocol.json')
  histories,best,initials,ends = {},{},{},{}
  all_validation,all_history = [],[]
  common_validation_inputs = None
  total_process_seconds,total_update_seconds,total_updates = 0.,0.,0
  for run in RUNS:
    path = Path('runs')/run
    histories[run] = read(path/'history.json')
    best[run] = read(path/'best.json')
    end = selection['runs'][run]['total_updates']
    assert end==(4000 if decisions[run]['continue_to4000'] else 2000)
    assert best[run]==max(histories[run],key=lambda row:score(row,run))
    assert selection['runs'][run]['update']==best[run]['update']
    assert selection['runs'][run]['target_eligible']==(best[run]['validation']['0']['overall']['continuous_to128']==32)
    initials[run] = torch.load(ROOT/path/'init.pt',map_location='cpu',weights_only=True)
    assert digest(initials[run])==audit['initializations'][run]['weights_sha256']
    assert digest(initials[run])==reference_protocol['initializations'][run]['weights_sha256']
    for name,value in read(path/'hashes.json').items():
      assert hashlib.sha256((ROOT/path/name).read_bytes()).hexdigest()==value
    formed_gate = [r['update'] for r in histories[run] if r['update']<=2000 and
      r['validation']['0']['overall']['formed48']>=8 and r['validation']['5']['overall']['formed48']>=1]
    assert formed_gate==decisions[run]['qualifying_updates']
    for update in range(0,end+1,500):
      state = torch.load(ROOT/path/f'state_{update}.pt',map_location='cpu',weights_only=False)
      assert state['update']==update and len(state['losses'])==update
      assert state['pose_counts']==[update*2]*4 and sum(state['mix_counts'])==update*8
      assert state['optimizer']['param_groups'][0]['lr']==.001
      assert all(int(v['step'])==update for v in state['optimizer']['state'].values())
      for key in ('update.2.weight','update.2.bias'):
        assert torch.equal(state['model'][key][16],initials[run][key][16])
      if update==0:
        assert all(torch.equal(state['model'][k],v) for k,v in initials[run].items())
        assert all(int(v['exp_avg'].count_nonzero())==0 and int(v['exp_avg_sq'].count_nonzero())==0 for v in state['optimizer']['state'].values())
      assert set(state['rng'])=={'h','pose','z','mixture'}
      assert set(state['global_rng'])=={'torch','cuda','python','numpy'}
      if update==end:
        ends[run] = state
    if end==4000:
      assert read(path/'resume_audit_2000.json')['weights_optimizer_rng_bitwise']
    for stage in (2000,4000):
      if stage>end:
        continue
      phase = read(path/f'phase_{stage}.json')
      total_process_seconds += phase['stage_process_seconds']
    total_update_seconds += ends[run]['train_seconds']
    total_updates += end
    for row in histories[run]:
      all_history.append(dict(run=run,update=row['update'],mean_loss_last500=row.get('mean_loss_last500'),
        early_loss_last_batch=row.get('early_loss'),late_loss_last_batch=row.get('late_loss'),
        train_seconds=row.get('train_seconds',0),target_eligible=row['validation']['0']['overall']['continuous_to128']==32,
        continuous0=row['validation']['0']['overall']['continuous_to128'],
        continuous5=row['validation']['5']['overall']['continuous_to128'],
        continuous10=row['validation']['10']['overall']['continuous_to128']))
      for sigma,r in row['validation'].items():
        if common_validation_inputs is None:
          common_validation_inputs = r['paired_input_hashes']
        assert r['paired_input_hashes']==common_validation_inputs
        assert r['angles_bitwise_frozen_all_steps']
        for phi,metrics in [('all',r['overall']),*r['per_phi'].items()]:
          all_validation.append(dict(run=run,update=row['update'],sigma=int(sigma),phi=phi,**metrics))
    tsv(path/'history.tsv',[r for r in all_history if r['run']==run])
    tsv(path/'validation.tsv',[r for r in all_validation if r['run']==run])
  assert digest(initials['R1'])!=digest(initials['R2'])
  assert selection['preferred_by_validation']==max(RUNS,key=lambda run:score(best[run],run))
  tsv('history.tsv',all_history)
  tsv('validation.tsv',all_validation)
  results,raw = final['results'],final['individuals']
  common_inputs = results['R1']['0']['paired_input_hashes']
  summary = []
  for model,cases in results.items():
    for sigma,r in cases.items():
      assert r['paired_input_hashes']==common_inputs and r['angles_bitwise_frozen_all_steps']
      expected_sha = selection['runs'][model]['sha256']
      assert r['checkpoint_sha256']==expected_sha
      rows = [v for v in raw if v['model']==model and str(v['sigma_degrees'])==sigma]
      assert len(rows)==64
      for phi,metrics in [('all',r['overall']),*r['per_phi'].items()]:
        selected = rows if phi=='all' else [v for v in rows if v['phi']==int(phi)]
        assert len(selected)==metrics['samples']
        assert sum(v['formed48'] for v in selected)==metrics['formed48']
        for horizon in (128,256):
          assert sum(v[f'continuous_to{horizon}'] for v in selected)==metrics[f'continuous_to{horizon}']
          assert sum(v[f'errors{horizon}']==0 for v in selected)==metrics[f'exact{horizon}']
          assert sum(0<=v['first_failure']<=horizon for v in selected)==metrics[f'failed_after_formation{horizon}']
        summary.append(dict(model=model,sigma=int(sigma),phi=phi,**metrics))
  tsv('final_summary.tsv',summary)
  tsv('test_organisms.tsv',raw)
  pairs = []
  for run in RUNS:
    for sigma in (0,5,10,15):
      assert reference['results'][run][str(sigma)]['paired_input_hashes']==results[run][str(sigma)]['paired_input_hashes']
      a = {r['organism']:r for r in reference['individuals'] if r['model']==run and r['sigma_degrees']==sigma}
      b = {r['organism']:r for r in raw if r['model']==run and r['sigma_degrees']==sigma}
      assert all((a[i]['phi'],a[i]['seed_position'])==(b[i]['phi'],b[i]['seed_position']) for i in range(64))
      for horizon in (128,256):
        x = np.array([a[i][f'continuous_to{horizon}'] for i in range(64)])
        y = np.array([b[i][f'continuous_to{horizon}'] for i in range(64)])
        pairs.append(dict(run=run,sigma=sigma,horizon=horizon,both_success=int((x&y).sum()),
          F_only=int((x&~y).sum()),J_only=int((y&~x).sum()),neither=int((~x&~y).sum()),net_gain=int(y.sum()-x.sum())))
  tsv('paired_F_J.tsv',pairs)
  late = [r for r in raw if r['continuous_to128'] and not r['continuous_to256']]
  tsv('late_losses.tsv',late,columns=list(raw[0]))
  fig,axes = plt.subplots(1,3,figsize=(14,4.3),constrained_layout=True)
  for run,color in (('R1','#0072b2'),('R2','#9c3587')):
    h = histories[run]
    for sigma,style in (('0',':'),('10','-')):
      axes[0].plot([r['update'] for r in h],[r['validation'][sigma]['overall']['continuous_to128'] for r in h],
        style,marker='o',ms=3,color=color,label=f'{run} σ={sigma}°')
  axes[0].set(title='J: gemeinsame feste Validierung',xlabel='Adam-Updates je Lauf',ylabel='Durchgehend bis128 /32',ylim=(0,34))
  axes[0].legend(fontsize=8)
  for ax,horizon in zip(axes[1:],(128,256)):
    for i,(model,color) in enumerate((('R1','#0072b2'),('R2','#9c3587'))):
      y = [results[model][str(s)]['overall'][f'continuous_to{horizon}'] for s in (0,5,10,15)]
      bars = ax.bar(np.arange(4)+(i-.5)*.30,y,width=.28,color=color,label=model)
      for bar,value in zip(bars,y):
        ax.text(bar.get_x()+bar.get_width()/2,value+.4,str(value),ha='center',fontsize=8)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(('0°','5°','10°','15°'))
    ax.set(title=f'J-Test bis{horizon}',xlabel='SD des statischen Winkelrauschens',ylabel='Durchgehend exakt /64',ylim=(0,72))
    ax.legend(fontsize=8)
  for ax in axes:
    ax.grid(axis='y',alpha=.2)
  fig.suptitle('J · zwei frische Trainingsläufe · Winkel bitgenau eingefroren · Training bis128, Test bis256',fontsize=12)
  fig.savefig(ROOT/'J_robustness.png',dpi=150,facecolor='white')
  plt.close(fig)
  timing = dict(audit_seconds=audit['elapsed_seconds'],dry_updates=3,dry_seconds=audit['dry_seconds'],
    seconds_per_dry_update=audit['seconds_per_update'],peak_allocated_mib=audit['peak_allocated_mib'],
    total_regular_updates=total_updates,total_update_wall_seconds=total_update_seconds,
    total_training_process_seconds=total_process_seconds,final_test_seconds=final['elapsed_seconds'],
    test_timing_excludes_shared_cohort_creation=True,final_trajectories=512,
    validation_trajectories=sum(len(h) for h in histories.values())*3*32,
    sequential=True,gpu='physical GPU1 GTX TITAN X',torch_training='2.5.1+cu118',numpy_training='2.5.4')
  (ROOT/'timing.json').write_text(json.dumps(timing,indent=2)+'\n',encoding='utf-8')
  checks = dict(passed=True,distinct_fresh_initializations=True,all_initial_weights_match_own_constructor_audit=True,
    fresh_initializations_paired_to_F_task20=True,initial_adam_step0_moments0=True,
    actual_updates={run:selection['runs'][run]['total_updates'] for run in RUNS},
    own_resume_bitwise_verified=True,shared_validation_inputs=True,paired_final_inputs=True,
    independent_run_selection_fixed_before_test=True,individual_counts_recomputed=True,
    frozen_unused_angle_row_unchanged=True,checkpoint_hashes=True)
  (ROOT/'verification.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
  text_report(histories,best,ends,decisions,selection,final,reference,pairs,late,audit,timing)
  print('Both runs verified; one plot and complete compact tables/report written.')


def text_report(histories,best,ends,decisions,selection,final,reference,pairs,late,audit,timing):
  data = final['results']
  j = lambda run,sigma:data[run][str(sigma)]['overall']
  f = lambda run,sigma:reference['results'][run][str(sigma)]['overall']
  eligible = [run for run in RUNS if selection['runs'][run]['target_eligible']]
  lines = ['# Task21: Frozen-Polarity-Morphogenese des J','',
    '**Ja: In diesen zwei kontrollierten Neutrainings gelingt J mindestens ähnlich stabil wie F.** Bei 0° und 5° bleiben in beiden Läufen jeweils 64/64 Starts nach früher Formation ohne einen einzigen Fehler bis t=256 erhalten. Bei 10° sind es jeweils 63/64 (98,4%); F erreichte unter denselben Testfeldern 59/64 und 45/64. Bei 15° sinkt die J-Erhaltung auf 40/64 und 48/64 (F: 37/64 und 32/64). Dies ist ein Befund für zwei gepaarte Initialisierungen, keine allgemeine Überlegenheit des J.','',
    'Zwei vollständige Neutrainingsläufe auf der ursprünglichen21-Zellen-J-Maske, analog zum F-Versuch Task20. Modell, eingefrorene Winkel, Initialisierung, Datenstreams, Loss, Optimizer, Budget und Auswahlregel bleiben gleich. Ausschließlich die Zielglyphe wechselt. Die folgenden Zahlen stammen aus genau einem, erst nach Checkpointwahl ausgeführten J-Test bis256.','',
    table(['J-Lauf','Gewählte neue Updates','Reguläre Updates insgesamt','0°-Validierung zieltauglich','Bevorzugt nach Validierung'],
      [[run,best[run]['update'],selection['runs'][run]['total_updates'],'ja' if run in eligible else '**NEIN, Fallback**',
        'ja' if selection['preferred_by_validation']==run else 'nein'] for run in RUNS]),'',
    '## J auf neuen, im J-Training nicht verwendeten Starts','',
    'Je64 Starts proσ und Modell,16 je vorgegebenerφ-Pose. Erhaltung verlangt erste pixelgenaue J-Formation≤48 und danach in jedem Schritt null Fehlerpixel. Endexaktheit oder spätere Erholung ersetzen dieses Kriterium nicht. Die128er-Kennzahlen sind Präfixe derselben256er-Trajektorien.','',
    table(['J-Lauf','σ (SD)','Formation≤48 /64','Durchgehend128 /64','Durchgehend256 /64','Bedingt256'],
      [[run,f'{s}°',j(run,s)['formed48'],j(run,s)['continuous_to128'],j(run,s)['continuous_to256'],
        f"{j(run,s)['continuous_to256']}/{j(run,s)['formed48']}"] for run in RUNS for s in (0,5,10,15)]),'',
    'Die Primärquoten haben immer Nenner64. Der bedingte Nenner ist separat die Zahl früh gebildeter J.15° war keine Trainingsstufe; alleσ sind Standardabweichungen, keine maximalen Abweichungen.','',
    '### Jede der vier vorgegebenen Orientierungen','',
    table(['J-Lauf','σ','φ0°:128→256','φ90°:128→256','φ180°:128→256','φ270°:128→256'],
      [[run,s,*[f"{data[run][str(s)]['per_phi'][str(phi)]['continuous_to128']}→{data[run][str(s)]['per_phi'][str(phi)]['continuous_to256']}" for phi in (0,90,180,270)]]
        for run in RUNS for s in (0,5,10,15)]),'',
    'Jede Zahl in einer Posezelle hat Nenner16. Es wird ausschließlich die durchφ vorgegebene seedrelative Orientierung bewertet. Keine Best-of-four-Auswahl und keine nachträgliche Posekorrektur. Sämtliche Bildungs-, Endfehler-/IoU- und Ereigniskennzahlen jeφ stehen in `final_summary.tsv`.','',
    '## Kontrollierter Vergleich mit F aus Task20','',
    'F/J sind nach Initialisierung und Zufallsfeldern gepaart: Die J-Netze wurden vollständig neu mit denselben Konstruktor-Seeds wie F erzeugt; keine gelernten F-Gewichte geladen. R1 und R2 sind innerhalb jedes Buchstabenversuchs unabhängige Initialisierungen/Datenstreams. Zwischen F und J ändern sich ausschließlich die Zielmasken; ihre jeweiligen Checkpoints werden nach derselben Validierungsregel gewählt und können unterschiedliche Updates haben.','',
    'Die archivierten F-Ergebnisse beziehen sich auf exakt dieselben h-/Seed-/φ-/z-Testfelder. Deren Hashgleichheit wurde überprüft. Es wird kein F-Netz gegen eine J-Zielmaske getestet oder als J-Kontrolle ausgegeben. F-Erfolg bedeutet korrektes F, J-Erfolg korrektes J im jeweils vorgeschriebenen Ziel.','',
    table(['Paar','σ','F bis128 /64','J bis128 /64','F bis256 /64','J bis256 /64','J−F bis256'],
      [[run,s,f(run,s)['continuous_to128'],j(run,s)['continuous_to128'],f(run,s)['continuous_to256'],j(run,s)['continuous_to256'],
        j(run,s)['continuous_to256']-f(run,s)['continuous_to256']] for run in RUNS for s in (0,5,10,15)]),'',
    table(['Paar','σ','bis t','Beide korrekt','Nur F','Nur J','Keines','J−F'],
      [[p[k] for k in ('run','sigma','horizon','both_success','F_only','J_only','neither','net_gain')] for p in pairs]),'',
    'Die beiden Buchstaben haben20 bzw.21 Zielzellen. Foregroundgewicht4 und globale Lossnormalisierung bleiben unverändert. Dieser kontrollierte Vergleich beschreibt diese zwei Initialisierungen; er beweist keine allgemeine Rangfolge der Schwierigkeit von F und J.','',
    '## Verluste nach dem beaufsichtigten Horizont128','',
    table(['J-Lauf','σ','Bis128 erhalten','Erstverlust129–256','Bis256 erhalten'],
      [[run,s,j(run,s)['continuous_to128'],j(run,s)['continuous_to128']-j(run,s)['continuous_to256'],j(run,s)['continuous_to256']]
        for run in RUNS for s in (0,5,10,15)]),'',
    f"`late_losses.tsv` enthält die{len(late)} solchen individuellen Verluste. Wenn ein J erst nach128 ausfällt, ist das begrenzte zeitliche Extrapolation und wird nicht als stabiler256er-Erfolg umgedeutet. Gute Soft-IoU allein ist kein Robustheitsnachweis.",'',
    table(['J-Lauf','σ','t','Endexakt /64','Fehlpixel Mittel / Max','Soft-IoU Mittel','Ausfälle seit erster Bildung','Erholt'],
      [[run,s,h,j(run,s)[f'exact{h}'],f"{j(run,s)[f'mean_errors{h}']:.6g} / {j(run,s)[f'max_errors{h}']}",
        f"{j(run,s)[f'mean_soft_iou{h}']:.6f}",j(run,s)[f'failed_after_formation{h}'],j(run,s)[f'recovered{h}']]
        for run in RUNS for s in (0,5,10,15) for h in (128,256)]),'',
    'Erste exakte Formation, erste Abweichung und erste Erholung je Start stehen in `test_organisms.tsv`, Mediane und alleσ-/φ-Aggregate in `final_summary.tsv`. Nicht beobachtete Einzelereignisse sind−1. Ausfälle/Erholung können auch erst nach48 gebildete Formen betreffen und lassen sich deshalb nicht einfach von der frühen Bildung abziehen.','',
    '## Training, Gates und Auswahl ohne Testdaten','',
    table(['J-Lauf','Ressourcen-Gate erfüllt bei Updates≤2000','Ende','Gewählt bei'],
      [[run,', '.join(map(str,decisions[run]['qualifying_updates'])) or 'keinem',selection['runs'][run]['total_updates'],best[run]['update']] for run in RUNS]),'',
    'Das Task20-Gate verlangt beim selben Checkpoint≥8/32 frühe0°-J und≥1/32 frühe5°-J. Es ist eine Ressourcenschwelle, kein wissenschaftlicher Erfolg. Die einmalige Fortsetzung lädt die jeweiligen2000er-Endgewichte mit Adam/RNG, niemals retrospektive Bestgewichte.','',
    table(['J-Lauf','Update','Mean Loss letzte500','0° Bildung / erhalten','5° Bildung / erhalten','10° Bildung / erhalten','Zieltauglich'],
      [[run,x['update'],f"{x['mean_loss_last500']:.6g}" if x.get('mean_loss_last500') is not None else None,
        *[f"{x['validation'][s]['overall']['formed48']} / {x['validation'][s]['overall']['continuous_to128']}" for s in ('0','5','10')],
        'ja' if x['validation']['0']['overall']['continuous_to128']==32 else 'nein'] for run in RUNS for x in histories[run]]),'',
    'Jeσ32 feste, für beide J-Läufe identische Validierungsstarts, acht jeφ, bis128. Zieltauglich ist ein Checkpoint nur mit0°32/32 durchgehender Erhaltung. Rangfolge darunter:10°-Erhaltung,5°-Erhaltung,10°-Frühbildung,5°-Frühbildung, frühere Updates, R1 vor R2. Falls kein solcher Punkt vorliegt, deklarierter Fallback nach0°-Erhaltung,0°-Frühbildung,10°-/5°-Erhaltung und früheren Updates.','',
    f"Auswahl und Hashes beider J-Bestcheckpoints stehen vor dem Test in `selection.json`; bevorzugter Lauf laut Validierung:{selection['preferred_by_validation']}. Diese Präferenz wird nach den Testwerten nicht verändert. Die gemeinsame32er-Kohorte wird nicht als128 unabhängige Validierungsstarts ausgegeben.",'',
    '## Audit, Herkunft und Aufwand','',
    'Die ursprüngliche J-Maske umfasst21 Zellen, davon acht im oberen Balken. Alle576 Seedorte, vier Posen und gemeinsame Vierteldrehungen einschließlich Torusrand geprüft. Modell, h-Zustand, eingefrorene Winkel und Loss sind unverändert. Die einzigen neuen Zielstrings stehen in `targets.py`; die ursprüngliche Maske aus Task10 und die alten Aufgabenordner bleiben unangetastet.','',
    f"Zwei neue Konstruktorinitialisierungen mit Gewichtsseeds205700 und206700; Hashes stimmen wie beabsichtigt mit den ungeübten Task20-Initialisierungen überein und unterscheiden sich zwischen R1/R2. Keine gelernten F-Gewichte. Der128er-Loss ist bis zum initialen h verbunden (Gradientennorm{audit['late_gradient']['initial_h_gradient_norm']:.6g}); h-Ausgangszeilen-Gradient{audit['late_gradient']['h_update_gradient_norm']:.6g}, unbenutzte Winkelzeile exakt null. Alle576 Winkel blieben im finalen Test nach jedem Schritt bitgenau konstant.",'',
    f"Drei verworfene Dry-Updates:{audit['dry_seconds']:.3f}s, {audit['seconds_per_update']:.5f}s/Update, allocated Peak{audit['peak_allocated_mib']:.1f}MiB. Grenzen0,25s/Update und2048MiB eingehalten. Audit samt Setup:{audit['elapsed_seconds']:.3f}s. Reguläre Updates insgesamt{timing['total_regular_updates']}, Update-Walltime{timing['total_update_wall_seconds']:.3f}s; gesamte Trainingsprozesse einschließlich Setup/Validierung/Ausgabe{timing['total_training_process_seconds']:.3f}s. Einmaliger finaler Test:{timing['final_test_seconds']:.3f}s für512 Trajektorien. Alles seriell auf zugewiesener GPU1; keine reinen Kernelzeiten behauptet.",'',
    table(['J-Lauf','Reguläre Updates','Update-Walltime s','σ0°/5°/10° tatsächlich','Poseanzahlen'],
      [[run,selection['runs'][run]['total_updates'],f"{ends[run]['train_seconds']:.3f}",ends[run]['mix_counts'],ends[run]['pose_counts']] for run in RUNS]),'',
    'LR0,001, Batch8, Clip1, Mischung25%/50%/25%, Vordergrundgewicht4 und volles BPTT bis128 bleiben während sämtlicher Updates unverändert. Frühzeiten32,36,40,44,48 und Spätzeiten64,80,96,112,128 jeweils separat mit0,5 gewichtet. Keine Detaches, Winkel-Losses, Zielorientierungen im J, Koordinateneingänge oder Best-of-four-Auswahl.','',
    'R1-Trainingsdaten205720, R2-Daten206720; Pose jeweils+2000000,z+2,Mischung+3. Gemeinsame Validierung205730, Test205740, von J-Training und J-Validierung getrennt. Alle funktionell verwendeten Streams sowie globale CPU-/CUDA-/Python-/portable NumPy-Zustände sind gespeichert. Vollständige Resume-/Checkpointhashes und initiale Hashes liegen in den Laufordnern. CPU-Konsistenzprüfung prüft Adam-Schritte/LR, Initialisierung, Winkelausgangszeile, gepaarte F/J-Eingaben und die individuellen Erfolgszahlen. `verification.json` und `manifest.sha256` sichern den Befund ohne zusätzliche Simulationen.','',
    '## Einordnung','']
  for run in RUNS:
    c = [j(run,s)['continuous_to256'] for s in (0,5,10,15)]
    lines.append(f"- **{run}:** J-Erhaltung bis256 bei0°/5°/10°/15°:{c[0]}/64,{c[1]}/64,{c[2]}/64,{c[3]}/64. Gewählt bei Update{best[run]['update']}; Validierungs-Zieltauglichkeit={'ja' if run in eligible else 'nein, Fallback'}.")
  lines += ['',
    'Bei 10° sind alle 64 Starts beider J-Läufe bis t=128 durchgehend korrekt. R1 verliert einen davon bei t=255 (am Ende ein Fehlerpixel), R2 einen bei t=192 (am Ende vier Fehlerpixel). Bei 0° und 5° sind alle vier Orientierungen jeweils mit 16/16 Starts erfolgreich. Bei 10° betrifft der einzelne Ausfall jeweils nur eine der vier Posegruppen; die anderen Gruppen bleiben vollständig erfolgreich. Frühe Formbildung allein und ein perfekter 32er-Validierungssatz sind keine Garantie für unabhängige Starts oder spätere Zeitpunkte. Die kleinen 16er-Gruppen erlauben keine belastbare allgemeine Orientierungsrangfolge.','',
    'Es handelt sich um zwei unabhängige J-Initialisierungen, die für den Buchstabenvergleich mit den entsprechenden F-Initialisierungen gekoppelt sind. Die beiden J-Modelle teilen dieselben Testfelder; ihre Quoten werden nicht zu128 unabhängigen Starts zusammengelegt. Unterschiedliche Trainingsverläufe oder Endquoten belegen ohne weitere Analyse keinen speziellen Mechanismus oder prinzipielle Unmöglichkeit statischer J-Polarität. Zeitliche Extrapolation wurde nur bis256 geprüft, nicht bis4096 oder bei Regeneration.','',
    '**Nach beiden festgelegten Budgets und einem J-Finaltest vollständig gestoppt.** Keine dritte Initialisierung, Wiederholung, Hyperparametersuche oder automatische Zusatzaufgabe. Es wurde kein weiterer F-Test gerechnet; die archivierten F-Ergebnisse bleiben unverändert.','',
    '![J-Validierung und Erhaltung](J_robustness.png)','']
  (ROOT/'ERGEBNISSE.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
  main()

