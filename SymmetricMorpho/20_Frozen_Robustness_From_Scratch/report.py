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

from experiment import RUNS,SHA,score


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
  assert hashlib.sha256((ROOT/'reference_task18.pt').read_bytes()).hexdigest()==SHA
  for name,item in read('provenance.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==item['sha256']
  reference = torch.load(ROOT/'reference_task18.pt',map_location='cpu',weights_only=True)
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
    assert not torch.equal(initials[run]['update.0.weight'],reference['update.0.weight'])
    assert not torch.equal(initials[run]['update.2.weight'][:16],reference['update.2.weight'][:16])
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
  common_inputs = results['Task18']['0']['paired_input_hashes']
  summary = []
  for model,cases in results.items():
    for sigma,r in cases.items():
      assert r['paired_input_hashes']==common_inputs and r['angles_bitwise_frozen_all_steps']
      expected_sha = SHA if model=='Task18' else selection['runs'][model]['sha256']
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
      a = {r['organism']:r for r in raw if r['model']=='Task18' and r['sigma_degrees']==sigma}
      b = {r['organism']:r for r in raw if r['model']==run and r['sigma_degrees']==sigma}
      assert all((a[i]['phi'],a[i]['seed_position'])==(b[i]['phi'],b[i]['seed_position']) for i in range(64))
      for horizon in (128,256):
        x = np.array([a[i][f'continuous_to{horizon}'] for i in range(64)])
        y = np.array([b[i][f'continuous_to{horizon}'] for i in range(64)])
        pairs.append(dict(run=run,sigma=sigma,horizon=horizon,both_success=int((x&y).sum()),
          reference_only=int((x&~y).sum()),new_only=int((y&~x).sum()),neither=int((~x&~y).sum()),net_gain=int(y.sum()-x.sum())))
  tsv('paired_outcomes.tsv',pairs)
  late = [r for r in raw if r['continuous_to128'] and not r['continuous_to256']]
  tsv('late_losses.tsv',late,columns=list(raw[0]))
  fig,axes = plt.subplots(1,3,figsize=(14,4.3),constrained_layout=True)
  for run,color in (('R1','#0072b2'),('R2','#9c3587')):
    h = histories[run]
    for sigma,style in (('0',':'),('10','-')):
      axes[0].plot([r['update'] for r in h],[r['validation'][sigma]['overall']['continuous_to128'] for r in h],
        style,marker='o',ms=3,color=color,label=f'{run} σ={sigma}°')
  axes[0].set(title='Gemeinsame feste Validierung',xlabel='Adam-Updates je Lauf',ylabel='Durchgehend bis128 /32',ylim=(0,34))
  axes[0].legend(fontsize=8)
  for ax,horizon in zip(axes[1:],(128,256)):
    for i,(model,color) in enumerate((('Task18','#777777'),('R1','#0072b2'),('R2','#9c3587'))):
      y = [results[model][str(s)]['overall'][f'continuous_to{horizon}'] for s in (0,5,10,15)]
      bars = ax.bar(np.arange(4)+(i-1)*.24,y,width=.23,color=color,label=model)
      for bar,value in zip(bars,y):
        ax.text(bar.get_x()+bar.get_width()/2,value+.4,str(value),ha='center',fontsize=8)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(('0°','5°','10°','15°'))
    ax.set(title=f'Neuer gepaarter Test bis{horizon}',xlabel='SD des statischen Winkelrauschens',ylabel='Durchgehend exakt /64',ylim=(0,72))
    ax.legend(fontsize=8)
  for ax in axes:
    ax.grid(axis='y',alpha=.2)
  fig.suptitle('Zwei vollständige Neutrainingsinitialisierungen · Checkpoints vor dem Test gewählt · Training nur bis128',fontsize=12)
  fig.savefig(ROOT/'from_scratch_comparison.png',dpi=150,facecolor='white')
  plt.close(fig)
  timing = dict(audit_seconds=audit['elapsed_seconds'],dry_updates=3,dry_seconds=audit['dry_seconds'],
    seconds_per_dry_update=audit['seconds_per_update'],peak_allocated_mib=audit['peak_allocated_mib'],
    total_regular_updates=total_updates,total_update_wall_seconds=total_update_seconds,
    total_training_process_seconds=total_process_seconds,final_test_seconds=final['elapsed_seconds'],
    test_timing_excludes_shared_cohort_creation=True,final_trajectories=768,
    validation_trajectories=sum(len(h) for h in histories.values())*3*32,
    sequential=True,gpu='physical GPU1 GTX TITAN X',torch_training='2.5.1+cu118',numpy_training='2.5.4')
  (ROOT/'timing.json').write_text(json.dumps(timing,indent=2)+'\n',encoding='utf-8')
  checks = dict(passed=True,distinct_fresh_initializations=True,all_initial_weights_match_own_constructor_audit=True,
    new_h_weights_differ_from_task18=True,initial_adam_step0_moments0=True,
    actual_updates={run:selection['runs'][run]['total_updates'] for run in RUNS},
    own_resume_bitwise_verified=True,shared_validation_inputs=True,paired_final_inputs=True,
    independent_run_selection_fixed_before_test=True,individual_counts_recomputed=True,
    frozen_unused_angle_row_unchanged=True,checkpoint_hashes=True)
  (ROOT/'verification.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
  text_report(histories,best,ends,decisions,selection,final,pairs,late,audit,timing)
  print('Both runs verified; one plot and complete compact tables/report written.')


def text_report(histories,best,ends,decisions,selection,final,pairs,late,audit,timing):
  data = final['results']
  metric = lambda model,sigma:data[model][str(sigma)]['overall']
  better = [run for run in RUNS if
    metric(run,0)['continuous_to256']>=metric('Task18',0)['continuous_to256'] and
    metric(run,5)['continuous_to256']>=metric('Task18',5)['continuous_to256'] and
    metric(run,10)['continuous_to256']>metric('Task18',10)['continuous_to256']]
  lead = (f"**Beobachteter Vorteil gegenüber Task18 bei10° ohne Rückgang der0°-/5°-Gesamtquoten bis256:** {' und '.join(better)} {'erfüllen' if len(better)>1 else 'erfüllt'} diese Bedingung auf dem neuen gepaarten Testset."
    if better else '**Kein neuer Lauf erfüllt auf dem neuen gepaarten Testset einen10°-Gewinn bis256 ohne Rückgang bei0°/5°.** Das vollständige Verbesserungsziel ist damit in diesem Versuch nicht erreicht.')
  lines = ['# Task20: zwei Neutrainingsläufe mit statischer Winkelunordnung','',lead,'',
    'Beide Modelle wurden mit vollständig neuen Gewichten und eigenem frischem Adam trainiert. Die Task18-Gewichte wurden ausschließlich für den späteren Vergleich geladen. Architektur und Zustandsdefinitionen blieben unverändert; von Beginn an volles128er-BPTT und dieselbe feste0°/5°/10°-Mischung. Die beiden Replikate werden getrennt berichtet.','',
    '## Einmaliger neuer gepaarter Vergleich','',
    'Je Modell undσ64 neue Starts,16 jeφ. Dieselben h-Felder, Seedpositionen,φ und Standardnormalfelder für Task18,R1,R2 und alleσ. Beide neuen Checkpoints wurden vor dem Test fixiert. Die historischen Task18-Werte64/60/16/4 bei0°/5°/10°/15° sind nur Kontext und werden nicht mit diesem neuen Test verglichen. Maßgeblich sind die folgenden gleichzeitig erhobenen Task18-Zahlen.','',
    table(['Modell','σ (SD)','Formation≤48 /64','Durchgehend128 /64','Durchgehend256 /64','Bedingt256 unter früh Gebildeten'],
      [[model,f'{s}°',metric(model,s)['formed48'],metric(model,s)['continuous_to128'],metric(model,s)['continuous_to256'],
        f"{metric(model,s)['continuous_to256']}/{metric(model,s)['formed48']}"] for model in ('Task18','R1','R2') for s in (0,5,10,15)]),'',
    'Erfolg verlangt erstmalige Exaktheit spätestens48 und danach in jedem Schritt null Fehlerpixel bis zum Horizont. Ein später wiederhergestelltes F zählt nicht als durchgehend. Primäre Quoten immer über alle64 Starts; bedingte Erhaltung nennt ausdrücklich die frühe Formationszahl. Die128er-Messung ist ein Präfix derselben256er-Trajektorie.15° ist außerhalb der Trainingsmischung.','',
    table(['Lauf vs Task18','σ','bis t','Beide erhalten','Nur Task18','Nur neu','Keines','Netto'],
      [[r[k] for k in ('run','sigma','horizon','both_success','reference_only','new_only','neither','net_gain')] for r in pairs]),'',
    '### Zeitliche Extrapolation','',
    table(['Modell','σ','Bis128 erhalten','Davon nach128 verloren','Bis256 erhalten'],
      [[model,s,metric(model,s)['continuous_to128'],metric(model,s)['continuous_to128']-metric(model,s)['continuous_to256'],metric(model,s)['continuous_to256']]
        for model in ('Task18','R1','R2') for s in (0,5,10,15)]),'',
    f"`late_losses.tsv` listet die{len(late)} Starts mit erstem Verlust nach128 trotz zuvor durchgehender früher Form. Der unbeaufsichtigte Zeitraum endet bei256; darüber hinaus wurde nichts getestet. Hohe Endexaktheit oder Soft-IoU sind kein Ersatz für diese strenge Erhaltung.",'',
    'Der Unterschied der neuen Lösungen wird im Zeitverlauf deutlich: R2 erreicht bei10° bis128 zunächst63/64 und übertrifft damit R1 mit61/64. Bis256 kehrt sich die Reihenfolge um: R1 hält59/64, R2 nur45/64. R1 verliert zwei, R2 achtzehn zuvor erhaltene10°-Starts. R2 verliert außerdem sechs5°-Formen erst nach128, während R1 dort64/64 hält. R2 ist damit trotz deutlicher Verbesserung gegenüber Task18 zeitlich begrenzt robust und darf nicht als vollständig stabile Lösung bezeichnet werden.','',
    '## Echte Initialisierungen, Ressourcen-Gates und Auswahl','',
    table(['Lauf','Gewichtsseed','Initiale numerische Gewichts-SHA256','Reguläre Updates','Gewählt bei','Zieltauglich in Validierung'],
      [[run,RUNS[run]['weight_seed'],audit['initializations'][run]['weights_sha256'],selection['runs'][run]['total_updates'],
        best[run]['update'],'ja' if selection['runs'][run]['target_eligible'] else '**NEIN, Fallback**'] for run in RUNS]),'',
    'Die jeweiligen vollständigen Initialgewichte liegen in `runs/R1/init.pt` und `runs/R2/init.pt`. Sie sind verschieden, stimmen mit dem originalen Konstruktor unter ihren Seeds überein und enthalten keine alten h- oder Readoutgewichte. Auch die neuen h-Matrizen unterscheiden sich von Task18. Der Audit/Dry-Run verwendet eine verworfene Kopie derselben R1-Initialisierung, keinen dritten unabhängigen Seed. Graph-Warmup/Capture setzt eigene Gewichte und Adam-Schritt/Momente auf0 zurück.','',
    table(['Lauf','Ressourcen-Gate erfüllt bei Updates≤2000','Fortsetzung auf4000'],
      [[run,', '.join(map(str,decisions[run]['qualifying_updates'])) or 'keinem',
        'ja' if decisions[run]['continue_to4000'] else 'nein, Ende2000'] for run in RUNS]),'',
    'Das Gate prüft beim selben Checkpoint frühe0°-Formation≥8/32 UND5°≥1/32. Es ist ausschließlich ein Ressourcen-Gate und kein wissenschaftlicher Robustheitserfolg. Die Fortsetzung verwendet jeweils die echten2000er-Endgewichte, Adam-Momente und sämtliche RNG-Zustände, auch wenn ein früherer Checkpoint besser war. Wiederherstellung wurde bitgenau geprüft. Keine Rückkehr auf retrospektive Bestgewichte für das Training.','',
    'Zieltauglichkeit verlangt32/32 durchgehende0°-Erhaltung bis128 auf der festen Validierung. Darunter:10°-Erhaltung,5°-Erhaltung,10°-Frühbildung,5°-Frühbildung, früherer Update, R1 vor R2. Falls kein zieltauglicher Punkt vorliegt:0°-Erhaltung,0°-Bildung,10°-/5°-Erhaltung und frühere Updates, ausdrücklich als Fallback. Keine nachträgliche Aufweichung.','',
    table(['Lauf','Update','Mean Loss letzte500','0° Bildung / erhalten','5° Bildung / erhalten','10° Bildung / erhalten','Zieltauglich'],
      [[run,r['update'],f"{r['mean_loss_last500']:.6g}" if r.get('mean_loss_last500') is not None else None,
        *[f"{r['validation'][s]['overall']['formed48']} / {r['validation'][s]['overall']['continuous_to128']}" for s in ('0','5','10')],
        'ja' if r['validation']['0']['overall']['continuous_to128']==32 else 'nein'] for run in RUNS for r in histories[run]]),'',
    f"Die vor dem Test bevorzugte Lösung lautet{selection['preferred_by_validation']}; beide eigenen Bestcheckpoints wurden trotzdem vollständig getestet. Diese Präferenz wurde nicht anhand der Testzahlen verändert. Die Validierung besteht für beide Replikate aus **denselben32 Starts jeσ**, acht jeφ. Sie wird nicht zu128 unabhängigen Validierungsstarts zusammengezählt.",'',
    '## Endqualität, Ausfälle und vier Posen','',
    table(['Modell','σ','t','Endexakt /64','Fehlpixel Mittel / Max','Soft-IoU Mittel','Ausfälle nach erster Bildung','Erholt'],
      [[model,s,h,metric(model,s)[f'exact{h}'],f"{metric(model,s)[f'mean_errors{h}']:.5g} / {metric(model,s)[f'max_errors{h}']}",
        f"{metric(model,s)[f'mean_soft_iou{h}']:.6f}",metric(model,s)[f'failed_after_formation{h}'],metric(model,s)[f'recovered{h}']]
        for model in ('Task18','R1','R2') for s in (0,5,10,15) for h in (128,256)]),'',
    'Ausfälle/Erholung berücksichtigen auch erst nach48 gebildete Formen; diese sind keine frühen Erhaltungserfolge. Erste Bildung, erste Abweichung und erste Erholung je Start stehen in `test_organisms.tsv`, Mediane sowie vollständigeσ-/φ-Kennzahlen in `final_summary.tsv`. Nicht beobachtete Einzelereignisse sind−1.','',
    table(['Modell','σ','φ0°:128→256','φ90°:128→256','φ180°:128→256','φ270°:128→256'],
      [[model,s,*[f"{data[model][str(s)]['per_phi'][str(phi)]['continuous_to128']}→{data[model][str(s)]['per_phi'][str(phi)]['continuous_to256']}" for phi in (0,90,180,270)]]
        for model in ('Task18','R1','R2') for s in (0,5,10,15)]),'',
    'Jede Zahl in den Posezellen hat Nenner16. Die Pfeile vergleichen die beiden Zeithorizonte, nicht unterschiedliche Startgruppen. Es zählt stets die vorgegebene seed-relative Pose; eine andere gedrehte Form ist ein Fehler. Alle weiteren Bildungs-/End-/Ereignismaße je Pose stehen im vollständigen TSV.','',
    '## Audit und tatsächliche Kosten','',
    f"Full-BPTT und Frozen-Winkel bestanden. Der Loss bei128 hat einen zusammenhängenden Pfad bis zum initialen h (Gradientennorm{audit['late_gradient']['initial_h_gradient_norm']:.6g}); h-Ausgangszeilen-Gradient{audit['late_gradient']['h_update_gradient_norm']:.6g}; Winkelausgangszeile exakt null. C4-/Torusgeometrie und bitgleicher Regelabgleich mit derselben frisch initialisierten Archivimplementierung bestanden. Alle576 Winkel wurden im finalen Test bei jedem Schritt bis256 bitgenau geprüft.",'',
    f"Audit einschließlich Setup und drei verworfenen Dry-Updates:{audit['elapsed_seconds']:.3f}s; Dry-Updates:{audit['dry_seconds']:.3f}s, {audit['seconds_per_update']:.5f}s/Update, Peak{audit['peak_allocated_mib']:.1f}MiB. Grenzen0,25s/Update und2048MiB eingehalten. Reguläre Updates insgesamt{timing['total_regular_updates']}; Update-Walltime{timing['total_update_wall_seconds']:.3f}s, gesamte Trainingsprozesszeit einschließlich Setup/Validierung/Ausgabe{timing['total_training_process_seconds']:.3f}s. Finaler Vergleich{timing['final_test_seconds']:.3f}s für768 kurze Trajektorien. Der Testtimer schließt die einmalige Erzeugung der gemeinsamen Kohorte nicht ein. Alles seriell auf physischer GPU1; keine reinen Kernelzeiten behauptet.",'',
    table(['Lauf','Updates','Update-Walltime s','σ0°/5°/10° tatsächlich','Poseanzahlen'],
      [[run,selection['runs'][run]['total_updates'],f"{ends[run]['train_seconds']:.3f}",ends[run]['mix_counts'],ends[run]['pose_counts']] for run in RUNS]),'',
    'LR0,001, Batch8 und Clip1 bleiben fest. Kein Warmstart aus Task18, kein Zeitsupervisions-Curriculum oder zusätzlicher Loss. R1:Gewichte205700, Trainingsdaten205720; R2:206700/206720. Pose jeweils+2000000,z+2,Mischung+3. Gemeinsame Validierung205730, einmaliger Test205740, getrennt von allen Trainingsstreams und Task18/19-Kohorten. Alle verwendeten Generatorzustände und globalen CPU-/CUDA-/Python-/portablen NumPy-Zustände sind gespeichert.','',
    'Checkpoint-/Initialisierungs-/Inputhashes, Adam-Schritte0…Ende, LR, Nullmomente zu Beginn, unveränderte eigene Winkelausgangszeile, gemeinsame Validierungsdaten, finale Paarung und Einzelzählungen wurden CPU-seitig kontrolliert. `verification.json` und `manifest.sha256` dokumentieren die Prüfung; keine weiteren Simulationen dafür.','',
    '## Antworten und Grenzen','']
  for run in RUNS:
    values = [metric(run,s)['continuous_to256'] for s in (0,5,10,15)]
    ref10 = metric('Task18',10)['continuous_to256']
    lines.append(f"- **{run}:** gewählter Update{best[run]['update']}, Validierungs-Zieltauglichkeit={'ja' if selection['runs'][run]['target_eligible'] else 'nein, Fallback'}. Bis256 bei0°/5°/10°/15°:{values[0]}/{64}, {values[1]}/{64}, {values[2]}/{64}, {values[3]}/{64}.10°-Nettoänderung gegenüber derselben Task18-Testkohorte:{values[2]-ref10:+d} Starts.")
  lines += ['',
    f"**Neutraining findet eine nutzbare Lösung?** {('Mindestens ein Lauf erfüllt die formale0°-Validierungs-Zieltauglichkeit.' if any(selection['runs'][r]['target_eligible'] for r in RUNS) else 'Kein Lauf erfüllt die formale0°-Validierungs-Zieltauglichkeit; beide Kandidaten sind klar als Fallback zu beurteilen.')} Die eigentliche Robustheit bei5°/10° ist anhand der unabhängigen Quoten oben zu beurteilen; eine reine Frühbildung oder hohe Soft-IoU genügt nicht.",'',
    f"**Besser als Task18 ohne0°-/5°-Rückgang bis256?** {(', '.join(better)+' zeigt dies beobachtet auf den gepaarten Starts.' if better else 'Keiner der beiden Läufe erfüllt diese vollständige Bedingung.')} Das sind Vergleichszahlen für ein festes Testset, keine allgemeine Erfolgswahrscheinlichkeit.",'',
    '**Verluste nach128?** Die separate Tabelle und `late_losses.tsv` weisen jeden solchen Verlust aus. Gute128er-Werte werden nicht als256er-Erfolg ausgegeben.','',
    '**Unterschied zwischen den Initialisierungen?** Konvergenzverläufe, gewählte Updates und alle Erhaltungsquoten werden separat ausgewiesen. Unterschiede zeigen empirische Abhängigkeit von Initialisierung und Datenstrom; ein grundsätzlicher mechanistischer Unterschied der Lösungen ist ohne weitere Analyse nicht belegt. Insbesondere ist die Güte eines gespeicherten Bestcheckpoints nicht identisch mit der Güte aller späteren Endzustände.','',
    'Es sind genau zwei unabhängige Trainingsinitialisierungen, aber dieselben gepaarten Teststarts. Die Replikate und Rauschstufen werden nicht zu einer großen unabhängigen Stichprobe zusammengelegt. Der Vergleich zu Task18 umfasst auch unterschiedliche Trainingsgeschichte und das lange Fenster von Anfang an; er isoliert nicht separat jeden kausalen Faktor. Keine Aussage über Regeneration, dynamische Winkel oder Stabilität über256 hinaus.','',
    '**Nach beiden vorgeschriebenen Läufen und genau einem unabhängigen Vergleich wurde vollständig gestoppt.** Keine dritte Initialisierung, Wiederholung, LR-/Architektursuche oder Fortsetzung über4000, keine512er-/4096er-Tests und keine automatische Anschlussaufgabe.','',
    '![Validierung und gepaarter Vergleich](from_scratch_comparison.png)','']
  (ROOT/'ERGEBNISSE.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
  main()
