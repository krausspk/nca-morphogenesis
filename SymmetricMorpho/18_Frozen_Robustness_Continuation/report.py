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
  phases = [read('phase_200.json'),read('phase_400.json')]
  gate,selection,resume = [read(p) for p in ('pilot_decision.json','selection.json','resume_audit.json')]
  assert best==max(history,key=lambda row:score(row,history[0]))
  assert selection['selected_update']==best['update']==final['selected_update']
  assert gate['continue'] and gate['qualifying_updates']==[200]
  assert gate['last200_continuous0']>=28 and selection['finalized_before_test']
  assert hashlib.sha256((ROOT/'source_B.pt').read_bytes()).hexdigest()==SHA
  for name,entry in read('provenance.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==entry['sha256']
  for name,digest in read('hashes.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
  source = torch.load(ROOT/'source_B.pt',map_location='cpu',weights_only=True)
  states = {}
  for update in (100,200,300,400):
    state = torch.load(ROOT/f'state_{update}.pt',map_location='cpu',weights_only=False)
    assert state['update']==update and len(state['losses'])==update
    assert state['pose_counts']==[update*2]*4 and sum(state['mix_counts'])==update*8
    assert state['optimizer']['param_groups'][0]['lr']==.0001
    assert all(int(s['step'])==update for s in state['optimizer']['state'].values())
    assert all(torch.equal(state['model'][name][16],source[name][16]) for name in ('update.2.weight','update.2.bias'))
    states[update] = state
  assert read('initial.json')['optimizer_step']==0 and read('initial.json')['optimizer_moments_zero']
  assert resume['weights_adam_rng_bitwise_restored'] and resume['from_end_state_not_best']
  assert resume['state_file_sha256']==hashlib.sha256((ROOT/'state_200.pt').read_bytes()).hexdigest()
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
  tsv('Validierung.tsv',val_rows)
  tsv('Trainingshistorie.tsv',[dict(update=r['update'],mean_total_loss_last100=r.get('mean_loss_last100'),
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
  fig,axes = plt.subplots(1,3,figsize=(14,4.2),constrained_layout=True)
  for sigma,color in zip(('0','5','10'),('#444444','#0072b2','#009e73')):
    axes[0].plot([r['update'] for r in history],
      [r['validation'][sigma]['overall']['continuous_to128'] for r in history],
      'o-',color=color,label=f'σ={sigma}°',ms=4)
  axes[0].axvline(200,color='#777777',ls=':',label='Curriculumwechsel')
  axes[0].set(title='Feste Validierung bis128',xlabel='Neue Task18-Updates',ylabel='Durchgehend exakt /32',ylim=(0,34))
  axes[0].legend(fontsize=8)
  for ax,horizon in zip(axes[1:],(128,256)):
    for i,(model,label,color) in enumerate((('source','Task17-Quelle','#777777'),('continued','Task18-Kandidat','#9c3587'))):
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
  fig.suptitle(f'400 neue Updates · gewählt: Update{best["update"]} · Training nur bis t=128; Extrapolation bis t=256',fontsize=12)
  fig.savefig(ROOT/'paired_continuation.png',dpi=150,facecolor='white')
  plt.close(fig)
  timing = dict(audit_seconds=audit['elapsed_seconds'],dry_updates_discarded=3,
    dry_seconds_included_in_audit=audit['dry_seconds'],dry_seconds_per_update=audit['seconds_per_update'],
    peak_allocated_mib=audit['peak_allocated_mib'],regular_updates=400,
    phase1=phases[0],phase2=phases[1],total_update_wall_seconds=phases[-1]['train_seconds'],
    training_process_seconds=sum(p['stage_process_seconds'] for p in phases),
    final_test_seconds=final['elapsed_seconds'],validation_trajectories=len(history)*3*32,
    final_trajectories=512,train_horizon=128,test_horizon=256,sequential=True,
    gpu='physical GPU1 GTX TITAN X',torch_training='2.5.1+cu118',numpy_training='2.5.4')
  (ROOT/'timing.json').write_text(json.dumps(timing,indent=2)+'\n',encoding='utf-8')
  checks = dict(passed=True,source_and_checkpoint_hashes=True,predeclared_selection=True,
    fresh_adam_step0=True,phase2_from_end200_adam_rng_bitwise_restored=True,
    optimizer_updates=400,paired_inputs=True,individual_metrics_recounted=True,
    frozen_angle_output_row_unchanged=True,selection_before_test=True)
  (ROOT/'verification.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
  text_report(history,best,final,data,pairs,losses,audit,timing,states)
  print('One figure, complete compact tables and CPU consistency checks written.')


def text_report(history,best,final,data,pairs,losses,audit,timing,states):
  r = lambda model,sigma:data[model][str(sigma)]['overall']
  lines = ['# Task18: kontrollierte Fortsetzung und Extrapolation bis256','',
    '**Bei5° verbessert die kontrollierte Fortsetzung die durchgehende Formerhaltung auch jenseits des Trainingshorizonts.** Im neuen gepaarten Test bleiben60/64 Starts bis256 exakt, gegenüber50/64 der unveränderten Task17-Quelle. Bei0° erreichen beide64/64. Bei10° und15° ist die Robustheit weiterhin begrenzt; insbesondere gehen beim Kandidaten nach128 noch Formen verloren.','',
    'Ein Fine-Tuning-Lauf aus Task17 best.pt (dessen Update100), frischer Adam zu Beginn von Task18.200 neue Updates in PhaseI; nach positivem vorab definiertem Gate weitere200 mit höherem10°-Anteil. Gewählt wird Update400 ausschließlich anhand der festen Validierung bis128. Kein256er-Wert führte zur Nachauswahl.','',
    '## Frühe Bildung, Erhaltung128 und echte Extrapolation256','',
    'Alle Quoten beziehen sich auf dieselben64 neuen Starts proσ,16 jeφ; h, Seedorte,φ und Standardnormalfelder sind über Modelle undσ gepaart. Quelle bezeichnet hier Task17 best.pt, nicht das ursprüngliche Task11-B-Netz. Die128er-Zahlen sind Präfixe der einmaligen256er-Simulationen.','',
    table(['σ (SD)','Bildung≤48: Quelle → neu','Erhaltung128: Quelle → neu','Erhaltung256: Quelle → neu','Bedingt256: Quelle → neu'],
      [[f'{s}°',f"{r('source',s)['formed48']} → {r('continued',s)['formed48']}",
        f"{r('source',s)['continuous_to128']} → {r('continued',s)['continuous_to128']}",
        f"{r('source',s)['continuous_to256']} → {r('continued',s)['continuous_to256']}",
        f"{r('source',s)['continuous_to256']}/{r('source',s)['formed48']} → {r('continued',s)['continuous_to256']}/{r('continued',s)['formed48']}"] for s in (0,5,10,15)]),'',
    'Durchgehende Erhaltung verlangt erste Exaktheit spätestens48 und danach in jedem Schritt null Fehlerpixel seit dieser allerersten Bildung. Erholung ist kein durchgehender Erfolg. Der bedingte Nenner wird separat ausgewiesen und ersetzt nicht die primäre Quote über alle64 Starts.','',
    'Bei5° bleiben alle60 bis128 durchgehend korrekten Kandidatenstarts auch bis256 erhalten. Die Quelle verliert im unbeaufsichtigten Intervall sechs ihrer56 zuvor erhaltenen Starts und endet bei50. Der Zugewinn des Kandidaten beträgt bis256 zehn Starts (+15,6Prozentpunkte). Vier von64 Kandidatenstarts bestehen das strenge Gesamtkriterium weiterhin nicht: einer bildet erst nach48, drei verlieren nach anfänglicher Exaktheit Pixel.','',
    'Bei10° fällt die Kandidatenerhaltung zwischen128 und256 von21 auf16/64; die Quelle fällt von14 auf12/64. Bei15° fällt der Kandidat von5 auf4/64, die Quelle von2 auf0/64. Das ist eine begrenzte zeitliche Robustheit, keine umfassend stabile Lösung bei stärkeren Störungen.','',
    table(['Modell','σ','Horizont','Endexakt /64','Endfehler Mittel','Endfehler Max','End-Soft-IoU','Minimum Soft-IoU'],
      [[model,s,h,r(model,s)[f'exact{h}'],f"{r(model,s)[f'mean_errors{h}']:.6g}",
        r(model,s)[f'max_errors{h}'],f"{r(model,s)[f'mean_soft_iou{h}']:.6f}",f"{r(model,s)[f'min_soft_iou{h}']:.6f}"]
        for model in ('source','continued') for s in (0,5,10,15) for h in (128,256)]),'',
    'Endexaktheit kann wegen später Bildung oder Erholung höher sein als die strenge Erhaltung. Trotz höherer mittlerer Soft-IoU bleiben viele10°-/15°-Starts fehlerhaft. Bei0° ist die mittlere Soft-IoU des Kandidaten etwas niedriger, beide bleiben pixelgenau64/64; dies ist getrennt von der strengen Exaktheit zu beurteilen.','',
    '## Gepaarte Gewinne und Verluste','',
    table(['σ','bis t','Beide erhalten','Nur Quelle','Nur Kandidat','Keines','Netto'],
      [[p[k] for k in ('sigma','horizon','both_success','source_only','continued_only','neither','net_gain')] for p in pairs]),'',
    '### Verluste erst nach128','',
    table(['Modell','σ','Bei128 erhalten','Davon nach128 verloren','Bis256 erhalten'],
      [[model,s,r(model,s)['continuous_to128'],r(model,s)['continuous_to128']-r(model,s)['continuous_to256'],r(model,s)['continuous_to256']]
        for model in ('source','continued') for s in (0,5,10,15)]),'',
    f"`late_losses.tsv` enthält die{len(losses)} individuell identifizierten Starts, die bis128 erhalten waren und danach erstmals ausfielen. Ein Austausch des Checkpoints nach Beobachtung dieser Verluste fand nicht statt.",'',
    '## PhaseI-Gate, Curriculum und Checkpointwahl','',
    table(['Neue Updates','Mean Loss letzte100','0° Bildung / erhalten128','5° Bildung / erhalten128','10° Bildung / erhalten128','Zulässig'],
      [[x['update'],f"{x['mean_loss_last100']:.6g}" if x.get('mean_loss_last100') is not None else None,
        *[f"{x['validation'][s]['overall']['formed48']} / {x['validation'][s]['overall']['continuous_to128']}" for s in ('0','5','10')],
        'ja' if score(x,history[0])[0]>=0 else 'nein'] for x in history]),'',
    'Validierung jeweils32 feste Starts, acht jeφ, bis128. Quelle0 ist gespeichert. Neue Kandidaten benötigen32/32 frühe und durchgehend erhaltene0°-Formen. Rangfolge vorab:5°-Erhaltung,10°-Erhaltung,5°-Formation,10°-Formation, frühere Updates. Soft-IoU wird nicht zur Auswahl verwendet.','',
    'PhaseI-Gate: Quelle5°28/32; Update200 erreicht30/32, also die geforderte Verbesserung um mindestens2/32. Der letzte200er-Zustand erhält0°32/32 und besteht damit auch die Mindestschwelle28/32. Update100 qualifiziert nicht für die Fortsetzung; Update200 qualifiziert. `pilot_decision.json` wurde vor PhaseII geschrieben.','',
    'PhaseII verwendet20%0°/40%5°/40%10° statt25%/50%/25%. Sie lädt explizit die200er-Endgewichte, Adam-Momente/Zähler und alle vier RNG-Zustände. Bitgleiche Wiederherstellung wurde vor dem ersten neuen Update geprüft und in `resume_audit.json` protokolliert. Es gab keinen Rücksprung auf einen retrospektiven Bestzustand und keinen zweiten Trainingslauf. Die Historie und100er-/200er-/300er-/400er-Zustände bleiben erhalten.','',
    f"Nach400 Updates wählt die unveränderte Regel Update{best['update']} mit0°32/32,5°32/32 und10°13/32. Diese Entscheidung samt Checkpointhash steht vor dem Test in `selection.json`. Wegen der geänderten Störmischung sind die Trainingslossmittel zwischen PhaseI undII nicht unmittelbar vergleichbar. In den validierten Kontrollpunkten wurde kein Anstieg der Soft-IoU bei gleichzeitig fallender strenger Erhaltungszahl als Erfolg verwendet; maßgeblich bleibt stets das exakte Kriterium.",'',
    '## Ausfälle, Erholung und Posen','',
    table(['Modell','σ','Median erste Bildung','Ausfälle≤128 / ≤256','Erholt≤128 / ≤256','Median erster Fehler≤128 / ≤256','Falsche exakte Pose irgendwann'],
      [[model,s,r(model,s)['first_exact_median'],f"{r(model,s)['failed_after_formation128']} / {r(model,s)['failed_after_formation256']}",
        f"{r(model,s)['recovered128']} / {r(model,s)['recovered256']}",
        f"{r(model,s)['first_failure_median128']} / {r(model,s)['first_failure_median256']}",r(model,s)['wrong_pose_exact_ever']]
        for model in ('source','continued') for s in (0,5,10,15)]),'',
    'Bildungsmediane umfassen alle bis256 irgendwann exakten Formen; die frühe Quote verlangt≤48. Fehlermediane sind nur unter den jeweils ausgefallenen Starts definiert und sind kein Erfolgsranking. None/—bedeutet kein beobachtetes Ereignis. `test_organisms.tsv` speichert erste Bildung, ersten Verlust und erste Erholung als absolute Schritte; nicht beobachtet ist−1.','',
    table(['σ','φ','Bildung: Quelle → neu','Erhaltung128: Quelle → neu','Erhaltung256: Quelle → neu'],
      [[s,phi,*[f"{data['source'][str(s)]['per_phi'][str(phi)][key]} → {data['continued'][str(s)]['per_phi'][str(phi)][key]}" for key in ('formed48','continuous_to128','continuous_to256')]] for s in (0,5,10,15) for phi in (0,90,180,270)]),'',
    'Jede Posegruppe hat16 Starts. Alle Zahlen gelten nur für die durchφ vorgeschriebene seed-relative F-Pose; andere exakte Orientierungen wären Fehlschläge. Sämtliche übrigen Kennzahlen jeσ undφ stehen in `final_summary.tsv` und `Validierung.tsv`. Kleine Posegruppen und ein einzelner Trainingslauf erlauben keine allgemeine Replikationsrate oder Aussage über Orientierungsasymmetrien.','',
    '## Audit, Aufwand und Grenzen','',
    f"Quellhash und unveränderte B-Regel bestanden. Alle Winkel waren im Audit über128 und im finalen Test über256 Schritte bitgenau konstant. Der Loss bei128 hat einen ununterbrochenen Pfad zum anfänglichen h (Gradientennorm{audit['late_gradient']['initial_h_gradient_norm']:.6g}); h-Ausgangszeilen-Gradient{audit['late_gradient']['h_update_gradient_norm']:.6g}, Winkelausgangszeile exakt null. Keine Zielwinkel im F, Winkelregularisierung oder zusätzliche Kopplung. C4-/Torusmaskenprüfung und Warmup-Reset bestanden.",'',
    f"Drei verworfene Dry-Updates: {audit['dry_seconds']:.3f}s, {audit['seconds_per_update']:.5f}s/Update, Peak{audit['peak_allocated_mib']:.1f}MiB. Aktive Grenzen0,5s/Update und9216MiB wurden eingehalten. Audit einschließlich Dry/Setup:{audit['elapsed_seconds']:.3f}s.400 reguläre Update-Walltime:{timing['total_update_wall_seconds']:.3f}s. Beide Trainingsprozesse einschließlich Setup/Validierung/Ausgabe zusammen:{timing['training_process_seconds']:.3f}s. Finaler einmaliger Test:{final['elapsed_seconds']:.3f}s für512 Trajektorien bis256. Validierung:{timing['validation_trajectories']} Trajektorien bis128, in den Prozesszeiten enthalten. Alles seriell auf zugewiesener GPU1; Walltime, keine reinen CUDA-Kernelzeiten.",'',
    f"Trainingsmischung PhaseI σ0°/5°/10°: {states[200]['mix_counts']} von1600. PhaseII: {[b-a for a,b in zip(states[200]['mix_counts'],states[400]['mix_counts'])]} von1600. Insgesamt400 neue Updates mit frischem Adam zu Beginn, Endzähler400 (keine Übernahme des100er-Task17-Adamzählers). Alle Posen pro Phase exakt400 Beispiele, insgesamt800 jeφ. Separate Seeds und vollständige Wiederaufnahmezustände stehen in README und Checkpoints.",'',
    f"Quelle Task17 Update100 SHA-256 `{SHA}`. Gewähltes `best.pt` nach{best['update']} neuen Task18-Updates SHA-256 `{read('hashes.json')['best.pt']}`. Checkpoint-/Provenienzhashes, Optimizerzähler und Lernrate, eingefrorene unbenutzte Ausgangszeile, Auswahlregel und individuelle gepaarte Erfolgszahlen wurden CPU-seitig nachgerechnet. Ergebnis:`verification.json`; sämtliche Ein-/Ausgabedateien werden zusätzlich durch `manifest.sha256` gesichert. Ältere Aufgabenordner bleiben unverändert.",'',
    'Die Fortsetzung verbessert bei5° die beobachtete strenge Erhaltung und trägt hier bis zum unbeaufsichtigten256er-Horizont. Das ist ein begrenzter positiver Befund für diese Startverteilung. Bei10°/15° gehen nach128 weiterhin Formen verloren; dort ist die Lösung trotz besserer Mittelwerte nur eingeschränkt robust. Ein einzelner gelernter Ausgangspunkt, ein Fine-Tuning-Lauf und64 gepaarte Starts jeσ belegen keine allgemeine Erfolgswahrscheinlichkeit. Es wurde kein separater Trainingsarm ohne Curriculum ergänzt; ein isolierter kausaler Beitrag des Curriculumwechsels ist daher nicht bestimmt.','',
    '**Nach400 Updates und genau einem gepaarten256er-Test wurde vollständig gestoppt.** Kein Neutraining, keine weiteren Replikate/Parameterreihen, keine Nachauswahl oder Optimierung auf256, keine512er-/4096er-Tests. Das ursprüngliche Task11-B-Modell wurde nur archiviert und als optionale dritte Testvariante ausgelassen. Keine vollständigen16D-/Spektralanalysen oder Vollgittertrajektorien.','',
    '![Validierung,128er-Erhaltung und256er-Extrapolation](paired_continuation.png)','']
  (ROOT/'ERGEBNISSE.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
  main()
