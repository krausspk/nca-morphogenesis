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
  state = torch.load(ROOT/'state_400.pt',map_location='cpu',weights_only=False)
  assert state['update']==400 and len(state['losses'])==400
  assert set(state['rng'])=={'h','pose','z','mixture'}
  assert state['pose_counts']==[800]*4 and sum(state['mix_counts'])==3200
  assert all(int(s['step'])==400 for s in state['optimizer']['state'].values())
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
  tsv('training.tsv',[dict(update=i+1,morphology_loss=v) for i,v in enumerate(state['losses'])])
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
  axes[0].axvline(best['update'],color='#9c3587',ls=':',label=f'gewählt: Update{best["update"]}')
  axes[0].set(title='Feste Validierung · 32 Starts je σ',xlabel='Neue Adam-Updates',ylabel='Durchgehend exakt bis t=128',ylim=(0,34))
  axes[0].legend(fontsize=9)
  for i,(name,label,color) in enumerate((('original','Original B','#777777'),('finetuned','Nachtraining','#9c3587'))):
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
  fig.suptitle(f'Ein Ausgangsnetz · 400 Updates ausgeführt · gewählter Checkpoint: Update{best["update"]}',fontsize=12)
  fig.savefig(ROOT/'paired_robustness.png',dpi=150,facecolor='white')
  plt.close(fig)
  timing = dict(audit_seconds=audit['elapsed_seconds'],discarded_smoke_updates=20,
    smoke_seconds_included_in_audit=audit['smoke_seconds'],regular_updates=400,
    update_wall_seconds=state['train_seconds'],
    training_process_wall_seconds_approx=17,training_log_birth_unix_seconds=1795092737,
    training_complete_mtime_unix_seconds=1795092754,
    process_timing_method='Server stat %W for train400.log to stat %Y for phase_400.json; ~1s resolution, includes startup/capture/validation/output.',
    final_test_seconds=final['elapsed_seconds'],validation_trajectories=5*3*32,final_test_trajectories=512,
    gpu='physical GPU1, GTX TITAN X',torch_training='2.5.1+cu118',numpy_training='2.5.4',sequential=True)
  (ROOT/'timing.json').write_text(json.dumps(timing,indent=2)+'\n',encoding='utf-8')
  (ROOT/'verification.json').write_text(json.dumps(dict(passed=True,checkpoint_hashes=True,
    source_copy_hashes=True,predeclared_selection=True,actual_optimizer_updates=400,
    frozen_unused_angle_row_unchanged=True,paired_final_inputs=True,recounted_individual_outcomes=True),indent=2)+'\n',encoding='utf-8')
  lines = ['# Task16: kurzes Nachtraining auf statische Winkelunordnung','',
    '**Das Hauptziel wurde nicht erreicht.** Der nach vorab festgelegter Validierungsregel gewählte200er-Kandidat erhält bei0° die Zuverlässigkeit, verschlechtert im neuen gepaarten Test aber die durchgehende5°-Erhaltung von42/64 auf35/64. Frühe Formation und mittlere Endfehlpixel verbessern sich dort gleichzeitig. Ein günstigerer früher Morphologie-Loss belegt somit keine bessere Formerhaltung.','',
    'Ein Fine-Tuning-Lauf aus dem unveränderten Task11-B-Netz,400 neue Adam-Updates. Keine dynamischen Winkel, Architekturänderungen oder Zusatzverluste. Die optionale800er-Stufe wurde wegen deutlicher0°-Regressionsprobleme im400er-Zustand verworfen. Der finale Test wurde einmalig nach Auswahl durchgeführt; es folgte keine weitere Checkpointsuche.','',
    '## Vorher/Nachher auf denselben neuen Starts','',
    'Je64 neue Starts,16 je φ; exakt dieselben h-Felder, Seedorte, φ und Standardnormalfelder über beide Modelle und σ-Stufen. Primärer Vergleich ist das hier ebenfalls ausgewertete Originalmodell. Die älteren Task15-Zahlen43/64 bei5° gehören zu einem anderen Seed und werden nicht mit dem Kandidaten vermischt.','',
    table(['σ (SD)','Formation ≤48: Original → neu','Durchgehend bis128: Original → neu','Exakt128: Original → neu','Endfehler Mittel: Original → neu','Endfehler max: Original → neu','Soft-IoU: Original → neu'],
      [[f'{sigma}°',*[f"{results['original'][str(sigma)]['overall'][key]} → {results['finetuned'][str(sigma)]['overall'][key]}" for key in ('formed48','continuous_to128','exact128')],
        f"{results['original'][str(sigma)]['overall']['mean_errors128']:.4g} → {results['finetuned'][str(sigma)]['overall']['mean_errors128']:.4g}",
        f"{results['original'][str(sigma)]['overall']['max_errors128']} → {results['finetuned'][str(sigma)]['overall']['max_errors128']}",
        f"{results['original'][str(sigma)]['overall']['mean_soft_iou128']:.6f} → {results['finetuned'][str(sigma)]['overall']['mean_soft_iou128']:.6f}"] for sigma in (0,5,10,15)]),'',
    'Die Erfolgsnenner sind jeweils64. Durchgehend bedeutet: erste exakte vorgeschriebene Pose spätestens48, danach kein einziger Fehlerpixel bis128. Endexaktheit oder spätere Erholung allein genügt nicht.15° war nicht Bestandteil der Trainingsmischung;30° und alle längeren Horizonte wurden ausgelassen.','',
    table(['σ','Beide erhalten','Nur Original erhalten','Nur Kandidat erhalten','Keines erhalten','Nettoänderung'],
      [[r[k] for k in ('sigma_degrees','both_success','original_only','finetuned_only','neither','net_success_change')] for r in discordance]),'',
    '## Frühe Auswahl und Pilotentscheidung','',
    'Striktes0°-Gate: mindestens die32/32 frühen und32/32 durchgehend korrekten Quellmodell-Validierungsstarts. Danach lexikographisch:5° durchgehend,5° früh gebildet,10° durchgehend,10° früh gebildet, frühere Updates. Diese Regel wurde in `criteria.json` und Code vor dem GPU-Lauf fixiert. Quelle0 war verpflichtender Kandidat. Alle Zahlen der folgenden Tabelle beziehen sich auf dieselben32 festen Validierungsstarts jeσ bis128.','',
    table(['Update','Mean Trainingsloss letzte100','0° Formation / Erhaltung','5° Formation / Erhaltung','10° Formation / Erhaltung','0°-Gate zulässig'],
      [[r['update'],f"{r['mean_loss_last100']:.6f}" if 'mean_loss_last100' in r else '—',
        *[f"{r['validation'][s]['overall']['formed48']} / {r['validation'][s]['overall']['continuous_to128']}" for s in ('0','5','10')],
        'ja' if score(r,history[0])[0]>=0 else 'nein'] for r in history]),'',
    f"Der aktuelle400er-Zustand formt bei0° zunächst32/32 exakte F, erhält danach aber0/32 durchgehend und ist bei128 in0/32 exakt (jeweils ein falsches Endpixel). Median des ersten Fehlerschritts: {history[-1]['validation']['0']['overall']['first_failure_median']}. Die Voraussetzung für eine regressionsfreie Fortsetzung ist damit nicht erfüllt. Trotz sinkenden frühen Trainingsverlusts wird bei400 gestoppt. `last_400.pt` und vollständige Adam-/RNG-Zustände bleiben erhalten.",'',
    'Das Gate und der geringfügige5°-Validierungsgewinn19→20 wählen Update200; Update300 erfüllt zwar0°, hat bei5° aber nur13/32 Erhaltung. Der geringe, auf32 Validierungsstarts ausgewählte Gewinn überträgt sich nicht auf den unabhängigen64er-Test. Das negative Testergebnis führte zu keinem Ausweichen auf andere Checkpoints.','',
    '## Ausfälle, Erholung und vier Orientierungen','',
    table(['Modell','σ','Früh gebildet /64','Nach erster Bildung ausgefallen','Erholt','Median erste Bildung','Median erster Fehler','Falsche exakte Pose irgendwann'],
      [[name,sigma,r['overall']['formed48'],r['overall']['failed_after_formation'],r['overall']['recovered'],r['overall']['first_exact_median'],r['overall']['first_failure_median'],r['overall']['wrong_pose_exact_ever']]
       for name,cases in results.items() for sigma,r in cases.items()]),'',
    'Bildungsmediane beziehen sich auf alle bis128 irgendwann exakt gebildeten Starts; die separate frühe Formation verlangt≤48. Fehlermediane berücksichtigen nur Starts mit einem Fehler nach erster Exaktheit. Bei5° fallen im Original18 zunächst exakte Starts aus, im Kandidaten28. Dessen kleinere mittlere Endfehlerzahl bedeutet hier häufiger kleine Abweichungen statt zuverlässiger pixelgenauer Erhaltung.','',
    table(['σ','φ','Original: Formation / erhalten / Endexakt','Kandidat: Formation / erhalten / Endexakt'],
      [[sigma,phi,*[' / '.join(str(results[name][str(sigma)]['per_phi'][str(phi)][key]) for key in ('formed48','continuous_to128','exact128')) for name in ('original','finetuned')]]
       for sigma in (0,5,10,15) for phi in (0,90,180,270)]),'',
    'Alle Gruppen haben16 Starts. Die Posen sind strikt durch φ vorgegeben; es gibt keine Best-of-four-Wertung. Die kleinen Gruppen erlauben keine belastbare Aussage über generelle Unterschiede zwischen Orientierungen. `final_summary.tsv` enthält alle Kennzahlen auch jeφ, `test_organisms.tsv` die512 einzelnen Verläufe als kompakte Ereignis-/Endwerte.','',
    '## Audit, Aufwand und Reproduktion','',
    f"Quellhash, B-Variante, verrauschte48-Schritt-Winkelkonstanz, Zielrotation, h-Autograd und bitgleicher0°-Rollout zum Archiv bestanden. Norm des h-Ausgangszeilen-Gradienten im Audit: {audit['h_update_gradient_norm']:.6f}; Winkel-Ausgangszeile exakt null. Auch nach400 Updates ist diese unbenutzte Zeile bytegleich zum Quellmodell. Graph-Capture setzt Gewichte und Adam-Momente auf den Quellzustand zurück. Der frische reguläre Adam startet beiSchritt0. Die vier verwendeten Datenstreams und Adam-Momente sind vollständig gespeichert.",'',
    f"20 verworfene Smoke-Updates: {audit['smoke_seconds']:.3f}s ({audit['seconds_per_update']:.5f}s/Update), im Auditgesamtaufwand von {audit['elapsed_seconds']:.3f}s enthalten.400 reguläre Updates: {state['train_seconds']:.3f}s gemessene Update-Walltime. Gesamter Trainingsprozess einschließlich Initialisierung, Capture, fünf dreistufigen Validierungen und Ausgabe: ca.17s (serverseitige Log-/Abschlussdateizeiten, etwa1s-Auflösung). Finaler gepaarter Test: {final['elapsed_seconds']:.3f}s für512 kurze Trajektorien. Die480 Validierungstrajektorien sind im Trainingsprozess enthalten. Alle GPU-Jobs liefen seriell auf physischer GPU1. Keine profilerbasierte reine Kernelzeit behauptet.",'',
    f"Tatsächliche Trainingshäufigkeiten σ0°/5°/10°: {state['mix_counts']} von3200 Beispielen; Posen exakt{state['pose_counts']}. Generatorschema und sämtliche Seeds stehen in README: Training165720, Validierung165730, finaler Test165740, Pose jeweils+2000000, z jeweils+2, Trainingsmischung+3. Task15-Daten wurden nicht zur Auswahl benutzt.",'',
    f"Quelle SHA-256 `{SHA}`. Gewählter Checkpoint `best.pt`, Update{best['update']}, SHA-256 `{read('hashes.json')['best.pt']}`. `hashes.json` sichert außerdem End- und Fortsetzungszustände. Das CPU-Berichtsprogramm hat Dateihashes, Auswahlregel, tatsächliche400 Optimizerupdates, Paarung der Testeingaben und Einzelereigniszahlen nachgerechnet; Ergebnis `verification.json`.",'',
    'Der erste Start stoppte bereits beim Python-Import an einer unbenutzten, aus der alten Trainingsdatei übernommenen Validierungsabhängigkeit. Diese wurde entfernt, bevor Audit, Smoke oder Training begannen; `setup_import_failure.log` bleibt dokumentiert. Es gab dadurch keinen zweiten regulären Lauf und keine Änderung der Daten-/Auswahlregel.','',
    '## Schlussfolgerung und Grenzen','',
    'Der kurze Versuch verbessert die frühe Bildung und einige Endqualitätsmaße unter statischem Winkelrauschen. Für das zentrale Ziel einer zuverlässig **durchgehend** korrekten5°-Morphogenese ist er jedoch negativ:42→35/64. Bei0° erhält der ausgewählte Kandidat64/64, während andere Zwischenzustände trotz perfekter früher Formation schwere Erhaltungsregressionen zeigen.10° steigt von8→11/64 und15° von0→1/64; das sind kleine beobachtete Gewinne, kein Nachweis breit robuster Stabilität.','',
    'Es wurde ein bereits trainiertes Netz nachtrainiert, keine Serie unabhängiger Netze. Die Ergebnisse erlauben keine allgemeine Erfolgswahrscheinlichkeit, keine Aussage über Vorteile dynamischer Winkel und keine Langzeitgarantie bis4096. Es erfolgten keine weiteren Trainingsupdates, Versuchsarme, Dosen oder Langzeitsimulationen. Die wenigen optionalen Beispielsnapshots wurden zur Kostenbegrenzung weggelassen.','',
    '![Validierung und gepaarter Kurztest](paired_robustness.png)','']
  (ROOT/'ERGEBNISSE.md').write_text('\n'.join(lines),encoding='utf-8')
  print('CPU-only report complete: one figure, compact tables and checkpoint/data verification.')


if __name__=='__main__':
  main()
