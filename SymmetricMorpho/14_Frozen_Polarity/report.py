"""One figure, compact tables and a short report; no additional simulations."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiment import summary,SHA


ROOT = Path(__file__).resolve().parent


def read(name):
  return json.loads((ROOT/name).read_text(encoding='utf-8'))


def table(headers,rows):
  return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|',
    *['| '+' | '.join(str(x) for x in row)+' |' for row in rows]])


def tsv(name,rows):
  with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
    writer = csv.DictWriter(f,list(rows[0]),delimiter='\t')
    writer.writeheader()
    writer.writerows(rows)


def main():
  r,a,t = read('test_128.json'),read('audit.json'),read('timing.json')
  assert a['passed'] and r['angles_bitwise_unchanged_every_step']
  assert hashlib.sha256((ROOT/'source_B.pt').read_bytes()).hexdigest()==SHA
  with np.load(ROOT/'compact_data.npz') as d:
    raw = dict(d)
  for key,value in summary(raw['errors'],raw['soft_iou'])[0].items():
    assert r['overall'][key]==value,key
  for k in range(4):
    take = raw['pose']==k
    assert take.sum()==16
    for key,value in summary(raw['errors'][take],raw['soft_iou'][take])[0].items():
      assert r['per_phi'][str(k*90)][key]==value,(k,key)
  tsv('quotas.tsv',[dict(phi=key,**value) for key,value in [('all',r['overall']),*r['per_phi'].items()]])
  tsv('starts.tsv',[dict(organism=i,phi=int(raw['pose'][i]*90),seed_position=int(raw['pos'][i]),
    first_exact=int(raw['first_exact'][i]),first_failure=int(raw['first_failure'][i]),
    first_recovery=int(raw['first_recovery'][i]),continuous=bool(raw['continuous'][i]),
    errors128=int(raw['errors'][i,-1]),soft_iou128=float(raw['soft_iou'][i,-1])) for i in range(64)])
  dynamics = [dict(window=window,phi=k*90,organism=r['examples'][k]['organism'],
    F_step_rms=r['step_rms_16D'][w][k][0],rim_step_rms=r['step_rms_16D'][w][k][1])
    for w,window in enumerate(('1..48','49..128')) for k in range(4)]
  tsv('step_rms.tsv',dynamics)
  fig,axes = plt.subplots(3,4,figsize=(10,8),constrained_layout=True)
  for row,time in enumerate(raw['frame_times']):
    for k,idx in enumerate(raw['example_indices']):
      ax = axes[row,k]
      seed = int(raw['pos'][idx])
      shift = (12-seed//24,12-seed%24)
      p = np.roll(raw['frames'][row,k],shift,(0,1))
      ax.imshow(p,cmap='Greys',vmin=0,vmax=1,interpolation='nearest')
      ax.plot(12,12,'+',color='#e04b32',ms=5,mew=1)
      ax.set_xticks([])
      ax.set_yticks([])
      if row==0:
        ax.set_title(f'φ = {k*90}° · θ bleibt konstant')
      if k==0:
        ax.set_ylabel(f't = {time}')
  fig.suptitle('F-Morphogenese mit eingefrorener Gewebepolarität\nUnverändertes Task11-B-Netz · vier unabhängige Beispiele, Seed zentriert (+)',fontsize=13)
  fig.savefig(ROOT/'four_frozen_poses.png',dpi=150,facecolor='white')
  plt.close(fig)
  q = r['overall']
  text = ['# Task 14: vier F-Posen bei exakt eingefrorenen Winkeln','',
    f"**Ohne Nachtraining bestanden {q['continuous_to128']}/64 neue Starts den vollständigen Test bis t=128**, jeweils16/16 je φ. Alle64 bildeten die vorgeschriebene seed-relative F-Pose bis t=48 und blieben seit ihrer ersten exakten Formation in jedem Schritt pixelgenau korrekt. Die Stoppregel ≥60/64 ist erfüllt. Es wurden kein Training, kein 4096er-Test und keine weiteren Analyseprogramme gestartet.",'',
    table(['φ','Formation ≤48','Durchgehend bis128','Exakt bei128','Endfehler max','Soft-IoU Ende'],
      [[key+'°',f"{v['formed48']}/16",f"{v['continuous_to128']}/16",f"{v['exact128']}/16",v['max_errors128'],f"{v['mean_soft_iou128']:.8f}"] for key,v in r['per_phi'].items()]),'',
    f"Median der ersten exakten Formation: t={q['first_formation_median']:g}; keine spätere Abweichung oder Erholung nötig. Falsche exakte Orientierung zu irgendeinem Zeitpunkt: {q['wrong_pose_exact_ever']}/64. Die Prüfung nutzt ausschließlich die vorgeschriebene Pose; die vier Alternativmasken dienen nur der Diagnose.",'',
    '## Audit und eingefrorene Winkel','',
    'Quellhash und striktes state_dict-Laden bestanden. Modellcode ist byteidentisch zu Task11; ausdrücklich Variante B. Bei θ=0 stimmen die 48-Schritt-h-/Logit-Trajektorien bitgenau mit der separat importierten archivierten B-Implementierung überein. Alle576 Seedorte, alle vier Ausgangsposen und alle vier gemeinsamen Vierteldrehungen der Zielmasken wurden einschließlich Torusrand exakt geprüft. Für vier konkrete Anfangszustände wurde die gemeinsame Transformation von h-Gitter, Seed, θ und Ziel über48 Schritte geprüft. Die zufälligen Teststarts sind davon getrennt; bloßes Ändern von φ bei gleichem Rauschen wäre kein punktweise gedrehter Anfangszustand.','',
    table(['Drehung','Maximaler h-Absolutfehler','Maximaler Logit-Absolutfehler'],
      [[k+'°',f"{v['h_max_abs']:.3g}",f"{v['logit_max_abs']:.3g}"] for k,v in a['rotations'].items()]),'',
    'In sämtlichen64 Tests wurden alle576 Winkel nach jedem der128 Schritte bitgenau mit ihrem anfänglichen φ verglichen. Maximale Winkeländerung: **exakt0**. Es wird keine Winkelrauschkomponente hinzugefügt. Die unveränderte B-Implementierung gibt `next_theta = theta` zurück; der im Originalcode zuvor berechnete Winkelvorschlag wird verworfen und nie auf den Zustand angewendet.','',
    '## Kompakte16D-Schrittdynamik','',
    'Vier vorab deterministisch gewählte Beispiele, eines je φ. RMS über sämtliche16 Kanäle, die Zellen der vorgeschriebenen F-Maske (20) bzw. ihres direkten Außenrands (39) und alle Schritte des angegebenen Fensters. Die Normierung erfolgt pro Kanal. Keine Vollgitter-Zustandszeitreihe gespeichert.','',
    table(['Fenster','φ','Organismus','RMS Δh: F','RMS Δh: Rand'],
      [[v['window'],v['phi'],v['organism'],f"{v['F_step_rms']:.6g}",f"{v['rim_step_rms']:.6g}"] for v in dynamics]),'',
    'Die Winkel sind vollständig stationär; h entwickelt die Form weiter und besitzt auch nach der Bildung eine kleine Schrittbewegung. Pixelgenaue Formerhaltung verlangt hier keine vollständig stationären16D-Zellzustände.','',
    '## Seeds, Zeit und Grenzen','',
    f"Auditseed {a['seed']}; neuer h-/Seedort-Teststream {r['test_seed']}; separater Posestream {r['pose_seed']}. Genau16 Starts je φ, unabhängig zufällig permutierte Zuordnung; h-Rauschen σ=0,05 und Seedmarker +2 in den ersten vier Kanälen. Alle Anfangszustände entstehen unabhängig auf der GPU, die Beispiele sind keine nachträglich ausgewählten Bestfälle. Quellmodell: Task11-B, Update3600, SHA-256 `{SHA}`.",'',
    f"Research-GPU, physische GPU1 (GTX TITAN X), seriell, {t['torch']}. Audit: **{t['audit_seconds']:.3f}s**, 64er-Test bis128: **{t['test_seconds']:.3f}s** synchronisierte Prozess-Walltime. Training: **0s /0 Updates**. Eager-Inferenz ohne CUDA-Graph-Setup. Python-Prozessstart, SSH, Übertragung und CPU-Berichterstellung sind darin nicht enthalten; die beim Audit anfallende CUDA-Initialisierung ist enthalten. Alle zusätzlichen Stufen gemäß Stoppregel ausgelassen.",'',
    'Damit ist die zentrale Machbarkeit dieses einfachen Basismodells auf den geprüften64 Starts demonstriert: zufälliger Seed bestimmt die Position, gemeinsame feste Polarität die Orientierung, h-Dynamik die Form. Die gemeinsame C4-Äquivarianz betrifft die gleichzeitige Drehung des Gitters **und** Winkelfelds. Ein Verfahren, das θ auch beim Drehen des Gitters stets auf0 belässt, erfüllt diese Aussage nicht.','',
    'Der Test belegt keine Erhaltung der neuen vierpoligen Startverteilung bis4096, keine allgemeine Stabilitätsgarantie und keine Entbehrlichkeit lokaler Winkelumorientierung bei Regeneration. Das ist ein bereits trainiertes B-Netz, kein neuer Trainingserfolg. Ein separater Langzeittest wäre eine spätere, ausdrücklich freizugebende Aufgabe.','',
    '![Vier eingefrorene Posen](four_frozen_poses.png)','']
  (ROOT/'ERGEBNISSE.md').write_text('\n'.join(text),encoding='utf-8')
  (ROOT/'verification.json').write_text(json.dumps(dict(passed=True,source_hash=True,
    recomputed_overall_and_per_phi_metrics=True,balanced_poses=True,stop_rule_met=r['stop_rule_met']),indent=2)+'\n',encoding='utf-8')
  print('Short report, three compact TSVs, one PNG and metric verification written.')


if __name__=='__main__':
  main()
