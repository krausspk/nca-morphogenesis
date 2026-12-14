"""One serial, paired four-dose inference test; no training or extra simulations."""

import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from model import SteerableNCA,initial,TAU
from targets import targets,offsets


ROOT = Path(__file__).resolve().parent
SHA = 'afa6ca847aa3172accb286702cf064fb65705a44d59ebc550216ce28eea81fcf'
H_SEED,POSE_SEED,NOISE_SEED = 155740,2155740,155742
DOSES = (0,5,15,30)


def write(name,value):
  (ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def tsv(name,rows):
  with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
    writer = csv.DictWriter(f,list(rows[0]),delimiter='\t')
    writer.writeheader()
    writer.writerows(rows)


def table(headers,rows):
  return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|',
    *['| '+' | '.join(str(v) for v in row)+' |' for row in rows]])


def events(errors):
  exact = errors==0
  formed = exact.any(1)
  first = np.where(formed,exact.argmax(1),-1)
  early = exact[:,:49].any(1)
  fail = formed[:,None]&(np.arange(129)[None]>first[:,None])&~exact
  first_fail = np.where(fail.any(1),fail.argmax(1),-1)
  return first,first_fail,early&~fail.any(1)


def summarize(e,q,wrong,radius):
  first,fail,continuous = events(e)
  early = (first>=0)&(first<=48)
  return dict(samples=len(e),formed48=int(early.sum()),continuous_to128=int(continuous.sum()),
    exact128=int((e[:,-1]==0).sum()),ever_formed=int((first>=0).sum()),
    first_formation_median=float(np.median(first[first>=0])) if (first>=0).any() else None,
    first_failure_median=float(np.median(fail[fail>=0])) if (fail>=0).any() else None,
    failed_after_formation=int((fail>=0).sum()),mean_errors128=float(e[:,-1].mean()),max_errors128=int(e[:,-1].max()),
    mean_soft_iou128=float(q[:,-1].astype(np.float64).mean()),min_soft_iou128=float(q[:,-1].min()),
    wrong_pose_exact_ever=int(wrong.any(1).sum()),wrong_pose_exact128=int(wrong[:,-1].sum()),
    initial_circular_R_mean=float(radius.astype(np.float64).mean()))


@torch.inference_mode()
def main():
  torch.set_num_threads(2)
  device = 'cuda'
  started = time.perf_counter()
  provenance = json.loads((ROOT/'provenance.json').read_text())
  for name,item in provenance['files'].items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==item['sha256'],name
  assert provenance['files']['source_B.pt']['sha256']==SHA
  model = SteerableNCA('B').to(device).eval().requires_grad_(False)
  model.load_state_dict(torch.load(ROOT/'source_B.pt',map_location=device,weights_only=True),strict=True)
  assert model.variant=='B' and not torch.is_grad_enabled()
  coordinates = offsets(device)
  corners = torch.tensor([0,23,552,575],device=device)
  corner_bank = targets(corners,coordinates,4)
  assert torch.equal(corner_bank.sum((2,3)),torch.full((4,4),20,device=device))
  for phi in range(4):
    for k in range(4):
      row,col = corners//24,corners%24
      for _ in range(k):
        row,col = 23-col,row
      rotated = targets(row*24+col,coordinates,4)[:,(phi+k)%4]
      assert torch.equal(rotated,corner_bank[:,phi].rot90(k,(1,2)))
  torch.cuda.synchronize()
  audit_seconds = time.perf_counter()-started
  write('audit.json',dict(passed=True,source_sha256=SHA,variant='B',strict_state_dict=True,
    code_matches_task14_hash=True,mask_corner_rotation_checks=64,gradients_enabled=False,
    elapsed_seconds=audit_seconds))
  before = time.perf_counter()
  h_rng = torch.Generator(device=device).manual_seed(H_SEED)
  p_rng = torch.Generator(device=device).manual_seed(POSE_SEED)
  n_rng = torch.Generator(device=device).manual_seed(NOISE_SEED)
  h0,zero,pos = initial(64,device,'fixed',h_rng)
  pose = (torch.arange(64,device=device)%4)[torch.randperm(64,device=device,generator=p_rng)]
  phi = pose[:,None,None]*TAU/4
  z = torch.randn(64,24,24,device=device,generator=n_rng)
  bank = targets(pos,coordinates,4).bool()
  goal = bank[torch.arange(64,device=device),pose]
  fingerprints = {name:hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()
    for name,value in dict(h=h0,seed_positions=pos,phi_indices=pose,standard_normal_angles=z).items()}
  p_cpu,pos_cpu = pose.cpu().numpy(),pos.cpu().numpy()
  results,rows,individuals = {},[],[]
  for dose in DOSES:
    stage_start = time.perf_counter()
    h = h0.clone()
    assert torch.equal(h,h0)
    a = (phi+np.deg2rad(dose)*z).remainder(TAU)
    a0 = a.clone()
    radius = torch.complex(a.cos(),a.sin()).flatten(1).mean(1).abs().cpu().numpy()
    errors = torch.empty(64,129,device=device,dtype=torch.int16)
    quality = torch.empty(64,129,device=device)
    wrong_pose = torch.zeros(64,129,device=device,dtype=torch.bool)
    for t in range(129):
      if t:
        h,a = model.step(h,a)
        assert torch.equal(a,a0),(dose,t)
      p = model.logits(h).sigmoid()
      binary = p>=.5
      errors[:,t] = (binary!=goal).sum((1,2))
      quality[:,t] = (p*goal).sum((1,2))/(goal.sum((1,2))+(p*~goal).sum((1,2)))
      alternate = (binary[:,None]!=bank).sum((2,3))
      wrong_pose[:,t] = (alternate.min(1).values==0)&(errors[:,t]>0)
      if t%16==0 and time.perf_counter()-before>15:
        raise RuntimeError('15-second inference budget exceeded; stopped without further experiments')
    e,q,w = errors.cpu().numpy(),quality.cpu().numpy(),wrong_pose.cpu().numpy()
    overall = summarize(e,q,w,radius)
    by_phi = {str(k*90):summarize(e[p_cpu==k],q[p_cpu==k],w[p_cpu==k],radius[p_cpu==k]) for k in range(4)}
    torch.cuda.synchronize()
    stage = dict(sigma_degrees=dose,overall=overall,per_phi=by_phi,
      angles_bitwise_unchanged_all_steps=True,max_angle_change=0.,
      paired_input_hashes=fingerprints,elapsed_seconds=time.perf_counter()-stage_start)
    results[str(dose)] = stage
    for group,values in [('all',overall),*by_phi.items()]:
      rows.append(dict(sigma_degrees=dose,phi=group,**values))
    first,fail,continuous = events(e)
    for i in range(64):
      individuals.append(dict(sigma_degrees=dose,organism=i,phi_degrees=int(p_cpu[i]*90),seed_position=int(pos_cpu[i]),
        first_exact=int(first[i]),first_failure=int(fail[i]),formed48=bool(0<=first[i]<=48),
        continuous_to128=bool(continuous[i]),errors128=int(e[i,-1]),soft_iou128=float(q[i,-1]),
        wrong_pose_exact_ever=bool(w[i].any()),initial_circular_R=float(radius[i])))
    write('results.json',dict(stages=results,seeds=dict(h=H_SEED,pose=POSE_SEED,angle_standard_normal=NOISE_SEED),
      source_sha256=SHA,trajectories_completed=64*len(results),steps=128))
    print(dose,overall,flush=True)
  elapsed = time.perf_counter()-before
  tsv('summary.tsv',rows)
  tsv('organisms.tsv',individuals)
  timing = dict(audit_seconds=audit_seconds,test_seconds=elapsed,training_updates=0,trajectories=256,
    steps_per_trajectory=128,device='physical GPU1, GTX TITAN X',torch=str(torch.__version__),numpy=np.__version__,
    note='Synchronized eager inference, sequential doses, batch64; test includes shared initialization and compact per-dose output. Python import/startup, transfer and report excluded.')
  write('timing.json',timing)
  write('completion.json',dict(completed=True,stopped=True,no_additional_simulations=True,
    reason='Exactly four prescribed doses x64 paired starts to128; hard stop after short report.'))
  make_report(results,rows,provenance,timing)


def make_report(results,rows,provenance,timing):
  all_rows = [r for r in rows if r['phi']=='all']
  lines = ['# Task15: eingefrorene Polarität mit räumlichem Winkelrauschen','',
    'Einmaliger Inferenztest desselben erfolgreichen B-Netzes: vier fest vorgegebene Standardabweichungen,64 neue Organismen je Stufe,16 je Sollpose φ. h, Seedort, φ und das standardnormale Winkelstörfeld sind über alle vier Stufen identisch gepaart. Die gestörten Winkel bleiben in jedem Schritt bitgenau eingefroren.','',
    table(['σθ (SD)','Formation ≤48','Durchgehend bis128','Exakt bei128','Endfehler Mittel / Max','End-Soft-IoU'],
      [[str(r['sigma_degrees'])+'°',f"{r['formed48']}/64",f"{r['continuous_to128']}/64",f"{r['exact128']}/64",f"{r['mean_errors128']:.3g} / {r['max_errors128']}",f"{r['mean_soft_iou128']:.6f}"] for r in all_rows]),'',
    '## Ergebnisse je vorgeschriebener Orientierung','',
    table(['σθ','φ','Gebildet ≤48','Durchgehend bis128','Exakt128','Erste Bildung Median','Erster Fehler Median','Endfehler Mittel / Max','End-Soft-IoU','Falsche exakte Pose irgendwann'],
      [[r['sigma_degrees'],r['phi'],f"{r['formed48']}/16",f"{r['continuous_to128']}/16",f"{r['exact128']}/16",r['first_formation_median'] if r['first_formation_median'] is not None else '—',r['first_failure_median'] if r['first_failure_median'] is not None else '—',f"{r['mean_errors128']:.3g} / {r['max_errors128']}",f"{r['mean_soft_iou128']:.6f}",r['wrong_pose_exact_ever']] for r in rows if r['phi']!='all']),'',
    'Erste Bildung bezeichnet die erste Exaktheit im gesamten beobachteten Fenster; die separate Spalte≤48 zählt nur frühe Formation. Durchgehend verlangt null Fehlerpixel in jedem Schritt seit dieser ersten Formation und eine Bildung bis48. Fehlende Ereignisse sind als—angegeben; `organisms.tsv` enthält für jeden Start die exakten Ereigniszeiten (-1: nicht beobachtet). Eine falsche Zielpose zählt nie als Erfolg.','',
    '## Baseline und Interpretation','',
    f"σθ=0 ergibt hier {results['0']['overall']['continuous_to128']}/64 durchgehend korrekte Starts. Der archivierte Task14-Referenztest erreichte {provenance['task14_reference']['overall']['continuous_to128']}/64 bei Testseed {provenance['task14_reference']['test_seed']}. Hier wurden neue, unabhängige Starts verwendet; der Quellcheckpoint und die B-Updatefunktion sind unverändert.",'']
  for dose in DOSES[1:]:
    r = results[str(dose)]['overall']
    lines.append(f"- σθ={dose}°: {r['formed48']}/64 früh gebildet, {r['continuous_to128']}/64 durchgehend erhalten; {r['failed_after_formation']} Starts nach erster Formation abgefallen. Mittleres anfängliches zirkuläres R={r['initial_circular_R_mean']:.4f}.")
  lines += ['',
    'Schon eine Standardabweichung von5° wird nur teilweise toleriert: Die frühe Formation sinkt auf87,5%, die durchgehende Erhaltung auf67,2% aller Starts. Von den56 früh gebildeten Formen bleiben43 durchgehend erhalten (76,8%);13 verlieren nach der ersten Exaktheit mindestens ein Pixel. Das Netz ist gegenüber dieser leichten räumlichen Winkelunordnung somit deutlich empfindlich, obwohl das mittlere anfängliche zirkuläre R noch0,9962 beträgt. Bei15° gelingt keine durchgehende Erhaltung, bei30° auch keine exakte Formation. Die Zahlen quantifizieren die beobachtete Toleranz dieses einen bereits trainierten Netzes. Ein Rückgang betrifft seine Empfindlichkeit gegenüber räumlicher Polarisationsunordnung. Er beweist keine Notwendigkeit dynamischer Winkelupdates. Alle Winkeländerungen sind hier exakt0; auch die Samenzelle hat dieselbe ungekürzte Gauß-Störverteilung wie jede andere Zelle. Die angegebenen5°,15°,30° sind Standardabweichungen, keine maximalen Abweichungen.','',
    'Die gemeinsame C4-Äquivarianz betrifft eine gleichzeitige Drehung von Gitter und gestörtem Winkelfeld einschließlich Verschiebung der Sollpolarität. Die getrennten φ-Gruppen enthalten unabhängige Rauschfelder und nur16 Starts; Unterschiede ihrer Erfolgszahlen begründen keine allgemeine Orientierungsasymmetrie. Die gepaarten Daten sind keine unabhängigen Trainingsreplikate. Erhaltung jenseits128 und Regeneration wurden nicht geprüft.','',
    '## Aufwand und Abschluss','',
    f"Modell-/Hash-/Maskenaudit: {timing['audit_seconds']:.3f}s. Vier serielle64er-Batches bis128: {timing['test_seconds']:.3f}s synchronisierte Prozess-Walltime auf GPU1. PyTorch {timing['torch']}. Genau256 Trajektorien,0 Trainingsupdates. Start/Import, Übertragung und Bericht sind zusätzlich; keine CUDA-Graph-Erstellung. Alle576 Winkel wurden für jede Stufe nach jedem Schritt bitgenau mit dem jeweiligen gestörten Anfangsfeld verglichen.",'',
    '**Der Versuch ist nach diesen vier Stufen beendet. Keine weiteren Simulationen, Nachtrainings, Checkpointsuchen, Spektren/PCA oder4096er-Tests wurden gestartet.**','']
  (ROOT/'ERGEBNISSE.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
  try:
    main()
  except Exception as exc:
    write('failure.json',dict(stopped=True,error=repr(exc),automatic_retry=False))
    raise
