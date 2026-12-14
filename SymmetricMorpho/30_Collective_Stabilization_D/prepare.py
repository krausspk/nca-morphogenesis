"""Freeze Task30 protocol and source hashes before any new dynamics."""
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'29_Local_Cell_Attractors'
SOURCE=ROOT.parent/'20_Frozen_Robustness_From_Scratch'
DATA=ROOT.parent/'25_Hidden_Morphogenetic_Fields'
CHECKPOINT='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
RAW='b617c1b3cbc055ab02f301711055ecf3a7e5a0883e2f28adb1daca8ef78f16b7'

def sha(path):
  digest=hashlib.sha256()
  with path.open('rb') as f:
    for block in iter(lambda:f.read(2**20),b''):
      digest.update(block)
  return digest.hexdigest()

def write(name,value):
  (ROOT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def check_manifest(folder):
  n=0
  for line in (folder/'manifest.sha256').read_text(encoding='utf-8').splitlines():
    expected,name=line.split('  ',1);path=(folder/name).resolve()
    assert folder.resolve() in path.parents and sha(path)==expected,str(path)
    n+=1
  return dict(folder=folder.name,entries=n,manifest_sha256=sha(folder/'manifest.sha256'))

def main():
  assert not (ROOT/'plan.json').exists(),'No protocol overwrite'
  sources=[check_manifest(folder) for folder in (SOURCE,DATA,OLD)]
  assert sha(SOURCE/'runs/R1/best.pt')==CHECKPOINT and sha(DATA/'raw_full.npz')==RAW
  oldplan=json.loads((OLD/'plan.json').read_text())
  assert oldplan['positions'][3]==dict(position=3,name='D',u=-4,v=1,black_target=True)
  assert sha(ROOT/'directions.npz')==sha(OLD/'directions.npz') and sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  old=np.load(OLD/'local_trajectories.npz');metrics=np.load(OLD/'metrics.npz')
  assert not metrics['strong_sync'][:,3].any() and old['h'].shape==(8,12,13,65,16)
  names=['README.md','ERGEBNISSE.md','directions.npz','local_trajectories.npz','metrics.npz','positions.tsv','conditions.tsv','plan.json']
  hashes={name:sha(OLD/name) for name in names}
  write('plan.json',dict(checkpoint_sha256=CHECKPOINT,source_raw_sha256=RAW,task29_hashes=hashes,source_manifests=sources,
    organism_ids=list(range(24,32)),D=dict(u=-4,v=1,row=23,col=20,task29_position_index=3,black_target=True),
    modes=['FROZEN','REPLAY','FULL'],conditions=oldplan['conditions'],tau=list(range(65)),
    frozen='Reuse Task29 D states and metrics byte-for-byte; no new Frozen simulation',
    full='8 full control rollouts plus96 full pulse rollouts; deterministic original model.step; theta0 frozen',
    replay='96 free central pulse rollouts driven by unperturbed FULL control neighbors at the input time tau; no response to pulse',
    replay_control='FULL control at D is primary reference;8 redundant independently evolving local controls only validate equivalence over all65 times',
    impulse='Copy Task29 D pulse initial states; assert actual impulse bytes equal Task29, outside D initial grids identical',
    R='Within-mode paired16D L2 distance divided by Task29 actual float32 impulse norm recomputed in float64, Frozen R copied directly',
    success='strict R<.01 at every tau49..64',secondary=['R64 mean/median/sample_SD/min/max','mean R49..64','Rmin/Rmax/nonmonotone any rise>1e-5'],
    log_ratio_delta=1e-8,paired_comparisons=['FULL/FROZEN','FULL/REPLAY','REPLAY/FROZEN'],
    organism_aggregate='mean over12 conditions of paired log10 endpoint ratio per organism; report all8 values and descriptive summary',
    inference='No hypothesis tests; no pseudoreplication;8 independent initial organisms, conditions paired within organism',
    whole_grid_norm='L2 over all576*16 components and RMS per component; also L2 divided by actual impulse norm',
    shells='Toroidal Chebyshev distance from D: center0,ring1,2..3,4..6,7..12; per shell L2 and RMS per component',
    direct_neighbor_order=['N(row22,col20)','S(row0,col20)','E(row23,col21)','W(row23,col19)'],
    visible_metrics='Every saved time0..64:576-pixel mask mismatches to FULL control and true target; duration is count of saved times with any mismatch, not continuous time',
    first_update_abs_tolerance=2e-6,replay_control_max_abs_tolerance=5e-5,immediate_logit_tolerance=1e-5,
    pulse_byte_identity_required=True,source_theta='Task25 original B audit/simulation theta0; raw has no theta array',
    figures=dict(schema=True,curves='all6 signed conditions epsilon.40 plus P+ epsilon.10;8 individual lines and mean,3 modes',
      matrix='all12 conditions x3 modes endpoint mean and success count/8 plus all96 paired endpoint contrasts',
      feedback='all12 conditions: center and4 cardinal neighbor L2 plus visible full-grid errors'),
    compute='Research-PC CPU only,2 PyTorch threads; no GPU needed',optional_A=False,no_training=True,no_PCA_refit=True,
    max_tau=64,no_adaptive_extension=True,no_automatic_repeats=True,abort='Any failed source,impulse,theta,weights,first-step or Replay-control assertion stops the one experiment; record failure, do not rerun automatically',
    stop_after_report=True))
  print('PLAN FROZEN')

if __name__=='__main__':
  main()
