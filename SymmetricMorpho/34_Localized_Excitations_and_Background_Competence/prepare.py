# -*- coding: utf-8 -*-
"""Freeze decisions before new interventions; do not modify preceding tasks."""
import json
from common import ROOT,PREV,SOURCE,EXPECTED,AGES,EARLY,sha,write


def main():
  assert not (ROOT/'plan.json').exists()
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  assert json.loads((PREV/'verification.json').read_text())['passed']
  for name in ['model.py','protocol.py','targets.py']:
    assert sha(ROOT/name)==sha(SOURCE/name)==sha(PREV/name)
  write('plan.json',dict(model_sha256=EXPECTED,ages=AGES,n=64,precision_ids=list(range(8)),
    base='Task33 archived initial arrays, no new background draw; same seed-relative coordinates row0,col0, v=-row',
    primary_dtype='float32',precision_dtype='float64, identical archived float32 initial arrays promoted before first update',
    device='CPU,2threads,deterministic,original Task20 model.step; preserves Task33 environment',
    horizon=1024,late_ages=[512,10000],late_extension=10000,
    extension_rule='all successful primary late-age branches; if none succeed first8 per age/protocol; uniform successes to10000',
    protocols=['add +2 to channels0..3 once','replace all16 seed components with same organism original seeded t0 vector'],
    uniform='empirical hstar both precisions, root float64 if converged; additive n1 deterministic, replacement original vectors IDs0..7, not independent tissue trials',
    controls='matched no-intervention branch in each cohort; explicit zero-pulse check; no clipping',
    success='exact all576 mask; first correct and first completion of16 consecutive; uninterrupted after confirmation; final correctness',
    saved_early_times=EARLY,early_field_ids=list(range(8)),
    baseline_reconstruction64='both branches IDs0..7 full0..10000, collect ages and compare to Task33 float32',
    conditional_doses=[.5,1,2,3,4],conditional_ids=list(range(8)),
    conditional_noise_sigmas=[.01,.05],noise_seeds=[340000,340001],
    dose_trigger='any standard additive T10000 failure by1024; standard a2 reused',
    noise_trigger='no standard nor replacement T10000 branch succeeds by1024; same8 and matched no-seed noisy controls',
    decay='positive-distance run shell median D; minimum5 distinct distances; logD residual equal-shell error scale for all3 models; F Manhattan primary, F Euclidean secondary; no forced length',
    floor='10x maximum of float32 seedless cell L2 distance from empirical hstar and late one-step float64 seedless cell L2 residual; alternative1x/100x; float64 own controls',
    decay_sensitivity='median vsmean; d>=1 vs>=2 vs>=3; distanceF Manhattan vsEuclidean; floor factors1,10,100',
    bootstrap='2000 paired-run resamples seed340100; 95% percentile intervals of shell summaries, fit parameters and energy fractions; independentunit isrun, notcell',
    directional='four seed cardinal rays0..11,+u,-u,+v,-v, F geometry not radially symmetric; torus maxManhattan24',
    root='float64 damped Newton uniform16D residual, tolerance L2<1e-12, maximum50, no global stability claim',
    source_manifest_hashes={str(p.parent.name):sha(p) for p in sorted(ROOT.parent.glob('*/manifest.sha256')) if int(p.parent.name.split('_')[0]) in range(20,34)},
    task33_hashes={name:sha(PREV/name) for name in ['manifest.sha256','verification.json','model.py','experiment.py','initial_states.npz','checkpoints/state_10000.npz']},
    stop='Task34 only; no training/no seed removal'))
  write('seeds.json',dict(data_seeds=json.loads((PREV/'seeds.json').read_text())['data_seeds'],
    precision_ids=list(range(8)),noise_seeds=[340000,340001],bootstrap_seed=340100))


if __name__=='__main__':
  main()
