"""Freeze a bounded early-only cohort and observational analysis plan."""
import json
import hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CHECKPOINT='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
BASIS='8a89a77e1ab523aacb755dbc43e0233eb1809d2099a6076a0d70478ebe5ffe69'
def sha(p):
  return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
  (ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def main():
  assert not (ROOT/'plan.json').exists()
  old=ROOT.parent/'25_Hidden_Morphogenetic_Fields'
  assert sha(old/'pca_basis.npz')==BASIS
  assert sha(ROOT.parent/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt')==CHECKPOINT
  write('plan.json',dict(checkpoint_sha256=CHECKPOINT,basis_sha256=BASIS,
    historical_raw_sha256=sha(old/'raw_full.npz'),task24_timing_sha256=sha(ROOT.parent/'24_F_Activation_Timing/target_summary.tsv'),
    organisms=32,data_seed_formula='271000 + organism ID0..31; separate CUDA generator per organism',max_time=6,
    times=list(range(7)),phi=0,sigma=0,extra_cohort=False,early_PCA=False,PCA_refit=False,
    h_noise_sd=.05,seed_marker=2,marker_channels=[0,1,2,3],batch=8,
    window='13x13, u,v=-6..6, u right and v up',reference_basis='Task25 fixed global basis, no standardization',
    primary_maps='all32 organism mean and sample SD; fixed symmetric scale per PC/view over all times',
    derivative='z(t+1)-z(t), forward differences for0..5',
    historical_bridge='Task25 held-out IDs24..31 only; Task24 sigma0 median first_on fixed times, plus own-crossing control; no new longer rollout',
    historical_background='transient: any black0..48 and white48; never-on: all white0..48; local149 non-F positions',
    predictor=dict(feature_sets=['z1','z1_z2','z1_z2_z3','c1_c2_c3'],fit_ids=list(range(16)),validation_ids=list(range(16,24)),test_ids=list(range(24,32)),
      target='one cell black at t2 from its own t1 features; no coordinates/neighbors/time/mask inputs',
      method='logistic regression, feature standardization from fit IDs only, class-balanced weighted BCE, L2=.01 on slopes, free intercept',
      L2=.01,max_Newton_steps=50,tolerance=1e-9,threshold=.5,hyperparameter_search=False,validation_tuning=False,
      metrics='per organism AUC,AP,balanced_accuracy,precision,recall,F1,accuracy; then mean and sample SD; all-white baseline'),
    figures='5 compact main figures: mean/SD fields; increments; middle-bar traces; readout/asymmetry; historical crossing contrast and predictor',
    no_training_NCA=True,no_interventions=True,gpu_uuid='GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4',stop_after_report=True))
if __name__=='__main__':
  main()
