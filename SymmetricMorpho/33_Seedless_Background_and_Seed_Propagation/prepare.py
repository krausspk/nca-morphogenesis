"""Freeze paired-background protocol before any Task33 outcomes."""
import json
import hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'20_Frozen_Robustness_From_Scratch'
EXPECTED='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'

def sha(path):
  digest=hashlib.sha256()
  with path.open('rb') as f:
    for chunk in iter(lambda:f.read(2**20),b''):
      digest.update(chunk)
  return digest.hexdigest()

def write(name,value):
  path=ROOT/name;path.parent.mkdir(parents=True,exist_ok=True)
  path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def main():
  assert not (ROOT/'plan.json').exists()
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  assert all(sha(ROOT/name)==sha(SOURCE/name) for name in ['model.py','protocol.py','targets.py'])
  write('seeds.json',dict(organism_ids=list(range(64)),data_seeds=list(range(330000,330064)),generator='separate torch.Generator(cpu) for every background'))
  snapshots=[160,192,256,384,512,768,1024,1536,2048,3072,4096,6144,8192,9999,10000]
  write('plan.json',dict(checkpoint_sha256=EXPECTED,update=2500,source_hashes={name:sha(SOURCE/name) for name in ['model.py','protocol.py','targets.py','selection.json','runs/R1/best.pt']},
    organism_ids=list(range(64)),data_seeds=list(range(330000,330064)),branches=['NO_SEED','SEED'],
    initialization='Original initial(1,cpu,fixed,rng,seeded=False), Gaussian sigma.05 and original sampled seed position. Clone same noise, add original+2 to channels0..3 at sampled cell only; canonicalize both once. Independently confirm original seeded=True initialization.',
    device='Research-PC CPU2threads because GPU1 occupied97%; no competing GPU job disturbed',dtype='float32 original model.step; deterministic algorithms; fixed theta0, no stochastic masks',
    dense_times=list(range(129)),dense_h='both64 branches, all16 components all576 cells; per-organism compressed NPZ',snapshot_times=snapshots,
    summary_times=list(range(513))+snapshots[5:],horizon_both=10000,seeded_long_arm=True,
    every_update='Both branch binary masks packed, black counts, seeded full-target error; hidden/logit absolute first thresholds and first binary mismatch at every update through10000, not just sampled checkpoints',
    hidden_thresholds=[1e-6,1e-3,.1],logit_thresholds=[1e-6,1e-3,.1],crossing='first >= threshold, -1 means not observed by10000',
    numerical_support='exact component nonzero first arrival plus operational hiddenL2>=1e-6. Absolute thresholds in cell16D-L2 or readout-logit units, not a universal roundoff bound',
    causal_cone='periodicManhattan dT<=t, check all outside cells at t0..23; max dT24. Record any exact/non-tolerant exceptions, inspect before interpretation',
    radial='d0..24 shell mean,median,q90 per organism; ensemble mean/sampleSD/5..95percentile over64 independent pairs. Front: firsttime>=ceil(shellsize/2) cells have crossed, right-limited ifnot. No single front-speed fit.',
    wraparound='cardinal antipodes atdistance12; largest toroidalManhattan24. Cardinal rays use1..11, direction interpretations primarily beforet12.',
    anisotropy='First-neighbor hiddenL2 at t1, paired(+u)-(-u),paired(+v)-(-v),horizontalmean-verticalmean. Exacttwo-sided sign tests on64 pairs, ties<=1e-12 excluded, Holm-adjust3tests; report effect sizes and direct vector responses. No later timepoint selection.',
    template='Signed logit contrast meanDeltaLogit on20 black target cells minus mean on556 white. Descriptive D-template correlation; visible geometry identified by actual full-target masks, not an arbitrary hidden-shape time.',
    orthogonal_fraction='Global orthogonal energy / total paired hidden energy; parallel=sumDeltaLogit_squared /normw_squared, zero energy<=1e-20=>NaN. Difference is finite intervention response, not infinitesimal Green function.',
    background='Spatial16D means, per-channel variances, mean/max one-step cellL2 and componentRMS, drift fromh0, logit-white-margin quantiles[0,.05,.5,.95,1], east/north covariance; normalized neighbor correlation NaN ifspatialvariance<1e-12',
    endpoints='Pairwise differences between64 NO_SEED endpoints; within-grid heterogeneity distinct from convergence of mean. Per-step activity distinct from differences between sparse checkpoints.',
    precision='Float64 dense reconstruction for prespecifiedIDs0..3 through128 from identical float32 initial states; float64 one-step whole maps for all64 late endpoints inbothbranches; CPU32 independent crosscheck',
    homogeneous_probe='Only if all NO_SEED late variance<1e-12 and componentstepRMS<1e-7, evaluate mean uniform-state residual64 and16x16 uniform-mode Jacobian. No fixed-point root fit or full spatial stability claim.',
    representative=0,background_map_times=[0,1,4,8,16,32,48,128,512,10000],influence_map_times=[0,1,2,4,8,12,24,48,128,512,10000],
    reproducibility='Independent archived-seed regeneration, matched128-cohort original steps, compare dense trajectories forIDs0..3 at every time0..128; early absolute/canonical translation and original seeded function checked.',
    inference_unit='64 independent paired backgrounds; no independent-cell/timepoint claims',no_training=True,no_changes_old_tasks=True,stop_after_task=True))
  print('Prospective plan and64 seeds saved')

if __name__=='__main__':
  main()
