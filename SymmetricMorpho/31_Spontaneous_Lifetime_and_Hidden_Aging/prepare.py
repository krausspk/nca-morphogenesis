"""Archive prospective lifetime definitions and all random seeds."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'20_Frozen_Robustness_From_Scratch'
EXPECTED='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'

def sha(path):
  digest=hashlib.sha256()
  with path.open('rb') as stream:
    for block in iter(lambda:stream.read(2**20),b''):
      digest.update(block)
  return digest.hexdigest()

def write(name,value):
  path=ROOT/name;path.parent.mkdir(parents=True,exist_ok=True)
  path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def main():
  assert not (ROOT/'plan.json').exists()
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  files=['model.py','protocol.py','targets.py']
  assert all(sha(ROOT/name)==sha(SOURCE/name) for name in files)
  seeds=list(range(310000,310064));write('seeds.json',dict(ids=list(range(64)),data_seeds=seeds,device_rng='torch.Generator(cuda), separate generator per organism; initial(1,cuda,fixed,rng)'))
  write('plan.json',dict(checkpoint_sha256=EXPECTED,selected_update=2500,source_hashes={name:sha(ROOT/name) for name in files},
    organism_ids=list(range(64)),data_seeds=seeds,initial='Original initial(1,cuda,fixed,rng): independent0.05*N(0,1) all24x24x16, random single seed position, add2 to first4 channels only',
    canonical='Gather seed-relative once before dynamics; homogeneous theta0; verify one original step commutes with gather',
    model='Unchanged SteerableNCA B float32, deterministic model.step, no stochastic masks, no intervention, no training',
    formation='First16 consecutive complete576-pixel masks exactly correct, including white cells; start=t-15,end=confirmation=t',
    event='First error at t>confirmation; event typeFP/FN and every simultaneous first-error position saved',
    time_origin='confirmation; lifetime=event_time-confirmation, censor_time=last_time-confirmation; never-formed excluded from survival and listed separately',
    stages=[10000,100000,1000000],rare='at most6 first errors among successfully formed organisms',
    extension_100000='If formed>=1 and failures<=6 at10000; otherwise stop at10000',
    extension_1000000='If formed>=1 and failures<=6 at100000 AND extrapolated1M wallclock<=900 seconds, using observed total runtime per completed step; otherwise computationally unreasonable, stop100000',
    followup=64,followup_definition='All64 postevent saved steps when available; shorter followup at final horizon explicitly right-limited. Repair=first exact mask after event, persistence=all available postevent masks erroneous, spread=error count ever exceeds first count',
    storage='Every-step error count,min signed logit margin and argmin. Hidden summaries every step through256,every10 through10000,every100 thereafter. Spatial maps only at sparse checkpoints and event/window snapshots. No dense cohort trajectories.',
    checkpoints='Full cohort at0,powers of2,10000,100000,1000000; event predecessor and event state per organism;16-step early and late windows via rolling buffer',
    hidden_summary='Per-component RMS hidden step/drift from confirmation separately all cells,black,white; spatially resolved sampled step RMS,drift RMS,and signed margins; pooled mean16D for black andwhite',
    conditional_min_failures=8,hidden_windows=dict(length=16,early='confirmation+1..confirmation+16',
      middle='16 consecutive steps centered halfway from confirmation toevent, entirely beforeevent',late='event-16..event-1',
      inclusion='Three windows length16 strictly nonoverlapping within exact-phenotype interval; report too-short exclusions',
      retrieval='If>=8 eligible failures, deterministic same-device same64-batch replay from archived checkpoints obtains windows; this is state retrieval, not new independent cohorts or interventions',
      controls='For each failing organism, other formed organisms still intact through the failing window at the same calendar times. Save control ages and distinguish calendar matching from age matching. Prefer confirmation-age aligned intact windows when available',
      PCA='Common16D basis pooled from all64 early postconfirmation windows,all576 cells,equal organism weighting; no per-age fits; compare drift,activity,margins,PC projections and participation ratio'),
    determinism='torch deterministic algorithms True, TF32 False,cudnn benchmark False; repeat one-step initial and firstevent full-batch checks bitwise; independent CPU float64 one-step diagnostics at each event',
    precision='All observed events retained even if near rounding; report CPUfloat64 next-state readout agreement and margin, flag precision sensitivity; do not silently discard failures',
    GPU='physicalGPU1 only after occupancy check; CUDA_VISIBLE_DEVICES=1',
    stop='Complete reached horizon; report incomplete hardware/runtime failures honestly; no asymptotic or infinite-lifetime claim',
    uncertainty='Kaplan-Meier with pointwise Greenwood log-log95%CI where defined; per-organism transparent summaries; no exponential fit',
    epistemic_status=['observation','inference','speculation'],no_modifications_to_tasks20_30=True))
  print('Plan and64 seeds archived')

if __name__=='__main__':
  main()
