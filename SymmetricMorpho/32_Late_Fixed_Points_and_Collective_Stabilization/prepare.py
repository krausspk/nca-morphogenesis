"""Prospective matched late-state perturbation protocol, prior to outcomes."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'20_Frozen_Robustness_From_Scratch'
LATE=ROOT.parent/'31_Spontaneous_Lifetime_and_Hidden_Aging'
EARLY=ROOT.parent/'30_Collective_Stabilization_D'
EXPECTED='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'

def sha(path):
  digest=hashlib.sha256()
  with path.open('rb') as f:
    for block in iter(lambda:f.read(2**20),b''):
      digest.update(block)
  return digest.hexdigest()

def write(name,value):
  path=ROOT/name;path.parent.mkdir(parents=True,exist_ok=True)
  path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def main():
  assert not (ROOT/'plan.json').exists()
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED and sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  assert sha(ROOT/'directions.npz')==sha(EARLY/'directions.npz')
  old=json.loads((EARLY/'plan.json').read_text());seeds=json.loads((LATE/'organisms.json').read_text())[:8]
  write('organisms.json',seeds)
  files={str(path.relative_to(ROOT.parent)).replace('\\','/'):sha(path) for path in [SOURCE/'runs/R1/best.pt',SOURCE/'model.py',SOURCE/'selection.json',
    LATE/'checkpoints/state_0010000.npz',LATE/'organisms.json',LATE/'run.json',EARLY/'directions.npz',EARLY/'conditions.tsv',EARLY/'summary.json']}
  write('plan.json',dict(checkpoint_sha256=EXPECTED,source_hashes=files,organism_ids=list(range(8)),data_seeds=[s['data_seed'] for s in seeds],
    selection='First8 IDs0..7 of Task31, determined before any recovery result; independently initialized; different cohort from Task29/30',
    global_time=10000,D=dict(u=-4,v=1,row=23,col=20),conditions=old['conditions'],modes=['FROZEN','REPLAY','FULL'],
    angles='homogeneous0, bitwise frozen variantB',initial_states='Unmodified Task31 t10000 full states; original float32 initial pulses copied identically across modes',
    pulse='Task30 directions copied bytewise; apply sign*epsilon*direction in float32 once, archive actual difference; float64 validation starts from these identical float32 state bytes promoted to64',
    controls='one control per organism and mode; Replay independently evolves control with neighbors from Full control input-time; verify entire-series agreement; paired within each mode',
    primary_precision='float32 GPU1 original model.step',precision_validation='Repeat exactly same8x12 cases and matched controls in float64 at identical horizons; same actual pulse, no clipping or model changes',
    base_horizon=256,extension_candidates=[7,8,9,10,11,12],extension_max=1024,
    settled='All last32 central step L2<=1e-6; FULL additionally all last32 whole-tissue per-component step RMS<=1e-7. Replay/Frozen center free. Applies separately to every pulse.',
    extension='At256, if ANY organism or mode fails settled for a candidate condition, extend all8 and3 modes for that condition to1024. Controls also continue. No low-dose extensions; disclose unresolved low-dose cases. Selection uses primaryfloat32 only, shared by float64 validation.',
    initial_rate='g=-ln(R16)/16, positive=initial decay; if R16<1e-12 mark numerical floor instead of infinite rate; also R1,R16',
    R='D paired16D L2 / actual applied pulse norm; absolute distances retained; actual norms computed float64',
    synchronization='All R<.01 in final64 steps at each reported horizon; also Task30 criterion49..64 for descriptive comparison',
    numerical_proximity='All final32 D-pair distances<=1e-5; FULL same-microscopic-state proximity additionally whole per-component paired RMS<=1e-6 in all final32',
    monotonicity='any R increase>1e-5; report maxima and late absolute state-step norms; nonmonotonicity not equated to oscillation',
    oscillations='late distance local extrema with prominence>1e-5 in R; report as oscillatory-distance descriptor, not proof of periodic vector orbit',
    whole_grid='L2 over9216 components and RMS=L2/96, per-cell pair distances; all576 visible pixels every update in all3 modes, Frozen exterior static and Replay exterior Full control',
    residuals='Original full tissue and D one-step residual float32 and float64; max per-cell L2 and whole-component RMS; correct signed logit margin',
    Jacobian='Exact autograd16x16 D local map with eight initial neighbors fixed, float32 andfloat64; all eigenvalues,rho,sigmaMax, near-unit abs(rho-1)<1e-4, ReLU kink minabs preactivation<1e-8',
    refinement='Local-only float64 damped Newton for fD(h)-h, original neighbor values fixed, max40 Newton steps,10 halvings, residualL2<1e-10 and distance from originalD<1e-3; no root substituted into primary experiments. Not a full-tissue root or mathematical proof.',
    endpoint='All mode endpoints: state-step residual. Optional endpoint local spectra not used to select cases; no new horizons beyond1024.',
    storage='All central16D series and logits, full576-pixel packed masks, all-time whole-grid and per-cell distances, full-tissue snapshots0,1,16,64,255,256 plus512,1023,1024 when extended; endpoints and actual pulses archived',
    inference='n=8 independent organisms;12 paired conditions; descriptive counts/means/ranges, no96-independent-sample inference; early vs late different cohorts, not paired age effect',
    no_training=True,no_new_PCA=True,no_changes_old_data=True,stop_after_task=True))
  print('Plan frozen')

if __name__=='__main__':
  main()
