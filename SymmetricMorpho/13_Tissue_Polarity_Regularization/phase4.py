"""Reviewed 512 gate, independent selection, then at most two regularized long tests."""
import json
import time
from pathlib import Path
import torch
from train import ARMS,write_json
from evaluate import evaluate,LONG_SEED
from dynamics import analyze


def main():
  torch.set_num_threads(2)
  started = time.perf_counter()
  plan = json.loads(Path('phase4_decision.json').read_text())
  eligible = plan['eligible_512']
  tested = {}
  for arm in eligible:
    tested[arm] = evaluate(Path('runs')/arm,512,64,continue_from=128)
    torch.cuda.empty_cache()
  stable = [a for a in eligible if tested[a]['continuous_formed48']>=48]
  regulated = [a for a in stable if a!='K']
  # This rule is fixed before any independent selection or long-test observations.
  rule = dict(stable_512=stable,independent_validation_seed=135735,samples=32,
    eligibility='At least 24/32 continuously exact from first formation <=48 through512.',
    rank='Among independent-validation-eligible arms: ascending paired far angle RMS in 256..512; then anchor absolute error; then arm name.',
    rationale='Morphology is a hard gate, then choose greatest background calming; all three 512 results remain reported.',
    max_regularized=2,new_long_seed=LONG_SEED,long_samples=128,
    elapsed_seconds_to_512=time.perf_counter()-started)
  if not Path('long_selection_plan.json').exists():
    write_json(Path('long_selection_plan.json'),rule)
  if len(regulated)>2:
    allowed = []
    for arm in regulated:
      result = evaluate(Path('runs')/arm,512,32,135735,prefix='selection')
      if result['continuous_formed48']>=24:
        allowed.append(arm)
      torch.cuda.empty_cache()
    def key(arm):
      r = json.loads((Path('runs')/arm/'dynamics_256_512.json').read_text())['regions']['Fern']
      return r['angle_rms'],r['anchor_abs_error'],arm
    regulated = sorted(allowed,key=key)[:2]
  chosen = (['K'] if 'K' in stable else [])+regulated
  choice = dict(arms=chosen,excluded_regularized=[a for a in ARMS if a!='K' and a not in regulated],
    selection_fixed_before_long=True,reason=rule['rationale'])
  if Path('long_selection.json').exists():
    assert json.loads(Path('long_selection.json').read_text())==choice
  else:
    write_json(Path('long_selection.json'),choice)
  for arm in chosen:
    evaluate(Path('runs')/arm,4096,128,LONG_SEED)
    torch.cuda.empty_cache()
  for arm in ARMS:
    analyze(Path('runs')/arm,0,48)
    torch.cuda.empty_cache()
    analyze(Path('runs')/arm,256,512)
    torch.cuda.empty_cache()
  for arm in chosen:
    analyze(Path('runs')/arm,1024,4096)
    torch.cuda.empty_cache()
  write_json(Path('phase4_complete.json'),dict(arms_512=eligible,arms_4096=chosen,
    elapsed_seconds=time.perf_counter()-started,
    evaluated_cohorts_seconds=sum(json.loads(p.read_text()).get('elapsed_seconds',0)
      for p in Path('runs').glob('*/*_*.json') if p.name.startswith(('test_512','test_4096','selection_512'))),
    note='A prior attempt completed the cohort tests, then stopped before dynamics because of a time-variable name collision; see phase4_attempt1.log. Cached cohorts are reused unchanged.',gpu='GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4',sequential=True))


if __name__=='__main__':
  main()
