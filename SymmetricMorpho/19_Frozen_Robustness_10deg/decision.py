"""Predeclared Task19 stage gate and selection lock, with no simulations."""

import argparse
import hashlib

from experiment import ROOT,read,score
from engine import write_json


def pilot():
  history = read('history.json')
  early_stop = (ROOT/'early_stop.json').exists()
  qualifying = [r['update'] for r in history[1:] if score(r,history[0])[0]>=0 and r['validation']['10']['overall']['continuous_to128']>=16]
  last = history[-1]
  last0,last5 = [last['validation'][s]['overall']['continuous_to128'] for s in ('0','5')]
  allow = not early_stop and last['update']==400 and last0>=31 and last5>=29 and bool(qualifying)
  report = dict(continue_phase2=allow,qualifying_updates=qualifying,last_update=last['update'],
    last_continuous0=last0,last_continuous5=last5,source_continuous5=history[0]['validation']['5']['overall']['continuous_to128'],
    rule='Last400 cont0>=31 and cont5>=29 AND some new eligible cont10>=16.',
    safety_stop=early_stop,mixture_unchanged=[.2,.3,.5],
    resume='Exact end400 weights, Adam and all four RNG streams; not best.pt.',
    final_test_not_run=not (ROOT/'final_test.json').exists())
  report['continue'] = allow
  write_json(ROOT/'pilot_decision.json',report)
  print(report)


def select():
  gate = read('pilot_decision.json')
  end = 200 if gate['safety_stop'] else (800 if gate['continue'] else 400)
  assert read(f'phase_{end}.json')['completed']
  history,best = read('history.json'),read('best.json')
  assert best==max(history,key=lambda r:score(r,history[0]))
  assert not (ROOT/'final_test.json').exists()
  result = dict(finalized_before_test=True,total_updates=end,selected_update=best['update'],
    selected_source=best['update']==0,source='Task18 best.pt',
    best_sha256=hashlib.sha256((ROOT/'best.pt').read_bytes()).hexdigest(),
    selection_rule=read('criteria.json')['ranking'],test_seed=195740,test_horizon=256,
    no_test_based_reselection=True)
  write_json(ROOT/'selection.json',result)
  print(result)


if __name__=='__main__':
  p = argparse.ArgumentParser()
  p.add_argument('stage',choices=('pilot','select'))
  args = p.parse_args()
  pilot() if args.stage=='pilot' else select()
