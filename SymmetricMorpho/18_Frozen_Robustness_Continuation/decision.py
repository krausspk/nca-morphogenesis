"""Record the predeclared phase gate and lock selection before any final test."""

import argparse
import hashlib

from experiment import ROOT,read,score
from engine import write_json


def pilot():
  assert read('phase_200.json')['completed']
  history = read('history.json')
  source = history[0]['validation']
  base5,base10 = [source[s]['overall']['continuous_to128'] for s in ('5','10')]
  qualifying = []
  for row in history[1:]:
    five,ten = [row['validation'][s]['overall']['continuous_to128'] for s in ('5','10')]
    if score(row,history[0])[0]>=0 and (five>=base5+2 or (five>=base5 and ten>=base10+3)):
      qualifying.append(row['update'])
  last = next(r for r in history if r['update']==200)
  final0 = last['validation']['0']['overall']['continuous_to128']
  result = dict(continue_phase2=bool(qualifying) and final0>=28,
    qualifying_updates=qualifying,source_continuous5=base5,source_continuous10=base10,
    last200_continuous0=final0,minimum_last200_continuous0=28,
    rule='New eligible +2 at5 OR nonworse5 and +3 at10; AND last200 cont0>=28.',
    next_distribution=[.20,.40,.40],resume='state_200.pt end weights, Adam and all four RNG states; never best.pt',
    decision_based_on_validation_only=True,final_test_not_run=not (ROOT/'final_test.json').exists())
  result['continue'] = result['continue_phase2']
  write_json(ROOT/'pilot_decision.json',result)
  print(result)


def select():
  decision = read('pilot_decision.json')
  end = 400 if decision['continue'] else 200
  assert read(f'phase_{end}.json')['completed']
  history = read('history.json')
  best = read('best.json')
  assert best==max(history,key=lambda r:score(r,history[0]))
  assert not (ROOT/'final_test.json').exists()
  selection = dict(finalized_before_test=True,total_updates=end,selected_update=best['update'],
    selected_source=best['update']==0,source='Task17 best.pt',
    best_sha256=hashlib.sha256((ROOT/'best.pt').read_bytes()).hexdigest(),
    selection_rule=read('criteria.json')['ranking'],optional_original_B_test=False,
    test_seed=185740,test_horizon=256,no_test_based_reselection=True)
  write_json(ROOT/'selection.json',selection)
  print(selection)


if __name__=='__main__':
  p = argparse.ArgumentParser()
  p.add_argument('stage',choices=('pilot','select'))
  args = p.parse_args()
  pilot() if args.stage=='pilot' else select()
