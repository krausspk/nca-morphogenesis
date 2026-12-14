"""Presentation-only event snapshots; retain original prespecified evenly spaced version."""
import json
import shutil
import numpy as np
import torch
from common import *

def main():
  torch.set_num_threads(2)
  assert not (ROOT/'figure_selection_revision.json').exists()
  pair=json.loads((ROOT/'pair_complete.json').read_text());z=np.load(ROOT/'figure_data.npz')
  arrays={k:z[k] for k in z.files};a=z['metrics'];horizon=pair['horizon']
  # Display events only: no new alpha, outcome, convergence criterion or primary test.
  times={0,horizon,horizon//2};events={}
  changed=np.flatnonzero((a[:,:,10]>0).any(axis=1))
  if len(changed):
    events['first_any_mask_change']=int(changed[0]);times.add(int(changed[0]))
  for j,outcome in enumerate(pair['outcomes']):
    k=4 if outcome=='W' else 5
    wrong=np.flatnonzero(a[:,j,k]!=0)
    persistent=int(wrong[-1]+1) if len(wrong) and wrong[-1]<len(a)-1 else (0 if not len(wrong) else None)
    events['persistent_mask_'+outcome]=persistent
    if persistent is not None:
      times.add(persistent)
    if outcome=='W':
      peak=int(np.argmax(a[:,j,4]));events['first_max_W_black_count']=peak;times.add(peak)
  times=sorted(times)
  assert 5<=len(times)<=7
  write('figure_selection_revision.json',dict(epistemic_status='posthoc presentation choice only',reason='Uniform temporal spacing omitted the observed early phenotype transitions. Add deterministic mask events, retain original figure dataset and unchanged scientific results.',original_times=pair['snapshot_times'],new_times=times,events=events,original_figure_data_sha256=sha(ROOT/'figure_data.npz'),scientific_criteria_changed=False))
  shutil.copyfile(ROOT/'figure_data.npz',ROOT/'figure_data_original_spacing.npz')
  shutil.copyfile(ROOT/'pair_complete.json',ROOT/'pair_complete_original_spacing.json')
  m=model_for();h=torch.from_numpy(z['initial'].copy());snaps=[];logs=[];max_mask_difference=0
  for t in range(horizon+1):
    log=m.logits(h).numpy()
    assert np.array_equal(np.packbits((log>0).reshape(2,576),axis=1),z['packed_masks'][t])
    if t in times:
      snaps.append(h.numpy().copy());logs.append(log.copy())
    h=G(m,h)
  arrays['snapshot_times']=np.array(times);arrays['snapshot_h']=np.array(snaps);arrays['snapshot_logits']=np.array(logs)
  save('figure_data.npz',**arrays)
  pair['snapshot_times']=times;pair['figure_data_sha256']=sha(ROOT/'figure_data.npz');pair['snapshot_rule_revision']='figure_selection_revision.json; presentation only; original frozen-spacing data retained'
  write('pair_complete.json',pair)
  print('Presentation snapshots',times,'all replay masks identical.')

if __name__=='__main__':
  main()
