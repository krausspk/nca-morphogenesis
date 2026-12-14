# -*- coding: utf-8 -*-
"""Compact deterministic summaries; no extra eigensolves or intervention runs."""
import csv
import json
import os
import shutil
import numpy as np
from common import ROOT,write


def main():
  summary=json.loads((ROOT/'modes_summary.json').read_text());units=json.loads((ROOT/'units.json').read_text())
  rows=list(csv.DictReader((ROOT/'modes.tsv').open(encoding='utf-8'),delimiter='\t'))
  numeric=['lambda_real','lambda_imag','modulus','phase','decay_updates','period_updates','N_eff','N_eff_fraction',
    'energy_black','energy_adjacent','energy_other_white','within_d0','within_d1','within_d2','within_d3','within_d4','within_d6','within_d8',
    'enrichment_black','enrichment_adjacent','enrichment_other_white','mean_distance','d50','d90','d95',
    'parallel_energy','orthogonal_energy','internal_entropy_rank','internal_participation_rank',
    'stationary_energy_Pearson','stationary_energy_Bhattacharyya','stationary_energy_intersection']
  physical=[]
  for unit in units:
    row=rows[unit['representative']];record=dict(unit=unit['id'],members=unit['members'],kind=unit['kind'],primary=unit['primary'],mode=row['mode_id'])
    record.update({key:float(row[key]) if row[key] else None for key in numeric});physical.append(record)
  summary['physical_units']=physical
  summary['secondary_Neff_range']=[min(r['N_eff'] for r in physical),max(r['N_eff'] for r in physical)]
  summary['secondary_parallel_range']=[min(r['parallel_energy'] for r in physical),max(r['parallel_energy'] for r in physical)]
  demos=json.loads((ROOT/'demonstrations.json').read_text());results=[]
  for rec in demos:
    data=np.load(ROOT/rec['file']);record=dict(rec)
    if rec['kind']=='complex_pair':
      phase=[]
      for i in range(len(rec['trials'])):
        actual=data['coords_nonlinear'][:,i];theory=data['coords_theory'][:,i]
        observed=np.unwrap(np.arctan2(-actual[:,1],actual[:,0]));expected=np.unwrap(np.arctan2(-theory[:,1],theory[:,0]))
        valid=data['linear_RMS'][:,i]>rec['precision_floor']
        err=(observed-expected+np.pi)%(2*np.pi)-np.pi
        phase.append(dict(amplitude=rec['trials'][i]['amplitude'],observed_phase_advance_rad=float(observed[-1]-observed[0]),
          predicted_phase_advance_rad=float(expected[-1]-expected[0]),maximum_phase_error_valid_rad=float(abs(err[valid]).max())))
      record['phase_diagnostics']=phase
    results.append(record)
  summary['demonstrations']=results;summary['completed']=True
  summary['ordinary_fresh_trials']=sum(len(r['trials']) for r in demos if not r['reuse_Task35'])
  summary['Task35_reused_dominant_trials']=sum(len(r['trials']) for r in demos if r['reuse_Task35'])
  summary['conditional_lower_amplitude_runs']=[r['file'] for r in demos if '_lower' in r['file']]
  summary['actual_output_MiB']=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())/2**20
  storage=shutil.disk_usage(ROOT)
  resource=dict(actual_directory=str(ROOT),free_bytes=storage.free,total_bytes=storage.total,
    free_inodes=os.statvfs(ROOT).f_favail if hasattr(os,'statvfs') else None,
    preflight_guard=json.loads((ROOT/'MODES_STARTED.json').read_text())['storage'],
    storage_budget_MiB=512,safety_reserve_GiB=5,actual_output_MiB=summary['actual_output_MiB'],
    large_archives_created=False,full_dense_spectrum_repeated=False)
  assert summary['actual_output_MiB']<512
  write('resource_audit.json',resource);write('summary.json',summary)
  print(json.dumps(dict(primary_Neff=summary['primary_Neff_range'],primary_parallel=summary['primary_parallel_range'],
    demos=results,resources=resource),indent=2))


if __name__=='__main__':
  main()
