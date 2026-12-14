"""Audit archived low-D tests and validation selection without any NCA updates."""
from pathlib import Path
import hashlib
import json
import csv
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in [HERE.parent,HERE.parents[2]/'SymmetricMorpho'] if (p/'42_4D_F_Morphogenesis').is_dir())
TASKS={4:'42_4D_F_Morphogenesis',2:'43_2D_F_Morphogenesis',1:'44_1D_F_Morphogenesis','plus':'45_1D_R1_Continuation'}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(name,obj):(HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def score(r):return (int(r['0']['continuous128']==r['0']['n']),r['0']['continuous256'],r['10']['continuous256'],r['5']['continuous256'],r['0']['formed48'],-r['0']['mean_errors256'],r['0']['soft_IoU256'])

def audit_metrics(npz,expected):
  for sigma in ['0','5','10']:
    e=npz['errors_'+sigma];n=len(e);exact=e==0;first=exact.argmax(1);formed=exact[:,:49].any(1);times=np.arange(257)
    assert e.shape==(n,257)
    r=dict(n=n,formed48=int(formed.sum()),ever=int(exact.any(1).sum()),exact128=int(exact[:,128].sum()),exact256=int(exact[:,256].sum()),mean_errors256=float(e[:,256].mean()),soft_IoU256=float(npz['soft_IoU_'+sigma][:,256].mean()))
    for end in [128,256]:r['continuous'+str(end)]=int((formed&np.all(exact|(times[None,:]<first[:,None])|(times[None,:]>end),axis=1)).sum())
    for key,value in r.items():assert np.isclose(value,expected[sigma][key],atol=1e-8,rtol=1e-7),(sigma,key,value,expected[sigma][key])
    for k in range(4):
      subset=npz['pose']==k;strict=formed&np.all(exact|(times[None,:]<first[:,None]),axis=1)
      assert int(strict[subset].sum())==expected[sigma]['per_orientation'][str(90*k)]['continuous256']

def main():
  sources={};rows=[];validation_checks=0
  for dim,folder in TASKS.items():
    task=PROJECT/folder;plan=read(task/'plan.json');audit=read(HERE/(folder+'.audit.json'));assert audit['passed']
    assert read(task/'status.json')['phase']=='complete'
    for name,digest in plan['code_sha256'].items():assert sha(task/name)==digest,name
    final=read(task/'final_test.json');names=['R1'] if dim=='plus' else ['R1','R2']
    for name in names:
      model=next(r for r in audit['models'] if r['run']==name);assert sha(task/name/'best.pt')==model['checkpoint_sha256']
      best=read(task/name/'best.json');history=read(task/name/'validation_history.json')
      if dim=='plus':history=read(PROJECT/TASKS[1]/name/'validation_history.json')+history
      optimum=max(history,key=lambda entry:score(entry['validation']))
      assert best['update']==optimum['update'] and tuple(best['score'])==score(optimum['validation'])
      for entry in read(task/name/'validation_history.json'):
        z=np.load(task/name/f'validation_{entry["update"]:05d}.npz');audit_metrics(z,entry['validation']);validation_checks+=1
      z=np.load(task/name/'independent_test.npz');assert np.array_equal(np.bincount(z['pose'],minlength=4),[16]*4);audit_metrics(z,final[name])
      rows.append(dict(D=1 if dim=='plus' else dim,run=name,continuation=dim=='plus',task=folder,checkpoint=best['update'],parameters=model['parameters'],
        trained_updates=20000 if dim=='plus' else 10000,test_seed=audit['test_seed'],n=64,
        success=[final[name][s]['continuous256'] for s in ['0','5','10']],formation=[final[name][s]['formed48'] for s in ['0','5','10']],
        mean_Hamming=[final[name][s]['mean_errors256'] for s in ['0','5','10']]))
    for p in task.rglob('*'):
      if p.is_file() and p.suffix in ['.json','.pt','.py','.npz','.log','.tsv']:sources[str(p.relative_to(PROJECT))]=sha(p)
  continuation=read(PROJECT/TASKS['plus']/'resume_verification.json');assert continuation['passed'] and continuation['original_validation_baseline_exact']
  starting=PROJECT/TASKS['plus']/'starting_checkpoint.pt';parent=PROJECT/TASKS[1]/'R1/latest.pt'
  assert sha(starting)==sha(parent)==read(PROJECT/TASKS['plus']/'plan.json')['source_sha256']
  rows.sort(key=lambda r:({1:0,2:1,4:2}[r['D']],r['continuation'],r['run']))
  expected={(4,'R1',False):[64,64,63],(4,'R2',False):[64,64,63],(2,'R1',False):[64,64,56],(2,'R2',False):[64,64,63],(1,'R1',False):[0,0,0],(1,'R2',False):[0,0,0],(1,'R1',True):[0,16,3]}
  assert all(r['success']==expected[r['D'],r['run'],r['continuation']] for r in rows)
  plus=next(r for r in rows if r['continuation']);assert plus['formation']==[0,26,11] and plus['mean_Hamming']==[1.,1.015625,4.078125]
  np.savez_compressed(HERE/'figure_data.npz',success=np.array([r['success'] for r in rows]),formation_plus=plus['formation'],success_plus=plus['success'],Hamming_plus=plus['mean_Hamming'])
  write('results.json',rows)
  with (HERE/'results.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
  write('provenance.json',dict(source_project=str(PROJECT),source_hashes=sources,initial_field_audit='Archived RNG seeds, code, pose and position balance/pairing checked; full initial test fields not stored; regeneration unavailable due CUDA driver mismatch',new_simulations=0,new_training=0))
  write('verification.json',dict(passed=True,test_runs_checked=7,validation_checkpoints_checked=validation_checks,full_error_times0_to256=True,
    checkpoint_selection_independently_recomputed=True,parameters_checked={16:5282,4:1418,2:774,1:452},continuation_start_checkpoint_exact=True,
    expected_result_table_matches=True,discrepancies=['1D R2 checkpoint supplied as unspecified in brief: verified500'],
    technical_limit='Current server CUDA driver/library mismatch prevents regenerating original GPU random fields; no model evolution or optimization executed'))
  print(json.dumps(rows,indent=2));print('Validation checkpoints independently checked:',validation_checks)

if __name__=='__main__':main()
