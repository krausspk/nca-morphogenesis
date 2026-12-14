"""Resume only original1D R1, preserving Adam moments and RNG, at smaller LR."""
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import shutil
import time
import traceback
import torch
from engine import Trainer, save_torch, write_json, weight_hash
from model import SteerableNCA, STATE_DIM
from protocol import prescribed
from targets import offsets
from train_base import draw, rngs, cohort, evaluate, score, checkpoint, log, status, START

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'44_1D_F_Morphogenesis'
LR=.0003
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
  assert not (ROOT/'STARTED.json').exists(),'No duplicate continuation'
  assert STATE_DIM==1 and torch.cuda.is_available() and os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  assert torch.cuda.mem_get_info()[0]>3*2**30
  assert os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize>2*2**30
  source=PARENT/'R1/latest.pt';source_hash=sha(source)
  saved=torch.load(source,map_location='cpu',weights_only=False);assert saved['update']==10000
  shutil.copy2(source,ROOT/'starting_checkpoint.pt')
  path=ROOT/'R1';path.mkdir();best=json.loads((PARENT/'R1/best.json').read_text());best['origin']='parent checkpoint'
  shutil.copy2(PARENT/'R1/best.pt',path/'best.pt');write_json(path/'best.json',best)
  plan=dict(parent=str(PARENT),source_checkpoint=str(source),source_sha256=source_hash,start_update=10000,end_update=20000,additional_updates=10000,
    state_dimension=1,learning_rate=LR,previous_learning_rate=.001,Adam='retain moments and step counters; constructor uses new LR before CUDA graph capture',
    training_rng='restore all4 original generators and global Torch CPU/CUDA RNG states',validation_seed=446100,validation_n=32,validation_every=250,
    final_test_seed=448100,final_test_n=64,final_test='New independent follow-up test fields, not the previously inspected447100 cohort',
    training_loss_and_architecture='unchanged',checkpoint_every=250,loss_log_every=50,max_wall_seconds=21600,automatic_restarts=False,
    best_selection='Same validation rule, carrying parent best9250 as a fallback; training resumes10000, not9250',
    code_sha256={n:sha(ROOT/n) for n in ['model.py','engine.py','protocol.py','targets.py','train_base.py','continue_training.py']})
  write_json(ROOT/'plan.json',plan);write_json(ROOT/'STARTED.json',dict(time=time.time(),PID=os.getpid(),plan_sha256=sha(ROOT/'plan.json')))
  status(phase='restoring',run='R1',update=10000,max_updates=20000,learning_rate=LR)
  model=SteerableNCA('B').cuda().eval();model.load_state_dict(saved['model']);before=weight_hash(model)
  worker=Trainer(model,lr=LR);assert weight_hash(model)==before
  worker.restore_optimizer(saved['optimizer'])
  for param,index in zip(worker.optimizer.param_groups[0]['params'],saved['optimizer']['param_groups'][0]['params']):
    for key,value in saved['optimizer']['state'][index].items():
      assert torch.equal(worker.optimizer.state[param][key].cpu(),value.cpu()),key
  assert worker.optimizer.param_groups[0]['lr']==LR
  rng=rngs(445100)
  for key,g in rng.items():g.set_state(saved['rng'][key].cpu())
  torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([s.cpu() for s in saved['cuda_rng']])
  assert all(torch.equal(g.get_state().cpu(),saved['rng'][k].cpu()) for k,g in rng.items())
  assert torch.equal(torch.get_rng_state(),saved['torch_rng'].cpu())
  assert all(torch.equal(a.cpu(),b.cpu()) for a,b in zip(torch.cuda.get_rng_state_all(),saved['cuda_rng']))
  validation=cohort(32,446100);history=[];latest=None;loss=None
  audit=dict(passed=True,parent_update=10000,weight_hash=before,Adam_moments_and_steps_exact=True,all_training_and_global_rng_exact=True,
    old_learning_rate=saved['optimizer']['param_groups'][0]['lr'],new_learning_rate=worker.optimizer.param_groups[0]['lr'],original_checkpoint_unchanged=sha(source)==source_hash)
  write_json(ROOT/'resume_verification.json',audit);log('RESTORED R1 update10000: model, Adam moments/steps and RNG verified; LR0.0003')
  with (ROOT/'performance.tsv').open('w',newline='') as f:csv.writer(f,delimiter='\t').writerow(['run','update','sigma','formed48','continuous128','continuous256','exact256','mean_errors256','soft_IoU256'])
  for step in range(10000,20001):
    if step>10000:
      h,a,pos,pose,z=draw(8,rng);worker.step(h,a,prescribed(pos,pose,offsets('cuda')))
      loss=float(worker.objective);grad=float(worker.gradnorm)
      assert math.isfinite(loss) and math.isfinite(grad) and torch.equal(worker.final_theta,worker.theta)
    if step%50==0:
      log(f'R1 CONTINUATION update={step}/20000 LR={LR} loss={loss} elapsed_s={time.monotonic()-START:.1f}')
      status(phase='training',run='R1',update=step,max_updates=20000,additional_updates=step-10000,learning_rate=LR,loss=loss,best=best,latest_validation=latest)
    if step%250==0:
      r=evaluate(model,validation,path/f'validation_{step:05d}.npz');latest=dict(update=step,metrics=r);history.append(dict(update=step,validation=r,loss=loss))
      if step==10000:
        parent_history=json.loads((PARENT/'R1/validation_history.json').read_text());old=next(v for v in parent_history if v['update']==10000)
        assert r==old['validation'],'Resumed baseline differs from archived original10000 validation'
        audit['original_validation_baseline_exact']=True;write_json(ROOT/'resume_verification.json',audit)
      if score(r)>tuple(best['score']):
        best=dict(update=step,score=list(score(r)),validation=r,origin='continuation');save_torch(path/'best.pt',model.state_dict());write_json(path/'best.json',best)
      write_json(path/'validation_history.json',history);checkpoint(path,model,worker,step,rng,best)
      with (ROOT/'performance.tsv').open('a',newline='') as f:
        w=csv.writer(f,delimiter='\t')
        for sigma,v in r.items():w.writerow(['R1',step,sigma]+[v[k] for k in ['formed48','continuous128','continuous256','exact256','mean_errors256','soft_IoU256']])
      log(f'R1 VALIDATION update={step} '+ ' | '.join(f'{s}deg F<=48={v["formed48"]}/32 held256={v["continuous256"]}/32 errors256={v["mean_errors256"]:.3f} softIoU={v["soft_IoU256"]:.4f}' for s,v in r.items())+f' | best_update={best["update"]}')
    if (ROOT/'STOP').exists() or time.monotonic()-START>21600:
      checkpoint(path,model,worker,step,rng,best);status(phase='stopped',run='R1',update=step,best=best);return
  save_torch(path/'final.pt',model.state_dict());model.load_state_dict(torch.load(path/'best.pt',map_location='cuda',weights_only=True))
  result=evaluate(model,cohort(64,448100),path/'independent_test.npz');write_json(ROOT/'final_test.json',dict(R1=result))
  assert sha(source)==source_hash
  status(phase='complete',run='R1',update=20000,additional_updates=10000,best=best,independent_test=result)
  write_json(ROOT/'COMPLETE.json',dict(seconds=time.monotonic()-START,best=best,final_test=result));log('COMPLETE:10000 additional updates finished; no automatic continuation')

if __name__=='__main__':
  try:main()
  except Exception:
    failure=dict(error=traceback.format_exc(),elapsed_seconds=time.monotonic()-START);write_json(ROOT/'failure.json',failure);status(phase='failed',**failure);log(failure['error']);raise
