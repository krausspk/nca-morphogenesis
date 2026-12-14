"""Independent, bounded 2D F training; continuously flushed performance logs."""
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import time
import traceback
import numpy as np
import torch
from engine import Trainer, save_torch, write_json, weight_hash
from model import SteerableNCA, initial, TAU, STATE_DIM
from protocol import prescribed
from targets import offsets, targets

ROOT=Path(__file__).resolve().parent
START=time.monotonic()
RUNS=[dict(name='R1',weight_seed=434100,training_seed=435100),dict(name='R2',weight_seed=434200,training_seed=435200)]

def log(message):
  print(time.strftime('%Y-%m-%d %H:%M:%S%z'),message,flush=True)

def status(**data):
  write_json(ROOT/'status.json',dict(elapsed_seconds=round(time.monotonic()-START,1),**data))

def rngs(seed):
  return {k:torch.Generator(device='cuda').manual_seed(seed+v) for k,v in dict(h=0,pose=2000000,z=2,mixture=3).items()}

def draw(n,rng,sigma=None):
  h,a,pos=initial(n,'cuda','fixed',rng['h'])
  pose=(torch.arange(n,device='cuda')%4)[torch.randperm(n,device='cuda',generator=rng['pose'])]
  z=torch.randn(a.shape,device='cuda',generator=rng['z'])
  if sigma is None:
    u=torch.rand(n,device='cuda',generator=rng['mixture']);degrees=torch.where(u<.25,0.,torch.where(u<.75,5.,10.))
  else:degrees=torch.full((n,),float(sigma),device='cuda')
  a=(pose[:,None,None]*TAU/4+degrees[:,None,None]*TAU/360*z).remainder(TAU)
  return h,a,pos,pose,z

def cohort(n,seed):
  h,a,pos,pose,z=draw(n,rngs(seed),0)
  return dict(h=h,pos=pos,pose=pose,z=z)

@torch.inference_mode()
def evaluate(model,data,save_path=None):
  result={};arrays={};n=len(data['h']);bank=targets(data['pos'],offsets('cuda'),4).bool();goal=bank[torch.arange(n,device='cuda'),data['pose']]
  for sigma in [0,5,10]:
    h=data['h'].clone();a=(data['pose'][:,None,None]*TAU/4+sigma*TAU/360*data['z']).remainder(TAU);a0=a.clone()
    errors=[];ious=[]
    for t in range(257):
      logits=model.logits(h);binary=logits>0;p=logits.sigmoid()
      errors.append((binary!=goal).sum((1,2)));ious.append((p*goal).sum((1,2))/(goal.sum((1,2))+(p*~goal).sum((1,2))))
      if t<256:h,a=model.step(h,a)
    assert torch.equal(a,a0)
    e=torch.stack(errors,1).cpu().numpy();iou=torch.stack(ious,1).cpu().numpy();exact=e==0;formed=exact[:,:49].any(1);first=exact.argmax(1);ever=exact.any(1)
    def kept(end):return formed&np.all(exact|(np.arange(257)[None,:]<first[:,None])|(np.arange(257)[None,:]>end),axis=1)
    c128,c256=kept(128),kept(256)
    result[str(sigma)]=dict(n=n,formed48=int(formed.sum()),ever=int(ever.sum()),continuous128=int(c128.sum()),continuous256=int(c256.sum()),
      exact128=int(exact[:,128].sum()),exact256=int(exact[:,256].sum()),mean_errors256=float(e[:,256].mean()),soft_IoU256=float(iou[:,256].mean()),
      per_orientation={str(k*90):dict(n=int((data['pose'].cpu().numpy()==k).sum()),continuous256=int(c256[data['pose'].cpu().numpy()==k].sum())) for k in range(4)})
    arrays[f'errors_{sigma}']=e;arrays[f'soft_IoU_{sigma}']=iou
  if save_path:
    with save_path.open('wb') as f:np.savez_compressed(f,**arrays,pose=data['pose'].cpu().numpy(),seed_position=data['pos'].cpu().numpy())
  return result

def score(r):
  return (int(r['0']['continuous128']==r['0']['n']),r['0']['continuous256'],r['10']['continuous256'],r['5']['continuous256'],r['0']['formed48'],-r['0']['mean_errors256'],r['0']['soft_IoU256'])

def checkpoint(path,model,trainer,step,rng,best):
  save_torch(path/'latest.pt',dict(model=model.state_dict(),optimizer=trainer.optimizer.state_dict(),update=step,
    rng={k:g.get_state() for k,g in rng.items()},torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),best=best))

def main():
  assert not (ROOT/'STARTED.json').exists(),'No automatic duplicate run'
  assert torch.cuda.is_available() and STATE_DIM==2
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
  assert torch.cuda.get_device_properties(0).total_memory>2*2**30
  environment=dict(host=platform.node(),python=platform.python_version(),torch=torch.__version__,GPU=torch.cuda.get_device_name(0),physical_GPU=1,
    memory_free_bytes=torch.cuda.mem_get_info()[0],disk_free_bytes=os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize,free_inodes=os.statvfs(ROOT).f_favail)
  assert environment['memory_free_bytes']>3*2**30 and environment['disk_free_bytes']>2*2**30 and environment['free_inodes']>1000
  write_json(ROOT/'environment.json',environment)
  plan=dict(state_dimension=2,grid=24,hidden_width=64,perception_dimension=8,update_outputs=3,orientation='fixed within trajectory',
    model='Fresh original constructor with dimensions adapted, no pretrained weights',organizer='Original amplitude +2 in both available components',
    optimizer='Adam lr.001, batch8, gradient clipping1, full128-step BPTT, original captured Trainer',runs=RUNS,updates_per_run=10000,
    early=[32,36,40,44,48],late=[64,80,96,112,128],loss='Equal early/late mean weighted BCE, foreground weight4',
    training_angular_SD=[0,5,10],mixture=[.25,.5,.25],four_poses_balanced_per_batch=True,validation_seed=436100,test_seed=437100,
    validation_n=32,validation_every=250,validation_horizon=256,loss_log_every=50,final_test_n=64,
    checkpoint_every=250,max_wall_seconds=21600,automatic_restarts=False,automatic_architecture_search=False,
    final_test='Independent64-field cohort on each run best validation checkpoint, once after both runs; no selection on test',
    stop_file='Create STOP in task directory for a checkpointed graceful stop',
    code_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['model.py','engine.py','protocol.py','targets.py','train.py']})
  write_json(ROOT/'plan.json',plan);write_json(ROOT/'STARTED.json',dict(time=time.time(),PID=os.getpid(),plan_sha256=hashlib.sha256((ROOT/'plan.json').read_bytes()).hexdigest()))
  validation=cohort(32,436100)
  with (ROOT/'performance.tsv').open('w',newline='') as f:
    csv.writer(f,delimiter='\t').writerow(['run','update','sigma','formed48','continuous128','continuous256','exact256','mean_errors256','soft_IoU256'])
  for run in RUNS:
    name=run['name'];path=ROOT/name;path.mkdir();torch.manual_seed(run['weight_seed']);model=SteerableNCA('B').cuda().eval()
    assert model.update[0].in_features==8 and model.readout.in_features==2
    initial_hash=weight_hash(model);save_torch(path/'init.pt',model.state_dict());log(f'{name} INITIALIZING fresh 2D model seed={run["weight_seed"]}')
    status(phase='initializing',run=name,update=0,max_updates=10000)
    worker=Trainer(model,lr=.001);assert weight_hash(model)==initial_hash,'Capture modified fresh weights'
    rng=rngs(run['training_seed']);best=None;history=[];last_loss=None;latest_validation=None
    for step in range(10001):
      if step:
        h,a,pos,pose,z=draw(8,rng);worker.step(h,a,prescribed(pos,pose,offsets('cuda')))
        last_loss=float(worker.objective);grad=float(worker.gradnorm)
        assert math.isfinite(last_loss) and math.isfinite(grad),'Nonfinite training'
        assert torch.equal(worker.final_theta,worker.theta),'Angles changed'
      if step%50==0:
        log(f'{name} TRAIN update={step}/10000 loss={last_loss} elapsed_s={time.monotonic()-START:.1f}')
        status(phase='training',run=name,update=step,max_updates=10000,loss=last_loss,best=best,latest_validation=latest_validation)
      if step%250==0:
        status(phase='validation',run=name,update=step,max_updates=10000,loss=last_loss,best=best)
        r=evaluate(model,validation,path/f'validation_{step:05d}.npz');latest_validation=dict(update=step,metrics=r);entry=dict(update=step,validation=r,loss=last_loss)
        history.append(entry);write_json(path/'validation_history.json',history)
        if best is None or score(r)>tuple(best['score']):
          best=dict(update=step,score=list(score(r)),validation=r);save_torch(path/'best.pt',model.state_dict());write_json(path/'best.json',best)
        checkpoint(path,model,worker,step,rng,best)
        with (ROOT/'performance.tsv').open('a',newline='') as f:
          w=csv.writer(f,delimiter='\t')
          for sigma,v in r.items():w.writerow([name,step,sigma]+[v[k] for k in ['formed48','continuous128','continuous256','exact256','mean_errors256','soft_IoU256']])
        log(f'{name} VALIDATION update={step} '+ ' | '.join(f'{s}deg F<=48={v["formed48"]}/32 held128={v["continuous128"]}/32 held256={v["continuous256"]}/32 errors256={v["mean_errors256"]:.3f} softIoU={v["soft_IoU256"]:.4f}' for s,v in r.items())+f' | best_update={best["update"]}')
        status(phase='training',run=name,update=step,max_updates=10000,loss=last_loss,latest_validation=r,best=best)
      if (ROOT/'STOP').exists() or time.monotonic()-START>21600:
        checkpoint(path,model,worker,step,rng,best);status(phase='stopped',run=name,update=step,reason='STOP file or6hour budget',best=best);log('STOPPED with own checkpoint');return
    save_torch(path/'final.pt',model.state_dict());log(f'{name} COMPLETE best_update={best["update"]}')
    del worker,model;torch.cuda.empty_cache()
  final={};test=cohort(64,437100)
  for run in RUNS:
    path=ROOT/run['name'];m=SteerableNCA('B').cuda().eval();m.load_state_dict(torch.load(path/'best.pt',map_location='cuda',weights_only=True))
    final[run['name']]=evaluate(m,test,path/'independent_test.npz');log(f'{run["name"]} FINAL_TEST '+json.dumps(final[run['name']]))
  write_json(ROOT/'final_test.json',final);status(phase='complete',runs=2,updates_per_run=10000,independent_test=final);write_json(ROOT/'COMPLETE.json',dict(seconds=time.monotonic()-START,final_test=final));log('COMPLETE: bounded experiment ended; no automatic continuation')

if __name__=='__main__':
  try:main()
  except Exception:
    failure=dict(error=traceback.format_exc(),elapsed_seconds=time.monotonic()-START)
    write_json(ROOT/'failure.json',failure);status(phase='failed',**failure);log(failure['error']);raise
