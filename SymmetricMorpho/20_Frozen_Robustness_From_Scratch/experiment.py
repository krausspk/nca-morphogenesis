"""One staged frozen-B fine-tuning run and one independent paired short test."""

import argparse
import hashlib
import json
import shutil
import random
import gc
from pathlib import Path
import time

import numpy as np
import torch

from archived_b import SteerableNCA as ArchivedB
from engine import Trainer,save_torch,weight_hash,write_json
from model import SteerableNCA,initial,TAU
from protocol import morphology_loss,prescribed,rotate_position
from targets import offsets,targets


ROOT = Path(__file__).resolve().parent
SHA = 'abafe5c199996f5a7d5566732eb3d957cfc3d49827c76a34e13808df8722acb7'
TRAIN_SEED,VALIDATION_SEED,TEST_SEED = 205720,205730,205740
SUPERVISION = (32,36,40,44,48)


def read(name):
  return json.loads((ROOT/name).read_text(encoding='utf-8'))



def generators(seed):
  return {key:torch.Generator(device='cuda').manual_seed(seed+offset)
    for key,offset in dict(h=0,pose=2000000,z=2,mixture=3).items()}


def draw(batch,rng,sigma=None):
  h,a,pos = initial(batch,'cuda','fixed',rng['h'])
  pose = (torch.arange(batch,device='cuda')%4)[torch.randperm(batch,device='cuda',generator=rng['pose'])]
  z = torch.randn(a.shape,device='cuda',generator=rng['z'])
  if sigma is None:
    u = torch.rand(batch,device='cuda',generator=rng['mixture'])
    p0,p5 = .25,.75
    degrees = torch.where(u<p0,0.,torch.where(u<p5,5.,10.))
  else:
    degrees = torch.full((batch,),float(sigma),device='cuda')
  a = (pose[:,None,None]*TAU/4+degrees[:,None,None]*(TAU/360)*z).remainder(TAU)
  return h,a,pos,pose,degrees,z


@torch.inference_mode()
def cohort(n,seed):
  h,a,pos,pose,_,z = draw(n,generators(seed),0)
  hashes = {key:hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()
    for key,value in dict(h=h,pos=pos,pose=pose,z=z).items()}
  return dict(h=h,pos=pos,pose=pose,z=z,hashes=hashes,seed=seed)


def metrics(e,q,wrong):
  exact = e==0
  formed = exact.any(1)
  first = np.where(formed,exact.argmax(1),-1)
  early = exact[:,:49].any(1)
  time_axis = np.arange(e.shape[1])[None]
  failed = formed[:,None]&(time_axis>first[:,None])&~exact
  fail = np.where(failed.any(1),failed.argmax(1),-1)
  recovered_mask = exact&(fail[:,None]>=0)&(time_axis>fail[:,None])
  recovered = np.where(recovered_mask.any(1),recovered_mask.argmax(1),-1)
  event = dict(first=first,fail=fail,recovery=recovered,early=early)
  report = dict(samples=len(e),formed48=int(early.sum()),ever_formed=int(formed.sum()),
    first_exact_median=float(np.median(first[formed])) if formed.any() else None,
    first_failure_median=float(np.median(fail[fail>=0])) if (fail>=0).any() else None,
    wrong_pose_exact_ever=int(wrong.any(1).sum()))
  for horizon in (128,256):
    if horizon>=e.shape[1]:
      continue
    continuous = early&~failed[:,:horizon+1].any(1)
    event[f'continuous{horizon}'] = continuous
    before_fail = fail[(fail>=0)&(fail<=horizon)]
    report.update({f'continuous_to{horizon}':int(continuous.sum()),
      f'exact{horizon}':int(exact[:,horizon].sum()),
      f'failed_after_formation{horizon}':int(len(before_fail)),
      f'first_failure_median{horizon}':float(np.median(before_fail)) if len(before_fail) else None,
      f'recovered{horizon}':int(((recovered>=0)&(recovered<=horizon)).sum()),
      f'mean_errors{horizon}':float(e[:,horizon].mean()),f'max_errors{horizon}':int(e[:,horizon].max()),
      f'mean_soft_iou{horizon}':float(q[:,horizon].astype(np.float64).mean()),
      f'min_soft_iou{horizon}':float(q[:,horizon].min()),f'wrong_pose_exact{horizon}':int(wrong[:,horizon].sum())})
  return report,event


@torch.inference_mode()
def evaluate(model,data,sigma,end=128):
  h = data['h'].clone()
  pos,pose = data['pos'],data['pose']
  n = len(h)
  a = (pose[:,None,None]*TAU/4+float(sigma)*(TAU/360)*data['z']).remainder(TAU)
  a0 = a.clone()
  bank = targets(pos,offsets('cuda'),4).bool()
  goal = bank[torch.arange(n,device='cuda'),pose]
  errors = torch.empty(n,end+1,device='cuda',dtype=torch.int16)
  iou = torch.empty(n,end+1,device='cuda')
  wrong = torch.zeros(n,end+1,device='cuda',dtype=torch.bool)
  for t in range(end+1):
    if t:
      h,a = model.step(h,a)
      assert torch.equal(a,a0),(sigma,t)
    p = model.logits(h).sigmoid()
    binary = p>=.5
    errors[:,t] = (binary!=goal).sum((1,2))
    iou[:,t] = (p*goal).sum((1,2))/(goal.sum((1,2))+(p*~goal).sum((1,2)))
    wrong[:,t] = (((binary[:,None]!=bank).sum((2,3)).min(1).values==0)&(errors[:,t]>0))
  e,q,w = errors.cpu().numpy(),iou.cpu().numpy(),wrong.cpu().numpy()
  phi,positions = pose.cpu().numpy(),pos.cpu().numpy()
  overall,events = metrics(e,q,w)
  by_phi = {str(k*90):metrics(e[phi==k],q[phi==k],w[phi==k])[0] for k in range(4)}
  individuals = [dict(organism=i,phi=int(phi[i]*90),seed_position=int(positions[i]),
    first_exact=int(events['first'][i]),first_failure=int(events['fail'][i]),first_recovery=int(events['recovery'][i]),
    formed48=bool(events['early'][i]),continuous_to128=bool(events['continuous128'][i]),
    errors128=int(e[i,128]),soft_iou128=float(q[i,128])) for i in range(n)]
  if end==256:
    for i,row in enumerate(individuals):
      row.update(continuous_to256=bool(events['continuous256'][i]),errors256=int(e[i,256]),soft_iou256=float(q[i,256]))
  return dict(overall=overall,per_phi=by_phi,sigma_degrees=sigma,seed=data['seed'],steps=end,
    paired_input_hashes=data['hashes'],angles_bitwise_frozen_all_steps=True),individuals


def validate(model,data):
  return {str(sigma):evaluate(model,data,sigma)[0] for sigma in (0,5,10)}


RUNS = dict(R1=dict(weight_seed=205700,training_seed=205720),R2=dict(weight_seed=206700,training_seed=206720))


def fresh(run):
  """Training initialization: constructor only; never deserialize prior weights."""
  torch.manual_seed(RUNS[run]['weight_seed'])
  return SteerableNCA('B').cuda().eval()


def score(record,run):
  r = record['validation']
  values = {s:r[s]['overall'] for s in ('0','5','10')}
  tail = (-record['update'],-list(RUNS).index(run))
  if values['0']['continuous_to128']==32:
    return (1,values['10']['continuous_to128'],values['5']['continuous_to128'],
      values['10']['formed48'],values['5']['formed48'],*tail)
  return (0,values['0']['continuous_to128'],values['0']['formed48'],
    values['10']['continuous_to128'],values['5']['continuous_to128'],*tail)


def audit():
  started = time.perf_counter()
  for name,item in read('provenance.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==item['sha256']
  assert hashlib.sha256((ROOT/'reference_task18.pt').read_bytes()).hexdigest()==SHA
  initial_hashes = {}
  for run in RUNS:
    model = fresh(run)
    path = ROOT/'runs'/run
    path.mkdir(parents=True,exist_ok=True)
    assert not (path/'init.pt').exists(),'Do not recreate independent initializations'
    save_torch(path/'init.pt',model.state_dict())
    initial_hashes[run] = dict(weight_seed=RUNS[run]['weight_seed'],weights_sha256=weight_hash(model),
      file_sha256=hashlib.sha256((path/'init.pt').read_bytes()).hexdigest(),
      older_training_weights_loaded=False,all_layers_fresh=True)
    write_json(path/'initial.json',initial_hashes[run])
  assert initial_hashes['R1']['weights_sha256']!=initial_hashes['R2']['weights_sha256']
  model = fresh('R1')
  rng = generators(205710)
  h,a,pos,pose,_,_ = draw(4,rng,5)
  h = h.detach().requires_grad_(True)
  initial_angle = a.clone()
  x = h
  for _ in range(128):
    x,a = model.step(x,a)
    assert torch.equal(a,initial_angle)
  late = morphology_loss(model.logits(x)[:,None],prescribed(pos,pose,offsets('cuda')))
  dh0 = torch.autograd.grad(late,h,retain_graph=True,allow_unused=False)[0]
  late.backward()
  grad = float(model.update[-1].weight.grad[:16].norm())
  assert grad>0 and torch.isfinite(dh0).all() and late.requires_grad
  assert int(model.update[-1].weight.grad[16].count_nonzero())==0
  late_gradient = dict(time=128,initial_h_connected=True,initial_h_gradient_norm=float(dh0.norm()),
    h_update_gradient_norm=grad,angle_output_row_gradient_zero=True)
  del x,h,late,dh0
  # Independent import of the same archived rule, freshly initialized with the same seed.
  torch.manual_seed(RUNS['R1']['weight_seed'])
  reference = ArchivedB('B').cuda().eval()
  assert weight_hash(reference)==initial_hashes['R1']['weights_sha256']
  with torch.inference_mode():
    x,a,pos,pose,_,_ = draw(4,rng,0)
    y,b = x.clone(),a.clone()
    for _ in range(48):
      x,a = model.step(x,a)
      y,b = reference.step(y,b)
      assert torch.equal(x,y) and torch.equal(a,b)
    from model import rotate
    for k in range(4):
      rh,ra = rotate(x,a,k)
      hh,aa = model.step(x,a)
      eh,ea = rotate(hh,aa,k)
      ah,ab = model.step(rh,ra)
      assert float((ah-eh).abs().max())<.002 and torch.equal(ab,ea)
    positions = torch.tensor([0,23,552,575],device='cuda')
    coords = offsets('cuda')
    bank = targets(positions,coords,4)
    for phi in range(4):
      for k in range(4):
        assert torch.equal(prescribed(rotate_position(positions,k),torch.full_like(positions,(phi+k)%4),coords),bank[:,phi].rot90(k,(1,2)))
  del model,reference
  gc.collect()
  torch.cuda.empty_cache()
  model = fresh('R1')
  torch.cuda.reset_peak_memory_stats()
  worker = Trainer(model,lr=.001)
  assert weight_hash(model)==initial_hashes['R1']['weights_sha256']
  assert all(int(v['step'])==0 and int(v['exp_avg'].count_nonzero())==0 and int(v['exp_avg_sq'].count_nonzero())==0 for v in worker.optimizer.state.values())
  torch.cuda.synchronize()
  before = time.perf_counter()
  for _ in range(3):
    h,a,pos,pose,_,_ = draw(8,rng)
    worker.step(h,a,prescribed(pos,pose,coords))
    assert torch.equal(worker.final_theta,worker.theta)
    assert torch.isfinite(worker.objective) and torch.isfinite(worker.gradnorm)
  torch.cuda.synchronize()
  elapsed = time.perf_counter()-before
  peak = torch.cuda.max_memory_allocated()/2**20
  result = dict(passed=True,reference_file_sha256=SHA,reference_weights_never_loaded_for_training=True,
    initializations=initial_hashes,distinct_initializations=True,variant='B',
    noisy_angles_bitwise_frozen128=True,zero_noise_rule_bitwise=True,C4_and_masks=True,
    late_gradient=late_gradient,capture_own_weights_optimizer_reset=True,
    dry_updates=3,dry_initialization='R1, same seed, discarded clone; no third initialization',
    dry_seconds=elapsed,seconds_per_update=elapsed/3,peak_allocated_mib=peak,
    proceed=elapsed/3<=.25 and peak<=2048,elapsed_seconds=time.perf_counter()-started)
  write_json(ROOT/'audit.json',result)
  print('AUDIT',result,flush=True)


def global_rng():
  name,keys,pos,gauss,cached = np.random.get_state()
  return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),python=random.getstate(),
    numpy=dict(name=name,keys=keys.tolist(),position=pos,has_gauss=gauss,cached_gaussian=cached))


def restore_global(saved):
  torch.set_rng_state(saved['torch'].cpu())
  torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda']])
  random.setstate(saved['python'])
  n = saved['numpy']
  np.random.set_state((n['name'],np.array(n['keys'],dtype=np.uint32),n['position'],n['has_gauss'],n['cached_gaussian']))


def train(run,end):
  started = time.perf_counter()
  if (ROOT/'failure.json').exists():
    raise RuntimeError('Failure already recorded: no new run or automatic repair')
  if not read('audit.json')['proceed']:
    raise RuntimeError('Dry-run limit failed')
  path = ROOT/'runs'/run
  if end==4000 and not read('stage_decisions.json')[run]['continue_to4000']:
    raise RuntimeError('Resource gate is closed')
  if (path/f'phase_{end}.json').exists():
    raise RuntimeError('Stage already complete: do not repeat updates')
  init = json.loads((path/'initial.json').read_text())
  assert hashlib.sha256((path/'init.pt').read_bytes()).hexdigest()==init['file_sha256']
  # Fresh constructor, including all h weights and readout. No pretrained load occurs.
  model = fresh(run)
  assert weight_hash(model)==init['weights_sha256']
  worker = Trainer(model,lr=.001)
  assert weight_hash(model)==init['weights_sha256']
  rng = generators(RUNS[run]['training_seed'])
  validation_data = cohort(32,VALIDATION_SEED)
  update,history,losses,seconds,counts,mixes = 0,[],[],0.,[0]*4,[0]*3
  resumed = None
  if (path/'resume.pt').exists():
    expected = json.loads((path/'hashes.json').read_text())['resume.pt']
    assert hashlib.sha256((path/'resume.pt').read_bytes()).hexdigest()==expected
    saved = torch.load(path/'resume.pt',map_location='cuda',weights_only=False)
    assert saved['update']<=end
    if end==4000:
      assert saved['update']>=2000 and (path/'phase_2000.json').exists()
    model.load_state_dict(saved['model'])  # Only this run's own interrupted/continued state.
    worker.restore_optimizer(saved['optimizer'])
    for key,value in saved['rng'].items():
      rng[key].set_state(value.cpu())
    restore_global(saved['global_rng'])
    update,history,losses,seconds = saved['update'],saved['history'],saved['losses'],saved['train_seconds']
    counts,mixes = saved['pose_counts'],saved['mix_counts']
    assert weight_hash(model)==saved['weights_sha256']
    for param,idx in zip(worker.optimizer.param_groups[0]['params'],saved['optimizer']['param_groups'][0]['params']):
      assert all(torch.equal(worker.optimizer.state[param][key],value) for key,value in saved['optimizer']['state'][idx].items())
    assert all(torch.equal(g.get_state().cpu(),saved['rng'][k].cpu()) for k,g in rng.items())
    resumed = dict(from_update=update,weights_optimizer_rng_bitwise=True,own_run_only=True)
    write_json(path/f'resume_audit_{update}.json',resumed)
    state = saved
  def save(current):
    save_torch(path/'resume.pt',current)
    save_torch(path/f'state_{current["update"]}.pt',current)
    hashes = json.loads((path/'hashes.json').read_text()) if (path/'hashes.json').exists() else {}
    for name in ('init.pt','best.pt','resume.pt',f'state_{current["update"]}.pt'):
      hashes[name] = hashlib.sha256((path/name).read_bytes()).hexdigest()
    write_json(path/'hashes.json',hashes)
  if not history:
    assert all(int(v['step'])==0 and int(v['exp_avg'].count_nonzero())==0 and int(v['exp_avg_sq'].count_nonzero())==0 for v in worker.optimizer.state.values())
    record = dict(update=0,validation=validate(model,validation_data),initial_candidate=True)
    history.append(record)
    shutil.copy2(path/'init.pt',path/'best.pt')
    write_json(path/'best.json',record)
    state = dict(model=model.state_dict(),optimizer=worker.optimizer.state_dict(),update=0,
      rng={k:g.get_state() for k,g in rng.items()},global_rng=global_rng(),history=history,losses=losses,
      train_seconds=0.,pose_counts=counts,mix_counts=mixes,weights_sha256=weight_hash(model))
    save(state)
    write_json(path/'history.json',history)
  best_score = max(score(row,run) for row in history)
  interval = time.perf_counter()
  initial_seconds = seconds
  while update<end:
    h,a,pos,pose,degrees,_ = draw(8,rng)
    worker.step(h,a,prescribed(pos,pose,offsets('cuda')))
    assert torch.equal(worker.final_theta,worker.theta)
    loss,grad = float(worker.objective),float(worker.gradnorm)
    if not np.isfinite([loss,grad]).all():
      raise FloatingPointError(f'{run} nonfinite loss or gradient after update{update+1}; no repair')
    losses.append(loss)
    update += 1
    counts = [n+int((pose==k).sum()) for k,n in enumerate(counts)]
    mixes = [n+int((degrees==k).sum()) for k,n in zip((0,5,10),mixes)]
    if update%500==0:
      torch.cuda.synchronize()
      seconds += time.perf_counter()-interval
      record = dict(update=update,mean_loss_last500=float(np.mean(losses[-500:])),
        early_loss=float(worker.early_loss),late_loss=float(worker.late_loss),gradient_norm=grad,
        train_seconds=seconds,pose_counts=counts,mix_counts=mixes,validation=validate(model,validation_data))
      history.append(record)
      if score(record,run)>best_score:
        best_score = score(record,run)
        save_torch(path/'best.pt',model.state_dict())
        write_json(path/'best.json',record)
      state = dict(model=model.state_dict(),optimizer=worker.optimizer.state_dict(),update=update,
        rng={k:g.get_state() for k,g in rng.items()},global_rng=global_rng(),history=history,losses=losses,
        train_seconds=seconds,pose_counts=counts,mix_counts=mixes,weights_sha256=weight_hash(model))
      save(state)
      write_json(path/'history.json',history)
      print('TRAIN',run,update,'loss',record['mean_loss_last500'],
        {s:dict(formed=r['overall']['formed48'],continuous=r['overall']['continuous_to128']) for s,r in record['validation'].items()},flush=True)
      interval = time.perf_counter()
  write_json(path/f'phase_{end}.json',dict(completed=True,updates=end,train_seconds=seconds,
    stage_update_seconds=seconds-initial_seconds,stage_process_seconds=time.perf_counter()-started,
    selected_update=json.loads((path/'best.json').read_text())['update'],resume=resumed))


def decisions():
  results = {}
  for run in RUNS:
    path = ROOT/'runs'/run
    assert (path/'phase_2000.json').exists()
    h = json.loads((path/'history.json').read_text())
    qualifying = [r['update'] for r in h if r['update']<=2000 and r['validation']['0']['overall']['formed48']>=8 and r['validation']['5']['overall']['formed48']>=1]
    results[run] = dict(continue_to4000=bool(qualifying),qualifying_updates=qualifying,
      rule='Same checkpoint <=2000 has formed48 at0>=8 and at5>=1; resource gate only.',
      no_scientific_success_claim=True,train_from_end_state=True)
  write_json(ROOT/'stage_decisions.json',results)
  print('GATES',results,flush=True)


def select():
  chosen = {}
  for run in RUNS:
    path = ROOT/'runs'/run
    end = 4000 if read('stage_decisions.json')[run]['continue_to4000'] else 2000
    assert (path/f'phase_{end}.json').exists()
    history = json.loads((path/'history.json').read_text())
    best = json.loads((path/'best.json').read_text())
    assert best==max(history,key=lambda r:score(r,run))
    chosen[run] = dict(update=best['update'],total_updates=end,
      target_eligible=best['validation']['0']['overall']['continuous_to128']==32,
      sha256=hashlib.sha256((path/'best.pt').read_bytes()).hexdigest(),score=score(best,run))
  preferred = max(RUNS,key=lambda run:chosen[run]['score'])
  assert not (ROOT/'final_test.json').exists()
  write_json(ROOT/'selection.json',dict(runs=chosen,preferred_by_validation=preferred,
    finalized_before_test=True,test_seed=TEST_SEED,test_horizon=256))
  print('SELECTION',chosen,preferred,flush=True)


@torch.inference_mode()
def final_test():
  if (ROOT/'final_test.json').exists():
    raise RuntimeError('One final cohort only: no repeated tests')
  selection = read('selection.json')
  assert selection['finalized_before_test']
  assert hashlib.sha256((ROOT/'reference_task18.pt').read_bytes()).hexdigest()==SHA
  data = cohort(64,TEST_SEED)
  started = time.perf_counter()
  results,individuals = {},[]
  files = dict(Task18=ROOT/'reference_task18.pt',**{run:ROOT/'runs'/run/'best.pt' for run in RUNS})
  for name,path in files.items():
    if name in RUNS:
      assert hashlib.sha256(path.read_bytes()).hexdigest()==selection['runs'][name]['sha256']
    model = SteerableNCA('B').cuda().eval()
    model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True),strict=True)
    results[name] = {}
    for sigma in (0,5,10,15):
      r,rows = evaluate(model,data,sigma,256)
      r['checkpoint_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
      results[name][str(sigma)] = r
      individuals.extend(dict(model=name,sigma_degrees=sigma,**row) for row in rows)
      print('FINAL',name,sigma,r['overall'],flush=True)
  torch.cuda.synchronize()
  write_json(ROOT/'final_test.json',dict(results=results,individuals=individuals,seed=TEST_SEED,
    elapsed_seconds=time.perf_counter()-started,trajectories=768,steps=256,stopped=True))


def stage1():
  for run in RUNS:
    train(run,2000)
    gc.collect()
    torch.cuda.empty_cache()
  decisions()


def stage2():
  for run in RUNS:
    if read('stage_decisions.json')[run]['continue_to4000']:
      train(run,4000)
      gc.collect()
      torch.cuda.empty_cache()
  select()


if __name__=='__main__':
  torch.set_num_threads(2)
  p = argparse.ArgumentParser()
  p.add_argument('stage',choices=('audit','stage1','stage2','test'))
  args = p.parse_args()
  try:
    dict(audit=audit,stage1=stage1,stage2=stage2,test=final_test)[args.stage]()
  except Exception as exc:
    write_json(ROOT/'failure.json',dict(stage=args.stage,error=repr(exc),stopped=True,no_retry=True))
    raise

