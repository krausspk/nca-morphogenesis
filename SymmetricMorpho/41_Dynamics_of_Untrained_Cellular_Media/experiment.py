"""Frozen Task41 plan and batched original-update experiment; no optimization."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import numpy as np
import torch
from torch import nn
from torch.func import functional_call, stack_module_state
from model import SteerableNCA

ROOT=Path(__file__).resolve().parent
PROJECT=Path('/home/claus/projects/SymmetricMorpho')
SOURCE=PROJECT/'20_Frozen_Robustness_From_Scratch'
EXPECTED='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
SNAPS=[0,4,16,64,256,1024,4096]
COLS=['activity_RMS','step_infinity','spatial_variance','neighbor_MSE_x','neighbor_MSE_y','correlation_x','correlation_y','state_RMS','black_count','F_Hamming']

def sha(path):
  h=hashlib.sha256()
  with Path(path).open('rb') as f:
    for data in iter(lambda:f.read(2**20),b''):h.update(data)
  return h.hexdigest()

def weight_hash(model):
  h=hashlib.sha256()
  for value in model.state_dict().values():h.update(value.cpu().numpy().tobytes())
  return h.hexdigest()

def write(name,obj):
  p=ROOT/name;tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)

def save(name,**obj):
  p=ROOT/name;tmp=p.with_name(p.name+'.tmp')
  with tmp.open('wb') as f:np.savez_compressed(f,**obj)
  os.replace(tmp,p)

class OriginalUpdate(nn.Module):
  def __init__(self,nca):
    super().__init__();self.nca=nca
  def forward(self,h):
    out,theta=self.nca.step(h,h.new_zeros(h.shape[:-1]))
    return out,theta,self.nca.logits(h)

def setup():
  torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
  assert torch.cuda.is_available()
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  assert sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  free=shutil.disk_usage(ROOT).free;assert free>5*2**30
  assert os.statvfs(ROOT).f_favail>5000
  return torch.device('cuda:0')

def load_models(device):
  rows=json.loads((ROOT/'models.json').read_text());models=[]
  for row in rows:
    m=SteerableNCA('B');m.load_state_dict(torch.load(ROOT/row['file'],map_location='cpu',weights_only=True))
    assert weight_hash(m)==row['float32_weight_sha256']
    models.append(OriginalUpdate(m.double().eval().requires_grad_(False)).to(device))
  params,buffers=stack_module_state(models)
  assert not any(v.requires_grad for v in params.values())
  forward=torch.vmap(lambda p,b,x:functional_call(models[0],(p,b),(x,)),in_dims=(0,0,0))
  return rows,models,params,buffers,forward

def prepare():
  assert not (ROOT/'plan.json').exists()
  device=setup();(ROOT/'weights').mkdir(exist_ok=True)
  subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv,noheader'],check=True)
  rows=[]
  for i,seed in enumerate(list(range(410100,410116))+[None,205700]):
    kind='untrained' if i<16 else ('trained' if i==16 else 'R1_initial')
    if seed is not None:torch.manual_seed(seed)
    m=SteerableNCA('B')
    if kind=='trained':m.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True))
    if kind=='R1_initial':
      archived=torch.load(SOURCE/'runs/R1/init.pt',map_location='cpu',weights_only=True)
      assert all(torch.equal(v,archived[k]) for k,v in m.state_dict().items()),'Original R1 initialization not reproduced'
      m.load_state_dict(archived)
    name=f'weights/m{i:02d}.pt';torch.save(m.state_dict(),ROOT/name)
    rows.append(dict(index=i,id=f'm{i:02d}',kind=kind,weight_seed=seed,file=name,file_sha256=sha(ROOT/name),float32_weight_sha256=weight_hash(m)))
  assert len({r['float32_weight_sha256'] for r in rows})==18
  write('models.json',rows)
  fields=[]
  for seed in range(410200,410204):
    rng=torch.Generator(device='cpu').manual_seed(seed)
    fields.append(torch.randn(24,24,16,generator=rng,dtype=torch.float64).numpy())
  fields=np.stack(fields);starts=np.stack([.05*fields,.05*fields,.5*fields,2*fields])
  starts[1,:,0,0,:4]+=2
  target=np.load(PROJECT/'35_Fixed_Point_Verification_and_Spectral_Stability/target.npz')['target'].astype(bool)
  assert target.sum()==20 and not target[0,0]
  save('initial_fields.npz',standardized=fields,initial=starts,target=target,field_seeds=np.arange(410200,410204))
  rows,models,p,b,forward=load_models(device)
  h=torch.from_numpy(starts.reshape(16,24,24,16)).to(device).unsqueeze(0).repeat(18,1,1,1,1)
  discrepancies=[]
  with torch.inference_mode():
    actual,theta,logits=forward(p,b,h)
    assert not bool(theta.any())
    for i,m in enumerate(models):
      direct,angle,readout=m(h[i]);error=float((actual[i]-direct).abs().max())
      assert error<1e-12 and bool(torch.equal(logits[i]>0,readout>0))
      discrepancies.append(error)
    torch.cuda.synchronize();begin=time.monotonic();state=h
    for t in range(32):state,_,_=forward(p,b,state)
    torch.cuda.synchronize();seconds=(time.monotonic()-begin)/32
  assert seconds*4097<7200,'Insufficient compute budget'
  env=dict(torch=torch.__version__,numpy=np.__version__,physical_GPU=1,visible_device=str(device),GPU_name=torch.cuda.get_device_name(device),
           GPU_uuid='GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4',benchmark_seconds_per_step_all288=seconds,estimated_seconds=seconds*4097,
           free_bytes=shutil.disk_usage(ROOT).free,free_inodes=os.statvfs(ROOT).f_favail,private_data_path=str(ROOT),threads=4,
           initial_vmap_direct_max_error=discrepancies,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'))
  write('environment.json',env)
  plan=dict(task=41,original_architecture='Task20 SteerableNCA B, unmodified model.py, initialized in float32 then promoted',
    initialization='CPU torch.manual_seed then original constructor, including default Linear initialization, output std.02, output bias0, readout bias-1',
    weight_seeds=list(range(410100,410116)),field_seeds=list(range(410200,410204)),conditions=['A: .05 no organizer','B: .05 organizer','C: .5 no organizer','D: 2 no organizer'],
    seed_row_col=[0,0],organizer='add2 to first4 components once at t0 only',independent_models=16,fields=4,untrained_runs=256,trained_runs=16,R1_initial_extra_runs=16,
    horizon=4096,dtype='float64',theta='fixed0',synchronous=True,original_update='vmap functional_call wrapping original model.step and logits; independently checked against direct calls',
    metrics_every_update=list(COLS),snapshot_times=SNAPS,tail_times=list(range(4065,4097)),outgoing_step_at4096='single diagnostic update4097 not a continuation arm',
    stationary_RMS=1e-10,stationary_infinity=1e-8,stationary_consecutive=32,correlation_undefined_variance=1e-24,
    endpoint_reproducibility='all6 pairwise RMS distances between4 full endpoint fields, absolute coordinates only, no optimized translation',
    independent_unit='weight initialization; aggregate4 fields within each model before median and .1/.9 quantiles over16 models; trained4 fields shown individually',
    example_selection='B condition: rank models by log10(mean final activity, floor1e-16) and log10(mean final spatial variance,floor1e-24); minimize sum squared ranks-to-midrank; tie model ID; replicate closest squared log-distance to its model means; atypical if a different stationary/nonstationary class exists choose same median-rank rule within opposite class',
    plot_map='cell L2 of spatially centered16D state; common scale determined from shown actual maps; no component PCA/spectra/basin tests',
    snapshots_response=[0,4,16,64,256,1024,4096],time_summary='all4097 samples stored; display all0..128 then nearest unique geometric times to4096; no data interpolation',
    max_compute_seconds=7200,checkpoint_every=256,sources={str(p.relative_to(PROJECT)):sha(p) for p in [SOURCE/'model.py',SOURCE/'runs/R1/best.pt',SOURCE/'runs/R1/init.pt',SOURCE/'runs/R1/initial.json']},
    scientific_code_sha256={n:sha(ROOT/n) for n in ['experiment.py','model.py']},initial_fields_sha256=sha(ROOT/'initial_fields.npz'),original_R1_initial_reproduced=True,
    integration='User explicitly requests integration into Supplemental; do not alter main text or earlier experiments')
  write('plan.json',plan);print(json.dumps(env,indent=2),flush=True)

def run(resume=False):
  device=setup();plan=json.loads((ROOT/'plan.json').read_text())
  assert all(sha(ROOT/n)==s for n,s in plan['scientific_code_sha256'].items())
  assert sha(ROOT/'initial_fields.npz')==plan['initial_fields_sha256']
  assert not (ROOT/'complete.json').exists()
  marker=ROOT/'STARTED.json'
  if marker.exists():assert resume,'Explicit resume required'
  else:write('STARTED.json',dict(plan_sha256=sha(ROOT/'plan.json'),time=time.time()))
  rows,models,p,b,forward=load_models(device)
  z=np.load(ROOT/'initial_fields.npz');initial=z['initial'].reshape(16,24,24,16);target=torch.from_numpy(z['target']).to(device)
  h=torch.from_numpy(initial).to(device).unsqueeze(0).repeat(18,1,1,1,1)
  metrics=np.full((4097,18,16,len(COLS)),np.nan)
  pair=np.full((4097,18,4),np.nan);snapshots=np.zeros((7,18,16,24,24,16));tail=np.zeros((32,18,16,24,24,16))
  firstF=np.full((18,16),-1,int);everF=np.zeros((18,16),int)
  first=0
  checkpoint=ROOT/'checkpoint.npz'
  if resume:
    with np.load(checkpoint) as q:
      h=torch.from_numpy(q['h']).to(device);first=int(q['next_t']);metrics[:first]=q['metrics'];pair[:first]=q['pair'];snapshots[:]=q['snapshots'];tail[:]=q['tail'];firstF[:]=q['firstF'];everF[:]=q['everF']
  begin=time.monotonic()
  with torch.inference_mode():
    for t in range(first,4097):
      out,theta,logits=forward(p,b,h)
      assert not bool(theta.any()) and bool(torch.isfinite(out).all())
      step=out-h;center=h-h.mean((2,3),keepdim=True);variance=center.square().mean((2,3,4))
      dx=h-h.roll(-1,3);dy=h-h.roll(-1,2)
      covx=(center*center.roll(-1,3)).mean((2,3,4));covy=(center*center.roll(-1,2)).mean((2,3,4))
      cx=torch.where(variance>1e-24,covx/variance,torch.nan);cy=torch.where(variance>1e-24,covy/variance,torch.nan)
      black=logits>0;errors=(black!=target).sum((2,3))
      summary=torch.stack((step.square().mean((2,3,4)).sqrt(),step.abs().amax((2,3,4)),variance,dx.square().mean((2,3,4)),dy.square().mean((2,3,4)),cx,cy,h.square().mean((2,3,4)).sqrt(),black.sum((2,3)),errors),-1)
      metrics[t]=summary.cpu().numpy()
      correct=(errors==0).cpu().numpy();firstF=np.where((firstF<0)&correct,t,firstF);everF+=correct
      difference=h[:,4:8]-h[:,:4];pair[t]=difference.square().mean((2,3,4)).sqrt().cpu().numpy()
      if t in SNAPS:snapshots[SNAPS.index(t)]=h.cpu().numpy()
      if t>=4065:tail[t-4065]=h.cpu().numpy()
      if t and t%256==0 and t<4096:
        save('checkpoint.npz',h=out.cpu().numpy(),next_t=np.array(t+1),metrics=metrics[:t+1],pair=pair[:t+1],snapshots=snapshots,tail=tail,firstF=firstF,everF=everF)
        write('progress.json',dict(t=t,total=4096,elapsed_seconds=time.monotonic()-begin,remaining_seconds=(time.monotonic()-begin)/(t-first+1)*(4096-t)))
        print('t',t,'seconds',round(time.monotonic()-begin,1),'activity_range',float(summary[...,0].min()),float(summary[...,0].max()),flush=True)
      if time.monotonic()-begin>7200:raise RuntimeError('Frozen compute limit reached; checkpoint retained, no automatic retry')
      if t<4096:h=out
    final_next=out.cpu().numpy()
  (ROOT/'raw').mkdir(exist_ok=True)
  for i,row in enumerate(rows):
    name=f'raw/{row["id"]}.npz'
    save(name,metrics=metrics[:,i],pair_RMS=pair[:,i],snapshots=snapshots[:,i],tail_states=tail[:,i],next_final=final_next[i],first_exact_F=firstF[i],exact_F_samples=everF[i],times=np.arange(4097),snapshot_times=np.array(SNAPS),tail_times=np.arange(4065,4097),columns=np.array(COLS))
  final=snapshots[-1].reshape(18,4,4,24,24,16)
  distances=np.sqrt(np.mean((final[:,:,:,None]-final[:,:,None,:])**2,axis=(4,5,6)))
  save('endpoint_reproducibility.npz',RMS=distances)
  assert all(sha(ROOT/row['file'])==row['file_sha256'] for row in rows)
  write('complete.json',dict(completed=True,models=18,total_runs=288,primary_untrained=256,trained=16,R1_initial_extra=16,
    horizon=4096,seconds=time.monotonic()-begin,original_weights_unchanged=True,optimization_steps=0,
    free_bytes=shutil.disk_usage(ROOT).free,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))
  print('COMPLETE',json.dumps(json.loads((ROOT/'complete.json').read_text())),flush=True)

if __name__=='__main__':
  parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
  if args.prepare:prepare()
  else:run(args.resume)
