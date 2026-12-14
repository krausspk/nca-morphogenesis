"""One matched late-time experiment, with prospectively triggered continuations."""
import json
import time
import traceback
import numpy as np
import torch
from model import SteerableNCA
from dynamics import local,neighbors
from prepare import ROOT,SOURCE,LATE,EARLY,EXPECTED,sha,write

def load_model(dtype,device):
  model=SteerableNCA('B').to(device=device,dtype=dtype)
  model.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location=device,weights_only=True))
  model.requires_grad_(False);model.eval()
  return model

def local_jac(model,x,n):
  z=torch.tensor(x,dtype=next(model.parameters()).dtype,requires_grad=True)
  nb=torch.tensor(n,dtype=z.dtype)
  return torch.autograd.functional.jacobian(lambda v:local(model,v,nb),z).detach().numpy()

def fixed_analysis(h0):
  cpu32=load_model(torch.float32,'cpu');cpu64=load_model(torch.float64,'cpu')
  original=torch.from_numpy(h0);nb=neighbors(original).numpy();xs=h0[:,23,20]
  jac32=[];jac64=[];roots=[];rootjac=[];records=[]
  with torch.no_grad():
    next32,_=cpu32.step(original,torch.zeros((8,24,24)));next64,_=cpu64.step(original.double(),torch.zeros((8,24,24),dtype=torch.float64))
    full32=next32.numpy();full64=next64.numpy()
  for i in range(8):
    J32=local_jac(cpu32,xs[i],nb[i]);J64=local_jac(cpu64,xs[i],nb[i]);jac32.append(J32);jac64.append(J64)
    def fn(x):
      with torch.no_grad():
        return local(cpu64,torch.tensor(x,dtype=torch.float64),torch.tensor(nb[i],dtype=torch.float64)).numpy()
    x=xs[i].astype('float64');iterations=0
    for iterations in range(40):
      residual=fn(x)-x;norm=np.linalg.norm(residual)
      if norm<1e-12:
        break
      J=local_jac(cpu64,x,nb[i])-np.eye(16)
      try:
        direction=np.linalg.solve(J,-residual)
      except np.linalg.LinAlgError:
        break
      accepted=False
      for exponent in range(11):
        trial=x+direction*(.5**exponent)
        if np.linalg.norm(fn(trial)-trial)<norm:
          x=trial;accepted=True;break
      if not accepted:
        break
    residual=float(np.linalg.norm(fn(x)-x));distance=float(np.linalg.norm(x-xs[i]));RJ=local_jac(cpu64,x,nb[i])
    roots.append(x);rootjac.append(RJ)
    records.append(dict(organism=i,root_residual=residual,root_distance=distance,root_iterations=iterations+1,
      root_accepted=bool(residual<1e-10 and distance<1e-3),root_rho=float(abs(np.linalg.eigvals(RJ)).max()),
      initial_rho32=float(abs(np.linalg.eigvals(J32.astype('float64'))).max()),initial_rho64=float(abs(np.linalg.eigvals(J64)).max()),
      initial_sigma64=float(np.linalg.svd(J64,compute_uv=False)[0]),
      initial_D_residual32=float(np.linalg.norm((full32-h0)[i,23,20].astype('float64'))),
      initial_D_residual64=float(np.linalg.norm(full64[i,23,20]-xs[i])),
      tissue_max_cell_L2_32=float(np.linalg.norm((full32-h0)[i].astype('float64'),axis=-1).max()),
      tissue_max_cell_L2_64=float(np.linalg.norm(full64[i]-h0[i],axis=-1).max()),
      tissue_step_RMS32=float(np.sqrt(((full32[i].astype('float64')-h0[i])**2).mean())),
      tissue_step_RMS64=float(np.sqrt(((full64[i]-h0[i])**2).mean()))))
  np.savez_compressed(ROOT/'fixed_analysis.npz',reference_h=h0,reference_next32=full32,reference_next64=full64,
    Jacobians32=np.array(jac32),Jacobians64=np.array(jac64),roots64=np.array(roots),root_Jacobians64=np.array(rootjac),neighbors=nb)
  write('fixed_analysis.json',records)

class Runner:
  def __init__(self,model,h0,initial_D,dtype):
    self.model=model;self.dtype=dtype;self.device='cuda';self.ids=list(range(13));self.original=torch.tensor(h0,device='cuda',dtype=dtype)
    self.full=self.original[:,None].repeat(1,13,1,1,1);self.full[:,:,23,20]=torch.tensor(initial_D,device='cuda',dtype=dtype)
    self.frozen=self.full[:,:,23,20].clone();self.replay=self.frozen.clone();self.frozenN=neighbors(self.original)[:,None].clone()
    self.theta=torch.zeros((104,24,24),device='cuda',dtype=dtype);self.max_control_error=0.;self.first_error=0.

  def subset(self,ids):
    current=[self.ids.index(k) for k in ids]
    self.full=self.full[:,current].clone();self.frozen=self.frozen[:,current].clone();self.replay=self.replay[:,current].clone();self.ids=ids
    self.theta=torch.zeros((8*len(ids),24,24),device='cuda',dtype=self.dtype)

  def run(self,start,stop,label,target,maps):
    K=len(self.ids);N=stop-start+1
    hh=np.empty((3,8,K,N,16),dtype='float32' if self.dtype==torch.float32 else 'float64')
    ll=np.empty((3,8,K,N),dtype=hh.dtype);steps=np.zeros((3,8,K,N));grid_step=np.zeros((8,K,N));absolute=np.empty((3,8,K,N))
    whole=np.empty((3,8,K-1,N));grid_absolute=np.empty((8,K,N));packed=np.empty((3,8,K,N,72),dtype='uint8')
    distance_maps=np.empty((8,K-1,N,24,24),dtype='float32') if maps else np.empty((0,),dtype='float32')
    snapshots=[];snapshot_times=[];neighbor_series=np.empty((8,N,4,16),dtype=hh.dtype)
    target_gpu=torch.tensor(target,device='cuda');theta_before=self.theta.clone()
    prev_center=None;prev_full=None
    with torch.inference_mode():
      for index,tau in enumerate(range(start,stop+1)):
        if index:
          beforeN=neighbors(self.full[:,0])[:,None]
          self.frozen=local(self.model,self.frozen,self.frozenN)
          self.replay=local(self.model,self.replay,beforeN)
          flat,self.theta=self.model.step(self.full.reshape(8*K,24,24,16),self.theta)
          self.full=flat.reshape(8,K,24,24,16)
        center=torch.stack((self.frozen,self.replay,self.full[:,:,23,20]))
        logits_full=self.model.logits(self.full);logits=torch.stack((self.model.logits(self.frozen),self.model.logits(self.replay),logits_full[:,:,23,20]))
        self.max_control_error=max(self.max_control_error,float(abs(self.replay[:,0]-self.full[:,0,23,20]).max()))
        if tau==1:
          self.first_error=float(abs(center-center[2:3]).max())
        hh[:,:,:,index]=center.cpu().numpy();ll[:,:,:,index]=logits.cpu().numpy()
        neighbor_series[:,index]=neighbors(self.full[:,0]).cpu().numpy()
        pair_center=(center[:,:,1:].double()-center[:,:,0,None].double()).norm(dim=-1)
        diff=self.full[:,1:].double()-self.full[:,0,None].double();pixel=diff.norm(dim=-1)
        whole[:,:,:,index]=torch.stack((pair_center[0],pair_center[1],diff.square().sum((2,3,4)).sqrt())).cpu().numpy()
        if maps:
          distance_maps[:,:,index]=pixel.cpu().numpy()
        absolute[:,:,:,index]=(center.double()-self.original[:,23,20][None,:,None].double()).norm(dim=-1).cpu().numpy()
        grid_absolute[:,:,index]=(self.full.double()-self.original[:,None].double()).square().mean((2,3,4)).sqrt().cpu().numpy()
        if index:
          steps[:,:,:,index]=(center.double()-prev_center.double()).norm(dim=-1).cpu().numpy()
          grid_step[:,:,index]=(self.full.double()-prev_full.double()).square().mean((2,3,4)).sqrt().cpu().numpy()
        mask_full=logits_full>0
        mask_frozen=target_gpu[None,None].expand(8,K,24,24).clone();mask_frozen[:,:,23,20]=logits[0]>0
        mask_replay=mask_full[:,0,None].expand(8,K,24,24).clone();mask_replay[:,:,23,20]=logits[1]>0
        masks=torch.stack((mask_frozen,mask_replay,mask_full)).cpu().numpy()
        packed[:,:,:,index]=np.packbits(masks.reshape(3,8,K,576),axis=-1)
        if tau in (0,1,16,64,255,256,512,1023,1024):
          snapshots.append(self.full.cpu().numpy().copy());snapshot_times.append(tau)
        prev_center=center.clone();prev_full=self.full.clone()
        if tau%256==0:
          print(label,tau,'control_error',self.max_control_error,flush=True)
      assert torch.equal(self.theta,theta_before) and bool(torch.isfinite(center).all()) and bool(torch.isfinite(self.full).all())
      n=neighbors(self.full[:,0])[:,None]
      nf=local(self.model,self.frozen,self.frozenN);nr=local(self.model,self.replay,n)
      future,_=self.model.step(self.full.reshape(8*K,24,24,16),self.theta);future=future.reshape_as(self.full)
      endpoint_next=torch.stack((nf,nr,future[:,:,23,20])).cpu().numpy()
    np.savez_compressed(ROOT/(label+'.npz'),h=hh,logits=ll,central_step=steps,whole_grid_step_RMS=grid_step,
      central_to_original=absolute,whole_grid_to_original_RMS=grid_absolute,whole_grid_pair_L2=whole,
      packed_masks=packed,full_pair_L2_maps=distance_maps,full_snapshot_h=np.array(snapshots),full_snapshot_times=np.array(snapshot_times),
      control_neighbors=neighbor_series,condition_ids=np.array(self.ids),tau=np.arange(start,stop+1),endpoint_next=endpoint_next,
      endpoint_full_next=future.cpu().numpy(),endpoint_full_h=self.full.cpu().numpy())
    return steps[:,:,:,max(1,N-32):],grid_step[:,:,max(1,N-32):]

def main():
  assert not (ROOT/'RUN_STARTED.json').exists(),'One experiment; do not silently overwrite'
  clock=time.perf_counter();plan=json.loads((ROOT/'plan.json').read_text())
  for name,digest in plan['source_hashes'].items():
    assert sha(ROOT.parent/name)==digest
  assert sha(ROOT/'directions.npz')==sha(EARLY/'directions.npz') and sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  selection=json.loads((SOURCE/'selection.json').read_text())['runs']['R1'];assert selection['update']==2500 and selection['sha256']==EXPECTED
  late=np.load(LATE/'checkpoints/state_0010000.npz');h0=late['h'][:8].copy();target=late['target'];initial_logits=late['logits'][:8]
  assert ((initial_logits>0)==target).all() and target.sum()==20 and target[23,20]
  dirs=np.load(ROOT/'directions.npz');initial_D=np.repeat(h0[:,None,23,20],13,axis=1)
  for c in plan['conditions'][1:]:
    initial_D[:,c['condition']]+=np.float32(c['sign']*c['epsilon'])*dirs[c['family']].astype('float32')
  impulses=initial_D-initial_D[:,0,None]
  for c in plan['conditions'][1:]:
    assert np.max(abs(np.linalg.norm(impulses[:,c['condition']].astype('float64'),axis=-1)-c['epsilon']))<2e-6
  np.savez_compressed(ROOT/'initial_states.npz',h=h0,initial_D=initial_D,actual_impulses=impulses,target=target,initial_logits=initial_logits,organism_ids=np.arange(8),data_seeds=np.arange(310000,310008))
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
  fixed_analysis(h0)
  m32=load_model(torch.float32,'cuda');m64=load_model(torch.float64,'cuda')
  before32={k:v.clone() for k,v in m32.state_dict().items()};before64={k:v.clone() for k,v in m64.state_dict().items()}
  # Correct broadcasting is checked before any trajectory starts.
  with torch.inference_mode():
    for model,dtype in [(m32,torch.float32),(m64,torch.float64)]:
      check=local(model,torch.tensor(initial_D,device='cuda',dtype=dtype),neighbors(torch.tensor(h0,device='cuda',dtype=dtype))[:,None])
      assert check.shape==(8,13,16)
  write('RUN_STARTED.json',dict(plan_sha256=sha(ROOT/'plan.json'),code_sha256=sha(ROOT/'experiment.py'),cohort=8,conditions=12,max_horizon=1024))
  r32=Runner(m32,h0,initial_D,torch.float32)
  steps,grid_steps=r32.run(0,256,'primary_256',target,True)
  extended=[]
  for k in plan['extension_candidates']:
    unsettled=bool((steps[:,:,k]>1e-6).any() or (grid_steps[:,k]>1e-7).any())
    if unsettled:
      extended.append(k)
  write('extension_decision.json',dict(candidate_conditions=plan['extension_candidates'],extended_condition_ids=extended,
    rule=plan['extension'],all_conditions_settled_by256=[bool(not ((steps[:,:,k]>1e-6).any() or (grid_steps[:,k]>1e-7).any())) for k in range(1,13)]))
  if extended:
    r32.subset([0]+extended);r32.run(256,1024,'primary_1024',target,True)
  r64=Runner(m64,h0,initial_D,torch.float64);r64.run(0,256,'precision64_256',target,False)
  if extended:
    r64.subset([0]+extended);r64.run(256,1024,'precision64_1024',target,False)
  assert all(torch.equal(before32[k],v) for k,v in m32.state_dict().items()) and all(torch.equal(before64[k],v) for k,v in m64.state_dict().items())
  assert all(param.grad is None for model in (m32,m64) for param in model.parameters())
  for name,digest in plan['source_hashes'].items():
    assert sha(ROOT.parent/name)==digest
  assert r32.max_control_error<5e-5 and r32.first_error<2e-6 and r64.max_control_error<1e-10 and r64.first_error<1e-12
  write('audit.json',dict(passed=True,source_all8_masks_exact=True,initial_modes_identical=True,float64_initial_same_bytes_promoted=True,
    actual_impulses_shared_all_modes=True,no_center_reset=True,theta_bitwise_frozen=True,weights_bitwise_unchanged=True,all_parameter_gradients_none=True,
    replay_control_max_abs32=r32.max_control_error,replay_control_max_abs64=r64.max_control_error,
    first_step_modes_max_abs32=r32.first_error,first_step_modes_max_abs64=r64.first_error,device='physicalGPU1',torch=torch.__version__))
  write('run.json',dict(complete=True,cohort=8,primary_pulses=3*8*12,precision_validation_pulses=3*8*12,
    extended_condition_ids=extended,extended_pulses_per_precision=3*8*len(extended),base_horizon=256,max_horizon=1024 if extended else 256,
    plan_sha256=sha(ROOT/'plan.json'),experiment_sha256=sha(ROOT/'experiment.py'),elapsed_seconds=time.perf_counter()-clock,
    raw_hashes={path.name:sha(path) for path in ROOT.glob('*.npz')}))
  print('COMPLETE',time.perf_counter()-clock,flush=True)

if __name__=='__main__':
  try:
    main()
  except Exception as exc:
    write('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()))
    raise
