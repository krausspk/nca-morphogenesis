"""Exact16D local map with frozen8-neighbor patches; no re-clamping center."""
import time
import traceback
import numpy as np
import torch
from prepare import ROOT,OLD,SOURCE,sha,write,CHECKPOINT,BASIS,RAW
from model import SteerableNCA

def local_step(model,h,patch,theta):
  east,west=patch[...,1,2,:],patch[...,1,0,:]
  north,south=patch[...,0,1,:],patch[...,2,1,:]
  gx,gy=.5*(east-west),.5*(north-south)
  lap=.25*((east+west)+(north+south))-h
  c,s=theta.cos().unsqueeze(-1),theta.sin().unsqueeze(-1)
  perception=torch.cat((h,lap,c*gx+s*gy,c*gy-s*gx),dim=-1)
  delta=model.update(perception)
  return 4*((h+.2*delta[...,:16])/4).tanh()

def main():
  assert not (ROOT/'RUN_STARTED.json').exists(),'No repeat, including partial runs'
  start=time.perf_counter();plan=__import__('json').loads((ROOT/'plan.json').read_text())
  assert sha(SOURCE/'runs/R1/best.pt')==CHECKPOINT and sha(OLD/'pca_basis.npz')==BASIS and sha(OLD/'raw_full.npz')==RAW
  assert sha(ROOT/'directions.npz')==plan['directions_sha256'] and sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  selected=__import__('json').loads((SOURCE/'selection.json').read_text())['runs']['R1'];assert selected['update']==2500 and selected['sha256']==CHECKPOINT
  raw=np.load(OLD/'raw_full.npz');basis=np.load(OLD/'pca_basis.npz');dirs=np.load(ROOT/'directions.npz');ids=np.arange(24,32)
  assert raw['h'].shape==(32,49,24,24,16) and raw['logits'].shape==(32,49,24,24)
  target=raw['target_mask'];assert target.sum()==20 and not target[0,0] and target[23,0]
  exact=((raw['logits'][:,-1]>0)==target).reshape(32,-1).all(1);assert exact.all()
  source_audit=__import__('json').loads((OLD/'audit.json').read_text());source_sim=__import__('json').loads((OLD/'simulation.json').read_text())
  assert source_audit['variant']=='B' and source_audit['checkpoint_sha256']==CHECKPOINT and source_sim['theta_bitwise_frozen_all_steps']
  torch.set_num_threads(2)
  model=SteerableNCA('B');model.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True));model.requires_grad_(False);model.eval()
  before={k:v.clone() for k,v in model.state_dict().items()}
  w=before['readout.weight'].numpy().reshape(16);assert np.array_equal(w,basis['readout_w']) and float(before['readout.bias'][0])==float(basis['readout_b'])
  assert np.allclose(basis['eigenvectors'].T@basis['eigenvectors'],np.eye(16),atol=1e-12)
  for name in ('P','O2','OR'):
    assert abs(np.linalg.norm(dirs[name])-1)<1e-12
    assert abs(dirs[name]@w-np.linalg.norm(w))<2e-7 if name=='P' else abs(dirs[name]@w)/np.linalg.norm(w)<1e-6
  full=raw['h'][ids,48];rows=np.array([-p['v']%24 for p in plan['positions']]);cols=np.array([p['u']%24 for p in plan['positions']])
  patches=np.empty((8,12,3,3,16),dtype='float32')
  for j,p in enumerate(plan['positions']):
    assert bool(target[rows[j],cols[j]])==p['black_target']
    for dr in range(-1,2):
      for dc in range(-1,2):
        patches[:,j,dr+1,dc+1]=full[:,(rows[j]+dr)%24,(cols[j]+dc)%24]
  centers=patches[:,:,1,1].copy();patch=torch.from_numpy(patches.reshape(96,1,3,3,16));patch_before=patch.clone()
  theta=torch.zeros((96,13));theta_before=theta.clone()
  with torch.inference_mode():
    grid_next,angle_next=model.step(torch.from_numpy(full.copy()),torch.zeros((8,24,24)))
    assert not bool(angle_next.any())
    grid_centers=grid_next[:,rows,cols].numpy();first_local=local_step(model,torch.from_numpy(centers.reshape(96,1,16)),patch,torch.zeros((96,1))).reshape(8,12,16).numpy()
  error=float(np.max(abs(grid_centers-first_local)));assert error<2e-6
  audit=dict(passed=True,checkpoint_sha256=CHECKPOINT,basis_sha256=BASIS,raw_sha256=RAW,model_source_sha256=sha(ROOT/'model.py'),
    plan_sha256=sha(ROOT/'plan.json'),source_all32_exact48=True,source_test8_exact48=True,canonical_no_extra_shift=True,
    original_source_theta0_from_audit=True,theta_array_not_present_in_source=('theta' not in raw.files),
    positions_match_saved_mask=True,first_local_vs_full_step_max_abs=error,reference_full_step_count=8,
    north_reads_row_minus1=True,diagonal_neighbors_used=False,torch=torch.__version__,device='cpu',torch_threads=2)
  write('audit.json',audit);write('RUN_STARTED.json',dict(local_trajectories=1248,contexts=96,controls=96,max_tau=64,plan_sha256=sha(ROOT/'plan.json')))
  # Controls are stored once per context, then reused in all paired comparisons.
  h=torch.from_numpy(centers.reshape(96,1,16)).expand(-1,13,-1).clone()
  actual=np.zeros((96,13,16),dtype='float32')
  for cond in plan['conditions'][1:]:
    k=cond['condition'];h[:,k]+=cond['sign']*cond['epsilon']*torch.tensor(dirs[cond['family']],dtype=h.dtype)
    actual[:,k]=(h[:,k]-h[:,0]).numpy()
    assert np.max(abs(np.linalg.norm(actual[:,k],axis=-1)-cond['epsilon']))<2e-6
  states=np.empty((96,13,65,16),dtype='float32');logits=np.empty((96,13,65),dtype='float32')
  max_O=0.;max_P=0.
  with torch.inference_mode():
    for tau in range(65):
      if tau:
        h=local_step(model,h,patch,theta)
      assert torch.equal(patch,patch_before) and torch.equal(theta,theta_before) and bool(torch.isfinite(h).all())
      states[:,:,tau]=h.numpy();logits[:,:,tau]=model.logits(h).numpy()
    for cond in plan['conditions'][1:]:
      k=cond['condition'];delta=logits[:,k,0]-logits[:,0,0]
      if cond['family'] in ('O2','OR'):
        max_O=max(max_O,float(abs(delta).max()));assert abs(delta).max()<1e-5
      else:
        expected=cond['sign']*cond['epsilon']*np.linalg.norm(w.astype('float64'));max_P=max(max_P,float(abs(delta-expected).max()));assert abs(delta-expected).max()<1e-5
  jacobians=np.empty((96,2,16,16),dtype='float32');fn_values=np.empty((96,2,16),dtype='float32');preactivations=np.empty((96,2,64),dtype='float32')
  for n in range(96):
    one_patch=patch[n,0].detach().clone()
    for j,tau in enumerate((0,64)):
      center=torch.from_numpy(states[n,0,tau].copy()).requires_grad_(True)
      fn=lambda z:local_step(model,z,one_patch,torch.tensor(0.))
      jacobians[n,j]=torch.autograd.functional.jacobian(fn,center,create_graph=False).detach().numpy()
      with torch.no_grad():
        fn_values[n,j]=fn(center).numpy()
        east,west=one_patch[1,2],one_patch[1,0];north,south=one_patch[0,1],one_patch[2,1]
        perception=torch.cat((center,.25*((east+west)+(north+south))-center,.5*(east-west),.5*(north-south)))
        preactivations[n,j]=model.update[0](perception).numpy()
    if n%12==11:
      print('JACOBIANS',n+1,'of96 contexts',flush=True)
  assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items()) and all(p.grad is None for p in model.parameters())
  assert sha(SOURCE/'runs/R1/best.pt')==CHECKPOINT and sha(OLD/'raw_full.npz')==RAW and sha(OLD/'pca_basis.npz')==BASIS
  np.savez_compressed(ROOT/'local_trajectories.npz',h=states.reshape(8,12,13,65,16),logits=logits.reshape(8,12,13,65),
    frozen_patches=patches,initial_centers=centers,actual_impulses=actual.reshape(8,12,13,16),theta=np.zeros((8,12,13),dtype='float32'),
    full_grid_reference_centers=grid_centers,local_reference_centers=first_local,organism_ids=ids,taus=np.arange(65),
    Jacobians=jacobians.reshape(8,12,2,16,16),Jacobian_times=np.array([0,64]),Jacobian_fn_values=fn_values.reshape(8,12,2,16),
    Jacobian_hidden_preactivations=preactivations.reshape(8,12,2,64))
  write('run.json',dict(complete=True,local_contexts=96,controls=96,pulses=1152,total_local_trajectories=1248,max_tau=64,
    no_training=True,no_PCA_refit=True,frozen_neighbors_bitwise=True,theta_bitwise=True,weights_bitwise_unchanged=True,
    original_t48_not_reclamped=True,control_trajectory_computed_once_per_context=True,
    max_O_immediate_abs=max_O,max_P_immediate_error=max_P,raw_sha256=sha(ROOT/'local_trajectories.npz'),plan_sha256=sha(ROOT/'plan.json'),
    elapsed_seconds=time.perf_counter()-start,device='cpu',torch=torch.__version__))
  print('COMPLETE',time.perf_counter()-start,flush=True)

if __name__=='__main__':
  try:
    main()
  except Exception as exc:
    write('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()))
    raise
