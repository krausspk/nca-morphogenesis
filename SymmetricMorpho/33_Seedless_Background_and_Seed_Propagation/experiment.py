"""Original NCA, two matched branches, dense early fields and compact late data."""
import hashlib
import json
import time
import traceback
import numpy as np
import torch
from model import SteerableNCA,initial
from protocol import canonical_indices,prescribed
from targets import offsets
from prepare import ROOT,SOURCE,EXPECTED,sha,write

def model_for(dtype):
  m=SteerableNCA('B').to(dtype=dtype)
  m.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True));m.eval();m.requires_grad_(False)
  return m

def initialize(seeds):
  backgrounds=[];seeded=[];positions=[];records=[]
  for i,seed in enumerate(seeds):
    bg,a,pos=initial(1,'cpu','fixed',torch.Generator().manual_seed(seed),seeded=False)
    expected,a2,pos2=initial(1,'cpu','fixed',torch.Generator().manual_seed(seed),seeded=True)
    marker=bg.clone();row,col=divmod(int(pos[0]),24);marker[0,row,col,:4]+=2
    assert torch.equal(marker.view(torch.int32),expected.view(torch.int32)) and torch.equal(pos,pos2) and not bool(a.any()) and not bool(a2.any())
    backgrounds.append(bg);seeded.append(marker);positions.append(int(pos[0]))
    records.append(dict(organism=i,data_seed=seed,absolute_seed_position=int(pos[0]),
      background_absolute_sha256=hashlib.sha256(bg.numpy().tobytes()).hexdigest(),seeded_absolute_sha256=hashlib.sha256(marker.numpy().tobytes()).hexdigest()))
  absolute=torch.stack((torch.cat(backgrounds),torch.cat(seeded)))
  idx=torch.tensor(canonical_indices(positions,np.zeros(64,int))).repeat(2,1)
  canonical=absolute.reshape(128,576,16).gather(1,idx[...,None].expand(-1,-1,16)).reshape(2,64,24,24,16)
  delta=canonical[1]-canonical[0];support=torch.zeros_like(delta,dtype=torch.bool);support[:,0,0,:4]=True
  assert bool((delta[~support]==0).all()) and bool((delta[support]>1.999999).all()) and bool((delta[support]<2.000001).all())
  return canonical,absolute,idx,records

def main():
  assert not (ROOT/'RUN_STARTED.json').exists(),'Do not silently repeat an observation'
  clock=time.perf_counter();plan=json.loads((ROOT/'plan.json').read_text())
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  assert all(sha(SOURCE/name)==digest for name,digest in plan['source_hashes'].items())
  assert all(sha(ROOT/name)==sha(SOURCE/name) for name in ['model.py','protocol.py','targets.py'])
  selected=json.loads((SOURCE/'selection.json').read_text())['runs']['R1'];assert selected['update']==2500 and selected['sha256']==EXPECTED
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  model=model_for(torch.float32);model64=model_for(torch.float64);before={k:v.clone() for k,v in model.state_dict().items()}
  h0,absolute,idx,records=initialize(plan['data_seeds']);h=h0.reshape(128,24,24,16).clone();theta=torch.zeros((128,24,24));theta0=theta.clone()
  coords=offsets('cpu');target=prescribed(torch.zeros(64,dtype=torch.long),torch.zeros(64,dtype=torch.long),coords).bool()[0]
  assert target.sum()==20 and not target[0,0] and target[23,0]
  absolute_target=prescribed(torch.tensor([r['absolute_seed_position'] for r in records]),torch.zeros(64,dtype=torch.long),coords).bool()
  assert torch.equal(absolute_target.flatten(1).gather(1,idx[:64]),target.flatten()[None].expand(64,-1))
  with torch.inference_mode():
    first,_=model.step(h,theta);repeat,_=model.step(h,theta);absolute_first,_=model.step(absolute.reshape_as(h),theta)
    translated=absolute_first.reshape(128,576,16).gather(1,idx[...,None].expand(-1,-1,16)).reshape_as(first)
  assert torch.equal(first,repeat) and torch.equal(first,translated)
  for i in range(64):
    records[i]['background_canonical_sha256']=hashlib.sha256(h0[0,i].numpy().tobytes()).hexdigest()
  write('organisms.json',records)
  np.savez_compressed(ROOT/'initial_states.npz',h=h0.numpy(),target=target.numpy(),seed_positions=np.array([r['absolute_seed_position'] for r in records]),data_seeds=np.array(plan['data_seeds']))
  write('RUN_STARTED.json',dict(plan_sha256=sha(ROOT/'plan.json'),code_sha256=sha(ROOT/'experiment.py'),backgrounds=64,branches=2,max_time=10000,device='cpu',threads=2))
  (ROOT/'dense').mkdir();(ROOT/'checkpoints').mkdir()
  dense=np.empty((2,64,129,24,24,16),dtype='float32');dense_logits=np.empty((2,64,129,24,24),dtype='float32')
  masks=np.empty((10001,2,64,72),dtype='uint8');black=np.empty((10001,2,64),dtype='int16');target_errors=np.empty((10001,64),dtype='int16')
  thresholds=torch.tensor(plan['hidden_thresholds'],dtype=torch.float64)[:,None,None,None]
  logit_thresholds=torch.tensor(plan['logit_thresholds'],dtype=torch.float64)[:,None,None,None]
  arrival=torch.full((3,64,24,24),-1,dtype=torch.int32);logit_arrival=arrival.clone();nonzero=torch.full((64,24,24),-1,dtype=torch.int32);binary_arrival=nonzero.clone()
  w=model.readout.weight[0].double();w2=w.square().sum();r,c=np.indices((24,24));distance=np.minimum(r,24-r)+np.minimum(c,24-c)
  cone=[];samples=[];radials=[];rays=[];ray_logit=[];first_vectors=None;readout_error=0.;prior_checkpoint=None;checkpoint_drifts=[]
  sample_times=set(plan['summary_times']);snapshot_times=set(plan['snapshot_times']);spatial_masks=[distance==k for k in range(25)]
  mu0=h0.double().reshape(2,64,576,16).mean(2)
  with torch.inference_mode():
    for t in range(10001):
      previous=h
      if t:
        h,theta=model.step(h,theta)
      state=h.reshape(2,64,24,24,16);logits=model.logits(h).reshape(2,64,24,24);binary=logits>0
      masks[t]=np.packbits(binary.numpy().reshape(2,64,576),axis=-1);black[t]=binary.sum((2,3)).numpy();target_errors[t]=((binary[1]!=target).sum((1,2))).numpy()
      delta=state[1].double()-state[0].double();D=delta.norm(dim=-1);dl=(delta*w).sum(-1)
      readout_error=max(readout_error,float(abs(dl-(logits[1].double()-logits[0].double())).max()))
      arrival=torch.where((arrival<0)&(D[None]>=thresholds),t,arrival)
      logit_arrival=torch.where((logit_arrival<0)&(abs(dl)[None]>=logit_thresholds),t,logit_arrival)
      nonzero=torch.where((nonzero<0)&(delta!=0).any(-1),t,nonzero)
      binary_arrival=torch.where((binary_arrival<0)&(binary[1]!=binary[0]),t,binary_arrival)
      if t<24:
        outside=distance>t
        cone.append(dict(t=t,outside_cells=int(outside.sum()),max_hidden_abs=float(abs(delta[:,outside]).max()),
          max_logit_abs=float(abs(dl[:,outside]).max()),nonzero_components=int((delta[:,outside]!=0).sum())))
      if t<=128:
        dense[:,:,t]=state.numpy();dense_logits[:,:,t]=logits.numpy()
      if t==1:
        first_vectors=torch.stack([delta[:,0,1],delta[:,0,23],delta[:,23,0],delta[:,1,0]],dim=1).numpy()
      if t in sample_times:
        y=state.double();mu=y.mean((2,3));centered=y-mu[:,:,None,None];variance=centered.square().mean((2,3));V=variance.mean(-1)
        step=(h.double()-previous.double()).reshape(2,64,24,24,16);cellstep=step.norm(dim=-1)
        cov=torch.stack([(centered*centered.roll(-1,3)).mean((2,3,4)),(centered*centered.roll(1,2)).mean((2,3,4))],dim=-1)
        corr=torch.where(V[...,None]>=1e-12,cov/V[...,None],float('nan'))
        whiteq=torch.quantile(-logits.double().flatten(2),torch.tensor([0,.05,.5,.95,1],dtype=torch.float64),dim=-1).permute(1,2,0)
        energy=delta.square().sum((1,2,3));parallel=dl.square().sum((1,2))/w2
        orth=torch.where(energy>1e-20,1-parallel/energy,float('nan'));assert bool(((orth>=-1e-12)&(orth<=1+1e-12)).all())
        template_contrast=dl[:,target].mean(1)-dl[:,~target].mean(1)
        dc=D-D.mean((1,2))[:,None,None];tc=target.double()-target.double().mean()
        template_corr=(dc*tc).mean((1,2))/(dc.square().mean((1,2))*tc.square().mean()).sqrt()
        samples.append(dict(t=t,mu=mu.numpy(),channel_variance=variance.numpy(),variance=V.numpy(),step_mean_L2=cellstep.mean((2,3)).numpy(),
          step_max_L2=cellstep.amax((2,3)).numpy(),step_component_RMS=step.square().mean((2,3,4)).sqrt().numpy(),
          drift0_component_RMS=(y-h0.double()).square().mean((2,3,4)).sqrt().numpy(),mean_vector_drift0=(mu-mu0).norm(dim=-1).numpy(),
          white_margin_quantiles=whiteq.numpy(),neighbor_covariance=cov.numpy(),neighbor_correlation=corr.numpy(),
          paired_whole_L2=energy.sqrt().numpy(),paired_component_RMS=(energy/(576*16)).sqrt().numpy(),orthogonal_energy_fraction=orth.numpy(),
          hidden_cell_counts=(D[None]>=thresholds).sum((2,3)).numpy().T,logit_cell_counts=(abs(dl)[None]>=logit_thresholds).sum((2,3)).numpy().T,
          binary_mismatch_count=(binary[1]!=binary[0]).sum((1,2)).numpy(),template_logit_contrast=template_contrast.numpy(),hidden_template_correlation=template_corr.numpy()))
        dn=D.numpy();ln=dl.numpy();rad=np.empty((64,25,3))
        for j,mask in enumerate(spatial_masks):
          values=dn[:,mask];rad[:,j,0]=values.mean(1);rad[:,j,1]=np.median(values,axis=1);rad[:,j,2]=np.quantile(values,.9,axis=1)
        radials.append(rad)
        rays.append(np.stack([dn[:,0,1:12],dn[:,0,23:12:-1],dn[:,23:12:-1,0],dn[:,1:12,0]],axis=1))
        ray_logit.append(np.stack([ln[:,0,1:12],ln[:,0,23:12:-1],ln[:,23:12:-1,0],ln[:,1:12,0]],axis=1))
      if t in snapshot_times:
        assert torch.equal(theta,theta0) and bool(torch.isfinite(h).all())
        np.savez_compressed(ROOT/'checkpoints'/f'state_{t:05d}.npz',h=state.numpy(),logits=logits.numpy(),t=t)
        if prior_checkpoint is not None:
          pt,ph=prior_checkpoint;increment=(y if t in sample_times else state.double())-ph
          checkpoint_drifts.append(dict(t=t,previous=pt,component_RMS=increment.square().mean((2,3,4)).sqrt().numpy().tolist()))
        prior_checkpoint=(t,state.double().clone())
      if t%1000==0:
        write('progress.json',dict(t=t,elapsed_seconds=time.perf_counter()-clock,NO_SEED_black=int(black[t,0].sum()),SEED_target_error_max=int(target_errors[t].max())))
        print('PROGRESS',t,round(time.perf_counter()-clock,2),flush=True)
  assert all(item['max_hidden_abs']==0 and item['max_logit_abs']==0 for item in cone),'Unexpected outside-cone influence: inspect before scientific interpretation'
  assert readout_error<1e-5
  for i in range(64):
    np.savez_compressed(ROOT/'dense'/f'organism_{i:02d}.npz',h=dense[:,i],logits=dense_logits[:,i],t=np.arange(129),organism=i)
  del dense,dense_logits
  np.savez_compressed(ROOT/'visibility.npz',packed_masks=masks,black_counts=black,seeded_target_errors=target_errors,t=np.arange(10001))
  np.savez_compressed(ROOT/'arrivals.npz',hidden=arrival.numpy(),logit=logit_arrival.numpy(),exact_hidden=nonzero.numpy(),binary=binary_arrival.numpy(),
    distance=distance,hidden_thresholds=np.array(plan['hidden_thresholds']),logit_thresholds=np.array(plan['logit_thresholds']))
  np.savez_compressed(ROOT/'summaries.npz',**{key:np.array([sample[key] for sample in samples]) for key in samples[0]},
    radial_D=np.array(radials),ray_D=np.array(rays),ray_delta_logit=np.array(ray_logit),first_neighbor_vectors=first_vectors)
  write('causal_cone.json',cone);write('checkpoint_drifts.json',checkpoint_drifts)
  # Selected precision reconstructions start at identical saved initial states.
  precise=np.empty((2,4,129,24,24,16),dtype='float64');precise_logits=np.empty((2,4,129,24,24),dtype='float64')
  hp=h0[:,:4].reshape(8,24,24,16).double();ap=torch.zeros((8,24,24),dtype=torch.float64)
  with torch.inference_mode():
    for t in range(129):
      if t:
        hp,ap=model64.step(hp,ap)
      precise[:,:,t]=hp.reshape(2,4,24,24,16).numpy();precise_logits[:,:,t]=model64.logits(hp).reshape(2,4,24,24).numpy()
    late_state=h.clone();next32,_=model.step(late_state,theta);next64,_=model64.step(late_state.double(),theta.double())
  np.savez_compressed(ROOT/'precision64_dense.npz',h=precise,logits=precise_logits,t=np.arange(129),organism_ids=np.arange(4))
  np.savez_compressed(ROOT/'late_precision.npz',h=late_state.reshape(2,64,24,24,16).numpy(),next32=next32.reshape(2,64,24,24,16).numpy(),next64=next64.reshape(2,64,24,24,16).numpy())
  homogeneous=[];late_variance=samples[-1]['variance'][0];late_step=samples[-1]['step_component_RMS'][0]
  if np.all(late_variance<1e-12) and np.all(late_step<1e-7):
    for i in range(64):
      x=torch.tensor(samples[-1]['mu'][0,i],dtype=torch.float64,requires_grad=True)
      def uniform(v):
        delta=model64.update(torch.cat((v,torch.zeros_like(v),torch.zeros_like(v),torch.zeros_like(v))))
        return 4*((v+.2*delta[:16])/4).tanh()
      J=torch.autograd.functional.jacobian(uniform,x).detach().numpy();res=float((uniform(x)-x).detach().norm())
      homogeneous.append(dict(organism=i,uniform_mode_residual64=res,uniform_mode_rho=float(abs(np.linalg.eigvals(J)).max())))
    write('homogeneous_probe.json',dict(applicable=True,scope='Uniform16D mode only, not spatial stability',records=homogeneous))
  else:
    write('homogeneous_probe.json',dict(applicable=False,reason='Late variance/step prerequisites not satisfied; no homogeneous-state probe'))
  assert torch.equal(theta,theta0) and all(torch.equal(before[k],v) for k,v in model.state_dict().items()) and all(p.grad is None for p in model.parameters())
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  write('audit.json',dict(passed=True,original_initial_semantics_verified=True,matched_backgrounds=True,only4_marker_components_differ=True,
    original_seeded_initial_bitwise=True,translation_first_step_bitwise=True,repeat_first_step_bitwise=True,source_target20_black556_white=True,
    theta_bitwise_frozen=True,weights_bitwise_unchanged=True,no_stochastic_masks=True,all_outside_cone_exact_zero=True,
    linear_readout_identity_max_abs=readout_error,device='cpu',torch_threads=2,torch=torch.__version__,numpy=np.__version__))
  write('run.json',dict(complete=True,backgrounds=64,branches=2,dense_horizon=128,both_horizons=10000,device='cpu',threads=2,
    elapsed_seconds=time.perf_counter()-clock,plan_sha256=sha(ROOT/'plan.json'),code_sha256=sha(ROOT/'experiment.py'),checkpoint_sha256=EXPECTED,
    raw_hashes={str(path.relative_to(ROOT)).replace('\\','/'):sha(path) for path in ROOT.rglob('*.npz')}))
  print('COMPLETE',time.perf_counter()-clock,flush=True)

if __name__=='__main__':
  try:
    main()
  except Exception as exc:
    write('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()))
    raise
