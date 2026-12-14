"""Independent checks of pairing, causal support, readout and archived trajectories."""
import argparse
import hashlib
import json
import numpy as np
import torch
from prepare import ROOT,SOURCE,EXPECTED,sha,write

def main(read_only=False,rerun=False):
  plan=json.loads((ROOT/'plan.json').read_text());run=json.loads((ROOT/'run.json').read_text());assert run['complete']
  assert sha(ROOT/'plan.json')==run['plan_sha256'] and sha(ROOT/'experiment.py')==run['code_sha256'] and sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  for name,digest in plan['source_hashes'].items():
    assert sha(SOURCE/name)==digest
  assert all(sha(ROOT/name)==sha(SOURCE/name) for name in ['model.py','protocol.py','targets.py'])
  for name,digest in run['raw_hashes'].items():
    assert sha(ROOT/name)==digest
  init=np.load(ROOT/'initial_states.npz');h0=init['h'];target=init['target'];delta=h0[1]-h0[0];allowed=np.zeros_like(delta,dtype=bool);allowed[:,0,0,:4]=True
  assert np.array_equal(h0[0][~allowed],h0[1][~allowed]) and np.max(abs(delta[allowed]-2))<1e-6
  assert target.sum()==20 and not target[0,0] and target[23,0] and init['data_seeds'].tolist()==list(range(330000,330064))
  weights=torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True);w=weights['readout.weight'].numpy().reshape(16).astype('float64');b=float(weights['readout.bias'][0])
  def cached(name):
    z=np.load(ROOT/name);return {k:z[k] for k in z.files}
  arr=cached('arrivals.npz');s=cached('summaries.npz');vis=cached('visibility.npz');distance=arr['distance'];maps=cached('influence_maps.npz')
  r,c=np.indices((24,24));assert np.array_equal(distance,np.minimum(r,24-r)+np.minimum(c,24-c))
  max_readout_error=0.;outside_max=0.;outside_actual_logit=0.;early64=[]
  for i in range(64):
    dense=np.load(ROOT/'dense'/f'organism_{i:02d}.npz');h=dense['h'];ll=dense['logits'];assert h.shape==(2,129,24,24,16)
    assert np.array_equal(h[:,0],h0[:,i]) and np.isfinite(h).all()
    dh=h[1].astype('float64')-h[0].astype('float64');D=np.linalg.norm(dh,axis=-1);dl=dh@w
    max_readout_error=max(max_readout_error,float(abs(h.astype('float64')@w+b-ll).max()),float(abs(dl-(ll[1].astype('float64')-ll[0].astype('float64'))).max()))
    for t in range(24):
      outside_max=max(outside_max,float(abs(dh[t,distance>t]).max()));assert not dh[t,distance>t].any()
      outside_actual_logit=max(outside_actual_logit,float(abs(ll[1,t,distance>t].astype('float64')-ll[0,t,distance>t].astype('float64')).max()))
    for key,values,thresholds in [('hidden',D,plan['hidden_thresholds']),('logit',abs(dl),plan['logit_thresholds'])]:
      for q,eta in enumerate(thresholds):
        hit=values>=eta;first=np.where(hit.any(0),hit.argmax(0),-1);record=arr[key][q,i]
        assert np.array_equal(first>=0,(record>=0)&(record<=128))
        assert np.array_equal(first[first>=0],record[first>=0])
    assert np.allclose(D,maps['dense_D'][i],atol=1e-6,rtol=1e-6) and np.allclose(dl,maps['dense_delta_logit'][i],atol=1e-6,rtol=1e-6)
    mask=np.unpackbits(vis['packed_masks'][:129,:,i],axis=-1).reshape(129,2,24,24).transpose(1,0,2,3)
    assert np.array_equal(mask,ll>0)
    if i<4:
      early64.append(h)
  assert outside_max==0 and outside_actual_logit==0 and max_readout_error<1e-5
  for key in ['hidden','logit','exact_hidden','binary']:
    values=arr[key];d=distance[None,None] if values.ndim==4 else distance[None]
    assert ((values<0)|(values>=d)).all()
  for time in plan['snapshot_times']:
    z=np.load(ROOT/'checkpoints'/f'state_{time:05d}.npz');h=z['h'];ll=z['logits']
    mask=np.unpackbits(vis['packed_masks'][time],axis=-1).reshape(2,64,24,24)
    assert np.array_equal(mask,ll>0) and np.array_equal(mask.sum((2,3)),vis['black_counts'][time])
    assert np.array_equal(((mask[1]!=target).sum((1,2))),vis['seeded_target_errors'][time])
    dh=h[1].astype('float64')-h[0].astype('float64');D=np.linalg.norm(dh,axis=-1);dl=dh@w
    for key,values,thresholds in [('hidden',D,plan['hidden_thresholds']),('logit',abs(dl),plan['logit_thresholds'])]:
      for q,eta in enumerate(thresholds):
        record=arr[key][q];assert ((values<eta)|((record>=0)&(record<=time))).all()
    index=int(np.flatnonzero(s['t']==time)[0]);mu=h.astype('float64').mean((2,3));variance=((h.astype('float64')-mu[:,:,None,None])**2).mean((2,3,4))
    assert np.allclose(mu,s['mu'][index],atol=1e-12,rtol=1e-12) and np.allclose(variance,s['variance'][index],atol=1e-12,rtol=1e-12)
    energy=(dh**2).sum((1,2,3));orth=1-(dl**2).sum((1,2))/(np.sum(w**2)*energy)
    assert np.allclose(orth,s['orthogonal_energy_fraction'][index],atol=1e-12,rtol=1e-12)
  packed=vis['packed_masks'];assert packed.shape==(10001,2,64,72)
  for i in range(64):
    bits=np.unpackbits(packed[:,:,i],axis=-1).reshape(10001,2,24,24)
    assert np.array_equal(bits.sum((2,3)),vis['black_counts'][:,:,i])
    assert np.array_equal((bits[:,1]!=target).sum((1,2)),vis['seeded_target_errors'][:,i])
  W1,b1=weights['update.0.weight'].numpy().astype('float64'),weights['update.0.bias'].numpy().astype('float64')
  W2,b2=weights['update.2.weight'].numpy().astype('float64'),weights['update.2.bias'].numpy().astype('float64')
  def fn(x):
    e,ww=np.roll(x,-1,-2),np.roll(x,1,-2);n,south=np.roll(x,1,-3),np.roll(x,-1,-3)
    p=np.concatenate([x,.25*((e+ww)+(n+south))-x,.5*(e-ww),.5*(n-south)],axis=-1)
    d=np.maximum(p@W1.T+b1,0)@W2.T+b2;return 4*np.tanh((x+.2*d[...,:16])/4)
  precise=np.load(ROOT/'precision64_dense.npz');ph=precise['h'];pl=precise['logits'];assert np.array_equal(ph[:,:,0],h0[:,:4].astype('float64'))
  precision_rows=[];outside64=0.;precision_rule_error=0.;precision_h_difference=0.
  for i in range(4):
    dh64=ph[1,i]-ph[0,i];D64=np.linalg.norm(dh64,axis=-1);dl64=dh64@w
    dh32=early64[i][1].astype('float64')-early64[i][0].astype('float64');D32=np.linalg.norm(dh32,axis=-1);dl32=dh32@w
    precision_h_difference=max(precision_h_difference,float(abs(ph[:,i]-early64[i].astype('float64')).max()))
    assert np.max(abs(ph[:,i]@w+b-pl[:,i]))<1e-11
    for time in range(24):
      outside64=max(outside64,float(abs(dh64[time,distance>time]).max()))
    for key,values32,values64,thresholds in [('hidden',D32,D64,plan['hidden_thresholds']),('logit',abs(dl32),abs(dl64),plan['logit_thresholds'])]:
      for eta in thresholds:
        h32=values32>=eta;h64=values64>=eta;a32=np.where(h32.any(0),h32.argmax(0),-1);a64=np.where(h64.any(0),h64.argmax(0),-1);both=(a32>=0)&(a64>=0)
        precision_rows.append(dict(organism=i,family=key,threshold=eta,arrival_different_count=int((a32!=a64).sum()),
          reached32=int((a32>=0).sum()),reached64=int((a64>=0).sum()),max_time_difference_if_both=int(abs(a32[both]-a64[both]).max()) if both.any() else -1))
  for time in [0,1,7,63,127]:
    error=float(abs(fn(ph[:,:,time].reshape(8,24,24,16))-ph[:,:,time+1].reshape(8,24,24,16)).max());precision_rule_error=max(precision_rule_error,error)
  assert outside64==0 and precision_rule_error<1e-11
  if not read_only:
    import csv
    with (ROOT/'precision64_arrival_checks.tsv').open('w',encoding='utf-8',newline='') as stream:
      out=csv.DictWriter(stream,fieldnames=list(precision_rows[0]),delimiter='\t');out.writeheader();out.writerows(precision_rows)
  late=np.load(ROOT/'late_precision.npz');error64=error32=0.
  for branch in range(2):
    for begin in range(0,64,8):
      expected=fn(late['h'][branch,begin:begin+8].astype('float64'))
      error64=max(error64,float(abs(expected-late['next64'][branch,begin:begin+8]).max()))
      error32=max(error32,float(abs(expected-late['next32'][branch,begin:begin+8]).max()))
  assert error64<1e-11 and error32<5e-6
  probe=json.loads((ROOT/'homogeneous_probe.json').read_text())
  if probe['applicable']:
    for rec in probe['records']:
      x=s['mu'][-1,0,rec['organism']];per=np.r_[x,np.zeros(48)];pre=W1@per+b1;delta=np.maximum(pre,0)@W2.T+b2;y=4*np.tanh((x+.2*delta[:16])/4)
      J=(1-(y/4)**2)[:,None]*(np.eye(16)+.2*(W2[:16]@((pre>0)[:,None]*W1[:,:16])))
      assert abs(abs(np.linalg.eigvals(J)).max()-rec['uniform_mode_rho'])<1e-10
  rerun_pass='not_requested'
  if rerun:
    from model import SteerableNCA,initial
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);m=SteerableNCA('B');m.load_state_dict(weights);m.eval();m.requires_grad_(False)
    backgrounds=[];seeded=[]
    for i,seed in enumerate(plan['data_seeds']):
      bg,_,pos=initial(1,'cpu','fixed',torch.Generator().manual_seed(seed),seeded=False)
      seedstate,_,pos2=initial(1,'cpu','fixed',torch.Generator().manual_seed(seed),seeded=True);assert torch.equal(pos,pos2)
      row,col=divmod(int(pos[0]),24);backgrounds.append(bg.roll((-row,-col),(1,2)));seeded.append(seedstate.roll((-row,-col),(1,2)))
    regenerated=torch.stack((torch.cat(backgrounds),torch.cat(seeded)));assert torch.equal(regenerated.view(torch.int32),torch.tensor(h0).view(torch.int32))
    current=regenerated.reshape(128,24,24,16);theta=torch.zeros((128,24,24))
    with torch.inference_mode():
      for time in range(129):
        if time:
          current,theta=m.step(current,theta)
        shaped=current.reshape(2,64,24,24,16).numpy()
        for i in range(4):
          assert np.array_equal(shaped[:,i].view('int32'),early64[i][:,time].view('int32'))
    rerun_pass='64 initial pairs bitwise,4 representative dense0..128 trajectories bitwise in original128-batch'
  result=dict(passed=True,verification_code_sha256=sha(ROOT/'verify.py'),all_initial_pairs_exact=True,all64_early_causal_cones_exact_zero=True,
    early_threshold_arrivals_exact=True,late_arrivals_checkpoint_consistent=True,all_visibility_masks_checked=True,
    readout_identity_max_abs=max_readout_error,late_map_numpy_error32=error32,late_map_numpy_error64=error64,
    homogeneous_uniform_mode_scope_checked=True,orthogonal_projection_and_radial_inputs_checked=True,
    independent_original_model_rerun=rerun_pass,primary_rollouts_not_repeated_except_preregistered_QC=True)
  result.update(float64_early_outside_cone_max_abs=outside64,float64_early_numpy_step_error=precision_rule_error,
    float32_float64_dense_h_max_abs=precision_h_difference,precision_arrival_cases=precision_rows,actual_float32_logits_outside_cone_max_abs=outside_actual_logit)
  if not read_only:
    write('verification.json',result)
  print(json.dumps(result,indent=2))

if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('--read-only',action='store_true');p.add_argument('--rerun',action='store_true');main(**vars(p.parse_args()))
