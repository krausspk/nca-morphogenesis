# -*- coding: utf-8 -*-
"""Root verification, exact Fourier reduction and full sparse F stability analysis."""
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import numpy as np
import scipy
from scipy import sparse,optimize
import torch
from common import ROOT,PREV,SOURCE,EXPECTED,OFFSETS,sha,write,model_for,G,uniform,weights,numpy_G,preactivation,local_blocks,sparse_jacobian,residual


def margins(pre):
  idx=np.unravel_index(np.argmin(abs(pre)),pre.shape)
  return dict(min_abs=float(abs(pre).min()),quantile_probabilities=[0,.001,.01,.1,.5,.9,1],
    absolute_quantiles=np.quantile(abs(pre),[0,.001,.01,.1,.5,.9,1]).tolist(),closest_index=list(map(int,idx)),
    closest_value=float(pre[idx]),exact_zeros=int((pre==0).sum()),ambiguous_le1e12=int((abs(pre)<=1e-12).sum()))


def jvp(m,h,v):
  return torch.func.jvp(lambda x:G(m,x),(torch.from_numpy(h[None]),),(torch.from_numpy(v[None]),))[1][0].detach().numpy()


def validate_matrix(m,h,J,w,seed):
  rng=np.random.default_rng(seed);checks=[]
  probes=[('random',rng.normal(size=h.shape)),('localized',np.eye(1,9216,16*123+7).reshape(h.shape))]
  for name,v in probes:
    v/=np.sqrt(np.mean(v*v));sparse_action=(J@v.ravel()).reshape(h.shape);ad=jvp(m,h,v)
    rel=float(np.linalg.norm(sparse_action-ad)/np.linalg.norm(ad));assert rel<1e-12
    for eps in [1e-3,1e-5,1e-7,1e-9]:
      with torch.inference_mode():
        plus=G(m,torch.from_numpy((h+eps*v)[None]))[0].numpy();minus=G(m,torch.from_numpy((h-eps*v)[None]))[0].numpy()
      fd=(plus-minus)/(2*eps);changes=int(((preactivation(h+eps*v,w)>0)!=(preactivation(h-eps*v,w)>0)).sum())
      checks.append(dict(direction=name,eps=eps,JVP_relative=rel,FD_relative=float(np.linalg.norm(fd-sparse_action)/np.linalg.norm(sparse_action)),activation_differences=changes))
    x=torch.from_numpy(h[None]).requires_grad_(True);cot=torch.from_numpy(v[None])
    vjp=torch.autograd.grad((G(m,x)*cot).sum(),x)[0][0].numpy();trans=(J.T@v.ravel()).reshape(h.shape)
    assert np.linalg.norm(vjp-trans)/np.linalg.norm(trans)<1e-12
  return checks


def run_worker(rootname,kind,config=None):
  prefix=ROOT/f'{rootname}_{kind}';command=[sys.executable,str(ROOT/'eigen_worker.py'),str(ROOT/f'{rootname}_jacobian.npz'),str(prefix)]
  env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
  if kind=='dense':
    command+=['--dense'];budget=600
  else:
    command+=['--k',str(config['k']),'--ncv',str(config['ncv']),'--seed',str(config['seed'])];budget=300
  with (ROOT/f'{rootname}_{kind}.log').open('w') as f:
    process=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,env=env)
    if kind=='dense':
      return process,time.monotonic()
    try:
      code=process.wait(timeout=budget)
      if code!=0:
        write(f'{rootname}_{kind}_failure.json',dict(exit_code=code))
    except subprocess.TimeoutExpired:
      process.terminate();process.wait();write(f'{rootname}_{kind}_failure.json',dict(timeout_seconds=budget))
  return None


def main():
  assert not (ROOT/'SPECTRAL_STARTED.json').exists()
  plan=json.loads((ROOT/'plan.json').read_text());assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  for name,digest in plan['sources'].items():
    assert sha(PREV/name)==digest
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True);m=model_for();w=weights(m)
  write('SPECTRAL_STARTED.json',dict(code_sha256=sha(ROOT/'spectral.py'),plan_sha256=sha(ROOT/'plan.json'),start_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
  write('environment.json',dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,
    host=platform.node(),machine=platform.machine(),main_threads=2,eigen_threads=4,dtype='torch.float64 / numpy.float64; complex128 for eigenpairs'))
  # Actual dtype hooks check parameters and every Linear/ReLU intermediate.
  dtype_checks=[];hooks=[]
  for module in m.modules():
    if isinstance(module,(torch.nn.Linear,torch.nn.ReLU)):
      hooks.append(module.register_forward_hook(lambda mod,inp,out:dtype_checks.append(bool(inp[0].dtype==torch.float64 and out.dtype==torch.float64))))
  start=torch.from_numpy(np.load(PREV/'reference.npz')['root']).clone();x=start.clone();history=[]
  for iteration in range(31):
    f=uniform(m,x)-x;history.append(float(f.norm()))
    if history[-1]<1e-13:
      break
    jac=torch.autograd.functional.jacobian(lambda z:uniform(m,z)-z,x);step=torch.linalg.lstsq(jac,-f).solution
    accepted=False
    for j in range(24):
      candidate=x+(.5**j)*step
      if float((uniform(m,candidate)-candidate).norm())<history[-1]:
        x=candidate.detach();accepted=True;break
    if not accepted:
      break
  W=x.detach().numpy()[None,None].repeat(24,0).repeat(24,1)
  starts=np.load(PREV/'reconstruction64.npz')['h_10000'][1];candidates=[];root_records=[]
  with torch.inference_mode():
    for i,h in enumerate(starts):
      candidate=h.copy();out=G(m,torch.from_numpy(candidate[None]))[0].numpy();res=residual(candidate,out);method='accepted original roundoff-level candidate'
      if res['component_RMS']>1e-12 or res['infinity']>1e-10:
        method='further original iteration up to20000'
        for t in range(20000):
          candidate=out;out=G(m,torch.from_numpy(candidate[None]))[0].numpy();res=residual(candidate,out)
          if res['component_RMS']<=1e-12 and res['infinity']<=1e-10:
            break
        if res['component_RMS']>1e-12 or res['infinity']>1e-10:
          result=optimize.root(lambda z:(numpy_G(z.reshape(24,24,16),w)-z.reshape(24,24,16)).ravel(),candidate.ravel(),method='krylov',options={'maxiter':50,'fatol':1e-11})
          candidate=result.x.reshape(24,24,16);out=G(m,torch.from_numpy(candidate[None]))[0].numpy();res=residual(candidate,out);method+='; Newton-Krylov'
      logits=candidate@w['readout.weight'][0]+w['readout.bias'][0];target=np.load(PREV/'reference.npz')['target']
      rec=dict(id=i,residual=res,method=method,correction=residual(h,candidate),mask_errors=int(((logits>0)!=target).sum()),
        min_correct_margin=float(np.where(target,logits,-logits).min()),accepted=res['component_RMS']<=1e-12 and res['infinity']<=1e-10)
      candidates.append(candidate);root_records.append(rec)
    Wout=G(m,torch.from_numpy(W[None]))[0].numpy()
  assert all(dtype_checks);[hook.remove() for hook in hooks]
  candidates=np.stack(candidates);reps=[];labels=[]
  for i,h in enumerate(candidates):
    found=None
    for j in reps:
      d=residual(h,candidates[j])
      if d['component_RMS']<=1e-12 and d['infinity']<=1e-10:
        found=j;break
    if found is None:
      reps.append(i);found=i
    labels.append(found)
  pair_diff=candidates[:,None]-candidates[None,:]
  np.savez_compressed(ROOT/'roots.npz',W=W,F=candidates,F_starts=starts,uniform_start=start.numpy(),uniform_root=x.numpy(),representative_ids=reps,
    cluster_representative=labels,pair_L2=np.sqrt((pair_diff**2).sum((2,3,4))),pair_RMS=np.sqrt((pair_diff**2).mean((2,3,4))),
    pair_infinity=abs(pair_diff).max((2,3,4)),pair_max_cell_L2=np.linalg.norm(pair_diff,axis=-1).max((2,3)))
  equivalence=[];rng=np.random.default_rng(350100)
  for name,h in [('W',W),('F',candidates[0]),('Gaussian',rng.normal(size=W.shape)),('background',rng.normal(0,.05,size=W.shape)),('nearW',W+rng.normal(0,.1,size=W.shape))]:
    with torch.inference_mode():
      original=G(m,torch.from_numpy(h[None]))[0].numpy()
    error=float(abs(original-numpy_G(h,w)).max());assert error<1e-12
    equivalence.append(dict(state=name,max_abs=error))
  write('roots.json',dict(W_residual=residual(W,Wout),W_uniform_residual=residual(x.numpy(),uniform(m,x).detach().numpy()),
    W_correction_from_Task34=residual(start.numpy(),x.numpy()),W_margin=float(-(W@w['readout.weight'][0]+w['readout.bias'][0]).min()),
    uniform_history=history,F=root_records,representative_ids=reps,cluster_representatives=labels,
    independent_equivalence=equivalence,actual_float64_hooks=len(dtype_checks),all_dtypes_float64=True))
  print('roots accepted; F representatives',reps,flush=True)
  BW,pW=local_blocks(W,w);np.savez_compressed(ROOT/'W_blocks.npz',blocks=BW,preactivation=pW)
  JW=sparse_jacobian(BW);sparse.save_npz(ROOT/'W_jacobian.npz',JW)
  derivative_checks={'W':validate_matrix(m,W,JW,w,350100)}
  # Translation invariance is exact, not inferred from a single site.
  assert np.array_equal(BW,np.broadcast_to(BW[0,0],BW.shape))
  symbols=np.empty((24,24,16,16),complex);vals=np.empty((24,24,16),complex);vecs=np.empty_like(symbols);eigen_res=0.
  for ny,nx in np.ndindex(24,24):
    kx,ky=2*np.pi*np.array([nx,ny])/24
    factors=np.exp(1j*np.array([0,kx,-kx,ky,-ky]));symbol=np.einsum('a,aij->ij',factors,BW[0,0]);symbols[ny,nx]=symbol
    val,vec=np.linalg.eig(symbol);order=np.argsort(abs(val))[::-1];vals[ny,nx]=val[order];vecs[ny,nx]=vec[:,order]
    eigen_res=max(eigen_res,float(np.linalg.norm(symbol@vec-vec*val,axis=0).max()))
  uniform_jac=torch.autograd.functional.jacobian(lambda z:uniform(m,z),x).detach().numpy()
  assert np.allclose(symbols[0,0],uniform_jac,atol=2e-14,rtol=0)
  conjugate=max(float(abs(symbols[y,k]-symbols[(-y)%24,(-k)%24].conj()).max()) for y,k in np.ndindex(24,24))
  assert conjugate<1e-13
  v=rng.normal(size=W.shape);ad=jvp(m,W,v)
  transformed=np.fft.fft2(v,axes=(0,1));fft_action=np.empty_like(transformed)
  for kr,kc in np.ndindex(24,24):
    fft_action[kr,kc]=symbols[(-kr)%24,kc]@transformed[kr,kc]
  fourier_action=np.fft.ifft2(fft_action,axes=(0,1)).real
  fft_error=float(np.linalg.norm(fourier_action-ad)/np.linalg.norm(ad));assert fft_error<1e-12
  sin_checks=[];r,c=np.indices((24,24))
  for ny,nx in [(0,0),(1,0),(0,1),(5,7),(12,12)]:
    z=rng.normal(size=16)+1j*rng.normal(size=16);phase=np.exp(2j*np.pi*(nx*c-ny*r)/24)
    v=(phase[...,None]*z).real;expect=(phase[...,None]*(symbols[ny,nx]@z)).real
    error=float(np.linalg.norm(jvp(m,W,v)-expect)/max(np.linalg.norm(expect),1e-30));assert error<1e-12
    sin_checks.append(dict(nx=nx,ny=ny,relative_error=error))
  np.savez_compressed(ROOT/'W_fourier.npz',symbols=symbols,eigenvalues=vals,eigenvectors=vecs,rho=abs(vals).max(-1),kx=2*np.pi*np.arange(24)/24,ky=2*np.pi*np.arange(24)/24)
  write('W_spectral.json',dict(rho=float(abs(vals).max()),margin=float(1-abs(vals).max()),dominant_index=list(map(int,np.unravel_index(np.argmax(abs(vals)),vals.shape))),
    max_eigenpair_absolute_residual=eigen_res,conjugate_symbol_max_abs=conjugate,k0_uniform_jacobian_max_abs=float(abs(symbols[0,0]-uniform_jac).max()),
    FFT_JVP_relative_error=fft_error,sinusoid_checks=sin_checks,ReLU=margins(pW),nnz=JW.nnz))
  print('W all576 modes rho',abs(vals).max(),flush=True)
  dense_processes=[];spectra={}
  for representative in reps:
    name=f'F{representative}';h=candidates[representative];B,p=local_blocks(h,w);J=sparse_jacobian(B)
    np.savez_compressed(ROOT/f'{name}_blocks.npz',blocks=B,preactivation=p);sparse.save_npz(ROOT/f'{name}_jacobian.npz',J)
    derivative_checks[name]=validate_matrix(m,h,J,w,350101+representative)
    write(f'{name}_local.json',dict(ReLU=margins(p),shape=list(J.shape),nnz=J.nnz,block_neighbors=5))
    # Positive weighted-infinity comparison is an actual numerical bound, if <1.
    A=abs(J);z=np.ones(9216);upper=[]
    for t in range(101):
      Az=A@z;upper.append(float((Az/z).max()));z=Az/max(float(Az.max()),1e-300)+1e-30
    bound=min(upper);write(f'{name}_norm_bound.json',dict(weighted_infinity_upper_bound=bound,certifies_contraction=bound<1,
      comparison_operator='abs(J), Collatz positive vector. Floating arithmetic, no outward rounding',history=upper))
    # Retain dense process concurrently with nonlinear phase; bounded by parent watchdog.
    for cfg in plan['Arnoldi_configs']:
      kind=f"arnoldi{cfg['k']}";run_worker(name,kind,cfg)
      print(name,kind,'finished',flush=True)
    dense,clock=run_worker(name,'dense');dense_processes.append((name,dense,clock))
    spectra[name]=dict(weighted_infinity_bound=bound,ReLU=margins(p))
  write('derivative_checks.json',derivative_checks)
  write('SPECTRAL_READY.json',dict(representative_ids=reps,F_local=spectra))
  # Independent nonlinear program consumes only saved roots/matrices/eigenpairs.
  command=[sys.executable,str(ROOT/'relaxation.py')]
  with (ROOT/'relaxation.log').open('w') as f:
    nonlinear=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)
    while nonlinear.poll() is None or any(p.poll() is None for _,p,_ in dense_processes):
      for name,p,clock in dense_processes:
        if p.poll() is None and time.monotonic()-clock>600:
          p.terminate();p.wait();write(f'{name}_dense_status.json',dict(completed=False,timeout_seconds=600,reason='prospective resource budget, no full upper spectral check'))
      time.sleep(1)
  assert nonlinear.returncode==0,'Inspect relaxation.log; no silent rerun'
  for name,p,clock in dense_processes:
    if p.returncode!=0 and not (ROOT/f'{name}_dense_status.json').exists():
      write(f'{name}_dense_status.json',dict(completed=False,exit_code=p.returncode,reason='Inspect dense log'))
  write('run.json',dict(completed=True,code_hashes={name:sha(ROOT/name) for name in ['spectral.py','common.py','eigen_worker.py','relaxation.py']},
    plan_sha256=sha(ROOT/'plan.json'),npz_hashes={p.name:sha(p) for p in sorted(ROOT.glob('*.npz'))},checkpoint_sha256=sha(SOURCE/'runs/R1/best.pt')))
  print('Task35 numerical runs completed',flush=True)


if __name__=='__main__':
  try:
    main()
  except Exception:
    write('failure.json',dict(traceback=traceback.format_exc()));raise
