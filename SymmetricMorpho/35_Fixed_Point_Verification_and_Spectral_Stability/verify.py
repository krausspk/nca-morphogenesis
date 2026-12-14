# -*- coding: utf-8 -*-
"""Independent numerical and provenance audit; no new perturbation experiments."""
import argparse
import json
import numpy as np
from scipy import sparse
import torch
from common import ROOT,PREV,SOURCE,EXPECTED,sha,write,model_for,G,numpy_G,weights,preactivation


def main(read_only=False):
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  plan=json.loads((ROOT/'plan.json').read_text());run=json.loads((ROOT/'run.json').read_text())
  assert run['completed'] and sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  if (ROOT/'RECOVERY.json').exists():
    recovery=json.loads((ROOT/'RECOVERY.json').read_text())
    assert recovery['resolved'] and recovery['W_npz_before_sha256']==sha(ROOT/'W_relaxation.npz')
  if (ROOT/'STORAGE_RECOVERY.json').exists():
    assert json.loads((ROOT/'STORAGE_RECOVERY.json').read_text())['resolved']
  for name,digest in run['npz_hashes'].items():
    assert sha(ROOT/name)==digest,name
  for name,digest in run['code_hashes'].items():
    assert sha(ROOT/name)==digest,name
  assert sha(ROOT/'plan.json')==run['plan_sha256']
  old_entries=0
  for folder,digest in plan['previous_manifests'].items():
    manifest=ROOT.parent/folder/'manifest.sha256';assert sha(manifest)==digest
    for line in manifest.read_text(encoding='utf-8').splitlines():
      expected,name=line.split('  ',1);assert sha(manifest.parent/name)==expected,(folder,name);old_entries+=1
  assert sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  roots=dict(np.load(ROOT/'roots.npz'));m=model_for();w=weights(m);root_results={};max_jvp=0.;max_vjp=0.;max_np=0.
  rootdict={'W':roots['W']};rootdict.update({f'F{i}':roots['F'][i] for i in roots['representative_ids']})
  for name,h in rootdict.items():
    x=torch.from_numpy(h[None]);captured=[]
    hook=m.update[0].register_forward_hook(lambda mod,inp,out:captured.append(out.detach().numpy()))
    with torch.inference_mode():
      out=G(m,x)[0].numpy()
    hook.remove();pre=preactivation(h,w)
    assert abs(captured[0][0]-pre).max()<1e-13
    res=out-h;assert np.sqrt(np.mean(res**2))<=1e-12 and abs(res).max()<=1e-10
    assert abs(pre).min()>1e-12,'Ambiguous kink must be investigated'
    independent=numpy_G(h,w);max_np=max(max_np,float(abs(independent-out).max()))
    assert abs(independent-h).max()<1e-10
    J=sparse.load_npz(ROOT/f'{name}_jacobian.npz');assert J.shape==(9216,9216) and J.nnz==737280
    # Explicit locality of every nonzero entry, independent of constructor offsets.
    coo=J.tocoo();output_sites=coo.row//16;source_sites=coo.col//16
    dr=(source_sites//24-output_sites//24)%24;dc=(source_sites%24-output_sites%24)%24
    assert np.all(((dr==0)&np.isin(dc,[0,1,23]))|((dc==0)&np.isin(dr,[1,23])))
    v=np.random.default_rng(350102).normal(size=h.shape);v/=np.sqrt(np.mean(v*v));vt=torch.from_numpy(v[None])
    jv=torch.func.jvp(lambda z:G(m,z),(x,),(vt,))[1][0].detach().numpy();action=(J@v.ravel()).reshape(h.shape)
    err=float(np.linalg.norm(action-jv)/np.linalg.norm(jv));max_jvp=max(max_jvp,err);assert err<1e-12
    x.requires_grad_(True);grad=torch.autograd.grad((G(m,x)*vt).sum(),x)[0][0].numpy()
    trans=(J.T@v.ravel()).reshape(h.shape);err=float(np.linalg.norm(grad-trans)/np.linalg.norm(grad));max_vjp=max(max_vjp,err);assert err<1e-12
    root_results[name]=dict(residual_RMS=float(np.sqrt(np.mean(res*res))),residual_infinity=float(abs(res).max()),min_abs_ReLU=float(abs(pre).min()))
  target=np.load(ROOT/'target.npz')['target'];assert target.shape==(24,24) and target.sum()==20 and not target[0,0]
  assert np.array_equal(target,np.load(PREV/'reference.npz')['target'])
  assert np.array_equal(roots['F_starts'],np.load(PREV/'reconstruction64.npz')['h_10000'][1])
  for i in range(8):
    h=roots['F'][i];rep=roots['cluster_representative'][i];delta=h-roots['F'][rep]
    assert np.sqrt(np.mean(delta*delta))<=1e-12 and abs(delta).max()<=1e-10
    logits=h@w['readout.weight'][0]+w['readout.bias'][0];assert np.array_equal(logits>0,target)
  fourier=dict(np.load(ROOT/'W_fourier.npz'));JW=sparse.load_npz(ROOT/'W_jacobian.npz')
  B=[JW[:16,site*16:(site+1)*16].toarray() for site in [0,1,23,23*24,24]]
  eval_error=0.;symbol_error=0.
  for ny,nx in np.ndindex(24,24):
    factors=np.exp(2j*np.pi*np.array([0,nx,-nx,ny,-ny])/24);symbol=sum(b*f for b,f in zip(B,factors))
    symbol_error=max(symbol_error,float(abs(symbol-fourier['symbols'][ny,nx]).max()))
    vals=fourier['eigenvalues'][ny,nx];vecs=fourier['eigenvectors'][ny,nx]
    err=np.linalg.norm(symbol@vecs-vecs*vals,axis=0)/np.maximum(np.linalg.norm(symbol@vecs,axis=0)+abs(vals)*np.linalg.norm(vecs,axis=0),1e-30)
    eval_error=max(eval_error,float(err.max()))
  assert symbol_error<1e-13 and eval_error<1e-12
  arnoldi_checks={};dense_checks={}
  for name in rootdict:
    if name=='W':
      continue
    J=sparse.load_npz(ROOT/f'{name}_jacobian.npz');checks=[]
    for path in sorted(ROOT.glob(f'{name}_arnoldi*.npz')):
      data=np.load(path);vals=data['eigenvalues'];vecs=data['eigenvectors'];res=[]
      for value,vector in zip(vals,vecs.T):
        jv=J@vector;res.append(float(np.linalg.norm(jv-value*vector)/(np.linalg.norm(jv)+abs(value)*np.linalg.norm(vector))))
      assert res and max(res)<1e-7
      assert np.allclose(res,data['residuals'],rtol=1e-8,atol=1e-16)
      checks.append(dict(file=path.name,n=len(vals),max_residual=max(res),rho=float(abs(vals).max())))
    arnoldi_checks[name]=checks
    path=ROOT/f'{name}_dense.npz'
    if path.exists():
      vals=np.load(path)['eigenvalues'];assert len(vals)==9216 and np.isfinite(vals).all()
      dense_checks[name]=dict(n=len(vals),rho=float(abs(vals).max()),outside_unit_circle=int((abs(vals)>=1).sum()))
  mask_count=0;trajectory_count=0;normalization_maxrel=0.;linear_maxerror=0.
  for name,root in rootdict.items():
    data=dict(np.load(ROOT/f'{name}_relaxation.npz'));trials=json.loads((ROOT/f'{name}_trials.json').read_text());n=len(trials['trials']);control=trials['control_index'];J=sparse.load_npz(ROOT/f'{name}_jacobian.npz')
    assert data['dense_h'].shape==(129,n,24,24,16) and data['initial_h'].dtype==np.float64
    assert np.array_equal(data['initial_h'][control],root)
    mask=np.unpackbits(data['packed_masks'],axis=-1).reshape(-1,n,24,24).astype(bool)
    expected=np.zeros_like(target) if name=='W' else target
    for i,rec in enumerate(trials['trials']):
      horizon=int(data['horizon'][i]);mask_count+=horizon+1;trajectory_count+=int(i!=control)
      assert np.array_equal((mask[:horizon+1,i]!=expected).sum((1,2)),data['mask_errors'][:horizon+1,i])
      good=(data['RMS'][:horizon+1,i]<=1e-10)&(data['infinity'][:horizon+1,i]<=1e-8)
      spans=np.flatnonzero(np.convolve(good.astype(int),np.ones(32,int),'valid')==32)
      first=int(spans[0]+31) if len(spans) else -1;assert first==data['first_return'][i]
      delta=data['initial_h'][i]-root;actual=float(np.sqrt(np.mean(delta*delta)))
      if i!=control:
        relative=abs(actual/rec['amplitude']-1);normalization_maxrel=max(normalization_maxrel,relative);assert relative<2e-8
      assert abs(actual-trials['actual_initial_norms'][i]['RMS'])<1e-25
    # Reconstruct metrics from all dense stored states, and original G for first4 updates.
    for t in range(129):
      h=data['dense_h'][t];delta=h-root;paired=h-h[control]
      assert np.allclose(np.sqrt(np.mean(delta*delta,axis=(1,2,3))),data['RMS'][t],rtol=1e-13,atol=1e-24)
      assert np.allclose(abs(delta).max((1,2,3)),data['infinity'][t],rtol=0,atol=0)
      crossings=((preactivation(h,w)>0)!=(preactivation(root,w)>0)).sum((1,2,3));assert np.array_equal(crossings,data['changed_activations'][t])
      with torch.inference_mode():
        logits=m.logits(torch.from_numpy(h)).numpy()
        if t<4:
          nxt=G(m,torch.from_numpy(h)).numpy();assert np.array_equal(nxt,data['dense_h'][t+1])
      assert np.array_equal(logits>0,mask[t])
      if t in [0,1,2,4,8,16,32,64,128]:
        k=list(data['linear_times']).index(t)
        if t==0:
          lin=(data['initial_h'][:-1]-root).reshape(n-1,9216).T.copy();last=0
        for step in range(last,t):
          lin=J@lin
        last=t;error=float(abs(lin.T-data['linear_h'][k]).max());linear_maxerror=max(linear_maxerror,error);assert error<1e-20
        nonlinear_delta=delta[:-1].reshape(n-1,9216);err=np.sqrt(np.mean((nonlinear_delta-lin.T)**2,axis=1))
        assert np.allclose(err,data['linear_absolute_error_RMS'][t,:n-1],atol=1e-22,rtol=1e-12)
    for j,t in enumerate(data['checkpoint_times']):
      valid=data['horizon']>=t;h=data['checkpoint_h'][j,valid];delta=h-root
      assert np.isfinite(h).all()
      assert np.allclose(np.sqrt(np.mean(delta*delta,axis=(1,2,3))),data['RMS'][t,valid],rtol=1e-13,atol=1e-24)
      with torch.inference_mode():
        logits=m.logits(torch.from_numpy(h)).numpy()
      assert np.array_equal(logits>0,mask[t,valid])
    for i in range(n):
      diff=data['final_h'][i]-root;assert np.allclose(np.sqrt(np.mean(diff*diff)),data['RMS'][data['horizon'][i],i],rtol=1e-13,atol=1e-24)
  result=dict(passed=True,verification_code_sha256=sha(ROOT/'verify.py'),previous_manifest_entries=old_entries,
    original_model_unchanged=True,actual_parameters_and_arrays_float64=True,roots=root_results,
    independent_numpy_update_max_abs=max_np,sparse_AD_JVP_maxrelative=max_jvp,sparse_AD_VJP_maxrelative=max_vjp,
    all576_Fourier_symbols_max_abs=symbol_error,all9216_Fourier_eigenpair_maxrelative=eval_error,
    Arnoldi=arnoldi_checks,dense=dense_checks,nonlinear_trials=trajectory_count,full_binary_masks_checked=mask_count,
    normalization_maxrelative=normalization_maxrel,linear_saved_vectors_max_abs=linear_maxerror,
    no_dropped_runs=True,all_actual_horizons_checked=True)
  if not read_only:
    write('verification.json',result)
  print(json.dumps(result,indent=2))


if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('--read-only',action='store_true');main(p.parse_args().read_only)
