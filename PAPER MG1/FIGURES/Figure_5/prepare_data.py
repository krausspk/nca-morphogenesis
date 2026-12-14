"""Figure5 from archived Tasks31/34/35 only; PCA is an analysis, no rollouts."""
from pathlib import Path
import json,hashlib,shutil,csv
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'35_Fixed_Point_Verification_and_Spectral_Stability').exists())
A=PROJECT/'31_Spontaneous_Lifetime_and_Hidden_Aging';B=PROJECT/'34_Localized_Excitations_and_Background_Competence';C=PROJECT/'35_Fixed_Point_Verification_and_Spectral_Stability'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def main():
 (HERE/'data').mkdir(exist_ok=True);sources={};out={}
 def record(p):sources[str(p.relative_to(PROJECT)).replace('\\','/')]=sha(p)
 for base,names in [(C,['roots.json','summary.json','W_spectral.json','F0_local.json','derivative_checks.json','nonlinear_per_trial.tsv','W_all_modes.tsv','F_eigenpairs.tsv','verification.json','README.md']),(A,['summary.json','lifetimes.tsv','README.md']),(B,['README.md'])]:
  for name in names:record(base/name);shutil.copy2(base/name,HERE/'data'/f'{base.name[:2]}_{name}')
 checkpoint=PROJECT/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt';record(checkpoint);assert sha(checkpoint)=='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
 weights={k:v.numpy().astype(float) for k,v in torch.load(checkpoint,map_location='cpu',weights_only=True).items()};rw=weights['readout.weight'].reshape(16);rb=weights['readout.bias'].item()
 record(C/'roots.npz');roots=np.load(C/'roots.npz');W=roots['W'];F=roots['F'][0];target=np.load(C/'target.npz')['target'];record(C/'target.npz')
 assert not (W@rw+rb>0).any() and np.array_equal(F@rw+rb>0,target)
 out.update(W=W,F=F,target=target,pair_RMS=roots['pair_RMS'],readout_w=rw,readout_b=np.array(rb))
 rootmeta=json.loads((C/'roots.json').read_text());out['residual_RMS']=np.array([rootmeta['W_residual']['component_RMS']]+[r['residual']['component_RMS'] for r in rootmeta['F']])
 record(B/'reconstruction64.npz');raw=np.load(B/'reconstruction64.npz');times=sorted(int(k[2:]) for k in raw.files if k.startswith('h_'));states=np.stack([raw[f'h_{t}'][1] for t in times]);errors=np.sum((states@rw+rb>0)!=target,axis=(2,3));rms=np.sqrt(np.mean((states-F)**2,axis=(2,3,4)))
 assert states.shape==(14,8,24,24,16) and (errors[np.array(times)>=32]==0).all() and (errors[np.array(times)==16]>0).all()
 out.update(trajectory_times=np.array(times),trajectory_errors=errors,trajectory_RMS=rms)
 # Equal weight for each of 14 archived times and 8 organisms; centered, unscaled 9216D states.
 X=states.reshape(112,9216);mean=X.mean(0);Xc=X-mean;gram=Xc@Xc.T;ev,U=np.linalg.eigh(gram);ix=np.argsort(ev)[::-1];ev=np.maximum(ev[ix],0);U=U[:,ix];basis=(Xc.T@U[:,:2])/np.sqrt(ev[:2]);scores=Xc@basis
 for j in range(2):
  if basis[np.argmax(abs(basis[:,j])),j]<0:basis[:,j]*=-1;scores[:,j]*=-1
 assert np.allclose(basis.T@basis,np.eye(2),atol=1e-12)
 out.update(pca_mean=mean,pca_basis=basis,pca_scores=scores.reshape(14,8,2),pca_variance=ev/ev.sum(),pca_F=(F.reshape(-1)-mean)@basis)
 for name in ['W','F0']:
  record(C/f'{name}_relaxation.npz');record(C/f'{name}_trials.json');z=np.load(C/f'{name}_relaxation.npz');trials=json.loads((C/f'{name}_trials.json').read_text());control=trials['control_index'];assert control==len(trials['trials'])-1
  for key in ['RMS','infinity','first_return','horizon','linear_RMS','linear_relative_error','linear_absolute_error_RMS','mask_errors','activation_min_abs','step_RMS']:
   out[name+'__'+key]=z[key]
  out[name+'__amplitude']=np.array([r['amplitude'] for r in trials['trials']]);out[name+'__random']=np.array([r['kind']=='random' for r in trials['trials']]);out[name+'__control']=np.array(control)
  assert (z['horizon']==4096).all()
  returns=[]
  for i in range(control):
   good=(z['RMS'][:,i]<=1e-10)&(z['infinity'][:,i]<=1e-8);consecutive=np.convolve(good.astype(int),np.ones(32,dtype=int),mode='valid');valid=np.flatnonzero(consecutive==32);first=int(valid[0]+31) if len(valid) else -1
   assert first==z['first_return'][i]>=0;returns.append(first)
  out[name+'__return_count']=np.array(len(returns))
  record(C/f'{name}_blocks.npz');pre=np.load(C/f'{name}_blocks.npz')['preactivation'];out[name+'__relu_abs']=np.sort(abs(pre).ravel())
 record(C/'W_fourier.npz');fourier=np.load(C/'W_fourier.npz');out.update(W_eigenvalues=fourier['eigenvalues'],W_rho=fourier['rho'],kx=fourier['kx'],ky=fourier['ky'])
 record(C/'F0_dense.npz');out['F_eigenvalues']=np.load(C/'F0_dense.npz')['eigenvalues'];assert out['W_eigenvalues'].size==out['F_eigenvalues'].size==9216
 out['rhos']=np.array([abs(out['W_eigenvalues']).max(),abs(out['F_eigenvalues']).max()]);out['modal_times']=-1/np.log(out['rhos']);assert np.all(out['rhos']<1)
 # The separate float32 lifetime cohort: all trace blocks audited; summaries use archived times.
 record(A/'hidden_summaries.npz');hidden=np.load(A/'hidden_summaries.npz');tt=hidden['t'];select=np.unique(np.r_[np.arange(129),tt]);all_errors=np.empty((100001,64),np.int16);all_margin=np.empty((100001,64),np.float32);seen=np.zeros(100001,bool)
 for p in sorted((A/'traces').glob('part_*.npz')):
  record(p)
  with np.load(p) as z:
   t=z['t'];assert not seen[t].any();all_errors[t]=z['errors'];all_margin[t]=z['min_margin'];seen[t]=True
 assert seen.all() and not all_errors[44:].any()
 out.update(long_t=select,long_errors=all_errors[select],long_margin=all_margin[select],hidden_t=tt,hidden_step=hidden['step_RMS'][:,:,0],hidden_drift=hidden['drift_RMS'][:,:,0])
 with (A/'lifetimes.tsv').open(encoding='utf-8-sig') as f:lifetimes=list(csv.DictReader(f,delimiter='\t'))
 assert len(lifetimes)==64 and all(r['event']=='False' and int(r['last_time'])==100000 for r in lifetimes)
 out['confirmations']=np.array([int(r['confirmation']) for r in lifetimes])
 np.savez_compressed(HERE/'figure_data.npz',**out)
 pcameta=dict(times=times,organisms=list(range(8)),weighting='equal weight per archived organism/time pair (112 samples)',features='all9216 C-order state components; centered, no standardization, fixed organizer-relative alignment',explained_variance=out['pca_variance'][:2].tolist(),new_simulations=False)
 metadata=dict(sources=sources,figure_data_sha256=sha(HERE/'figure_data.npz'),PCA=pcameta,coverage='Task34 fields at14 archived times only; transition to persistently sampled-correct F bracketed by16 and32, exact intervening time unavailable for all8 float64 runs',root_F_pairwise_max_RMS=float(roots['pair_RMS'].max()),rhos=out['rhos'].tolist(),modal_times=out['modal_times'].tolist(),return_counts=[42,30],root_residuals=[float(out['residual_RMS'][0]),float(out['residual_RMS'][1])],new_simulations=False)
 (HERE/'provenance.json').write_text(json.dumps(metadata,indent=2)+'\n');print('Prepared archives. PCA variance:',out['pca_variance'][:2],'; spectra:',out['rhos'])
if __name__=='__main__':main()
