"""Source-only verification; no NCA model, rollout, or new PCA axes."""
import json
import sys
import numpy as np
from prepare import ROOT,SOURCE,sha,write
from analyze import S

def main():
  plan=json.loads((ROOT/'plan.json').read_text());r=json.loads((ROOT/'results.json').read_text());audit=json.loads((ROOT/'audit.json').read_text())
  assert sha(ROOT/'plan.json')==r['plan_sha256']==audit['plan_sha256']
  assert sha(SOURCE/'manifest.sha256')==plan['source_manifest_sha256']
  for name,value in plan['source_hashes'].items():
    assert sha(SOURCE/name)==value
  source_audit=json.loads((SOURCE/'audit.json').read_text());assert source_audit['checkpoint_sha256']=='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
  raw=np.load(SOURCE/'raw_full.npz');h=raw['h'].reshape(32,49,576,16).astype('float64');ll=raw['logits'].reshape(32,49,576);target=raw['target_mask'].ravel()
  assert raw['h'].shape==(32,49,24,24,16) and target.sum()==20 and not target[0] and target[552]
  assert ((ll[:,-1]>0)==target).all() and r['exact_final_masks']==32
  assert np.array_equal(raw['data_seeds'],np.arange(251000,251032))
  means=h.mean(0);res=h-means;V=np.mean(np.sum(res*res,axis=-1),axis=0)
  assert np.max(abs(res.mean(0)))<1e-12
  saved=np.load(ROOT/'aggregates.npz')
  assert np.allclose(saved['position_mean'],means,atol=1e-12) and np.allclose(saved['position_V'],V,atol=1e-12)
  assert np.allclose(saved['position_RMS'],np.sqrt(V),atol=1e-12)
  assert np.allclose(saved['residual_initial'],res[:,0],atol=1e-12) and np.allclose(saved['residual_final'],res[:,-1],atol=1e-12)
  aa,bb=np.triu_indices(32,1)
  for t in range(49):
    d=np.sqrt(np.sum((h[aa,t]-h[bb,t])**2,axis=-1))
    assert np.allclose(d.mean(0),saved['pair_mean_euclidean'][t],atol=1e-12)
    assert np.allclose(np.sqrt(np.mean(d*d,axis=0)),saved['pair_RMS'][t],atol=1e-12)
    assert np.allclose(np.mean(d*d,axis=0),64/31*V[t],atol=1e-12)
  u,v=np.meshgrid(np.arange(-6,7),np.arange(-6,7));idx=(-v.ravel()%24)*24+u.ravel()%24;loc=np.zeros(576,bool);loc[idx]=True
  regions={'F':target,'seed':np.arange(576)==0,'local_background':loc&~target,'full_grid':np.ones(576,bool)}
  pca=np.load(ROOT/'residual_pca.npz');basis=np.load(SOURCE/'pca_basis.npz');w=raw['readout_w'].astype('float64');unit=w/np.linalg.norm(w)
  assert np.array_equal(w,basis['readout_w']) and float(raw['readout_b'])==float(basis['readout_b'])
  assert np.max(abs(h@w+float(raw['readout_b'])-ll))<2e-5
  for name in ('F','local_background'):
    mask=regions[name];er=res[:,-1,mask];flat=er.reshape(-1,16);cov=flat.T@flat/len(flat);axes=pca[name+'_axes'];values=pca[name+'_eigenvalues']
    assert np.allclose(cov,pca[name+'_covariance'],atol=1e-12)
    assert np.allclose(axes.T@axes,np.eye(16),atol=1e-12) and np.allclose(cov@axes,axes*values,atol=1e-12)
    assert np.allclose(er@axes,pca[name+'_scores'],atol=1e-12)
    assert np.allclose(er@basis['eigenvectors'],pca[name+'_global_scores'],atol=1e-12)
    assert np.isclose(unit@cov@unit,r['residual_PCA'][name]['readout_parallel_variance'])
    fit=h[:24,-1,mask];fm=fit.mean(0);fc=(fit-fm).reshape(-1,16);fitcov=fc.T@fc/len(fc);fe=pca[name+'_fit24_axes'];fv=pca[name+'_fit24_eigenvalues']
    assert np.allclose(fitcov@fe,fe*fv,atol=1e-12) and np.allclose(fm,pca[name+'_fit24_position_means'],atol=1e-12)
    assert np.allclose((h[24:,-1,mask]-fm)@fe,pca[name+'_heldout8_scores_fit24'],atol=1e-12)
  null=np.load(ROOT/'memory_nulls.npz');rng=np.random.default_rng(280028);perms=np.stack([rng.permutation(32) for _ in range(999)])
  assert np.array_equal(perms,null['permutations']) and np.all(np.sort(perms,axis=1)==np.arange(32))
  assert S(np.zeros((2,3)),np.ones((2,3))) is None
  checked=0
  for name in ('F','seed','local_background'):
    mask=regions[name];A=res[:,0,mask]
    for t in (1,2,6,16,32,48):
      B=res[:,t,mask];score=S(A,B);row=next(v for v in r['memory_tests'] if v['region']==name and v['time']==t)
      assert np.isclose(score,row['S_observed'],atol=1e-14)
      nvals=null[name+'_t'+str(t)+'_S_null'];p=(1+np.count_nonzero(abs(nvals)>=abs(score)))/1000
      assert p==row['p_two_sided']
      if t==48:
        den=np.sqrt(np.sum(A*A)*np.sum(B*B))
        # Direct label permutation, independently of the cross-Gram shortcut.
        direct=np.array([np.einsum('nrc,nrc->',A,B[ids])/den for ids in perms])
        assert np.allclose(direct,nvals,atol=1e-13,rtol=1e-10)
      checked+=1
  brng=np.random.default_rng(280029);A=res[:,0,target];B=res[:,-1,target];boot=[]
  for _ in range(1000):
    ids=brng.integers(32,size=32);a=A[ids];b=B[ids];boot.append(S(a-a.mean(0),b-b.mean(0)))
  assert np.allclose(boot,null['bootstrap_F48'],atol=1e-13)
  assert np.allclose(np.quantile(boot,[.025,.975]),[r['primary_memory']['bootstrap_CI025'],r['primary_memory']['bootstrap_CI975']],atol=1e-13)
  verify=dict(passed=True,source_only_Task25=True,no_rollouts=True,no_neural_fits=True,all32_final_masks_exact=True,
    all49_pair_distance_maps_recomputed=True,positions_centered=True,residual_covariances_and_fixed_axes_verified=True,
    memory_endpoints_checked=checked,all999_block_permutations_reproduced=True,direct_endtime_label_null_verified=True,
    bootstrap1000_organism_recentered=True,source_hashes=plan['source_hashes'],plan_sha256=sha(ROOT/'plan.json'))
  if '--read-only' not in sys.argv:
    write('verification.json',verify)
  print('PASS: Task25 sources only, all32 exact F masks,49 same-position pair maps, residual axes,999 block permutations and1000 organism bootstraps verified. No rollout or fit.')

if __name__=='__main__':
  main()
