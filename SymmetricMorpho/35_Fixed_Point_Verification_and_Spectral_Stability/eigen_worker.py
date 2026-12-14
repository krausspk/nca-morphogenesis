# -*- coding: utf-8 -*-
"""Boundable independent eigenprocess; no simulation or model changes."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy import sparse,linalg
from scipy.sparse.linalg import eigs,ArpackNoConvergence


def main():
  p=argparse.ArgumentParser();p.add_argument('matrix');p.add_argument('prefix');p.add_argument('--k',type=int,default=32)
  p.add_argument('--ncv',type=int,default=160);p.add_argument('--seed',type=int,default=350200);p.add_argument('--dense',action='store_true')
  args=p.parse_args();clock=time.perf_counter();matrix=sparse.load_npz(args.matrix)
  if args.dense:
    import resource
    # Apply after imports. This bounds only this explicitly spawned child.
    resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
    vals=linalg.eigvals(matrix.toarray(order='F'),overwrite_a=True,check_finite=False)
    np.savez_compressed(args.prefix+'.npz',eigenvalues=vals)
    result=dict(completed=True,n=len(vals),rho=float(abs(vals).max()),elapsed=time.perf_counter()-clock,
      method='LAPACK dense nonsymmetric eigvals of full9216x9216 matrix, numerical not interval arithmetic')
  else:
    rng=np.random.default_rng(args.seed);converged=True
    try:
      vals,vecs=eigs(matrix,k=args.k,which='LM',v0=rng.normal(size=matrix.shape[0]),ncv=args.ncv,tol=1e-10,maxiter=10000)
    except ArpackNoConvergence as e:
      vals=e.eigenvalues;vecs=e.eigenvectors;converged=False
    if vals is None:
      vals=np.array([],complex);vecs=np.empty((matrix.shape[0],0),complex)
    order=np.argsort(abs(vals))[::-1];vals=vals[order];vecs=vecs[:,order]
    residual=[]
    for value,vector in zip(vals,vecs.T):
      action=matrix@vector
      residual.append(float(np.linalg.norm(action-value*vector)/(np.linalg.norm(action)+abs(value)*np.linalg.norm(vector))))
    np.savez_compressed(args.prefix+'.npz',eigenvalues=vals,eigenvectors=vecs,residuals=residual)
    result=dict(completed=True,converged=converged,k=args.k,ncv=args.ncv,seed=args.seed,n=len(vals),
      rho=float(abs(vals).max()) if len(vals) else None,max_normalized_residual=max(residual) if residual else None,
      elapsed=time.perf_counter()-clock,tolerance=1e-10,maxiter=10000)
  Path(args.prefix+'.json').write_text(json.dumps(result,indent=2)+'\n')
  print(json.dumps(result),flush=True)


if __name__=='__main__':
  main()
