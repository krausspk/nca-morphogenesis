"""Bounded left-eigenvector worker; only sparse transpose Arnoldi, no dense spectrum."""
import time
import numpy as np
from scipy.sparse import load_npz
from scipy.sparse.linalg import eigs
from common import *
def main():
  start=time.time();J=load_npz(T35/'F0_jacobian.npz');p=PLAN['A']['left_solver'];rng=np.random.default_rng(p['seed']);v0=rng.normal(size=9216)
  vals,vec=eigs(J.T,k=p['k'],which='LM',ncv=p['ncv'],tol=p['tol'],maxiter=p['maxiter'],v0=v0)
  res=np.linalg.norm(J.T@vec-vec*vals,axis=0)/np.linalg.norm(vec,axis=0);save('left_eigenpairs.npz',eigenvalues=vals,vectors=vec,residuals=res);write('left_solver.json',dict(seconds=time.time()-start,k=len(vals),maximum_residual=float(res.max()),method='sparse transpose ARPACK LM, fixed start'))
if __name__=='__main__':main()
