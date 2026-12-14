"""Matched real left/right spectral subspaces and audited low-rank projectors."""
import subprocess,sys,time
import numpy as np
from scipy.sparse import load_npz
from scipy.optimize import linear_sum_assignment
from common import *
def build(J,R0,L0,label):
  Q=np.linalg.qr(R0,mode='reduced')[0];L=np.linalg.qr(L0,mode='reduced')[0];M=L.T@Q;s=np.linalg.svd(M,compute_uv=False);cond=float(s.max()/s.min());D=np.linalg.solve(M,L.T);A=D@(J@Q);idempot=float(np.linalg.norm(D@Q-np.eye(Q.shape[1])));jr=float(np.linalg.norm(J@Q-Q@A)/np.linalg.norm(J@Q));dj=(J.T@D.T).T;lc=float(np.linalg.norm(dj-A@D)/np.linalg.norm(dj));rng=np.random.default_rng(400001);X=rng.normal(size=(9216,16));PX=Q@(D@X);comm=float(np.linalg.norm(J@PX-Q@(D@(J@X)))/np.linalg.norm(J@PX));reliable=cond<PLAN['A']['conditioning_limit'] and max(idempot,jr,lc,comm)<PLAN['A']['identity_tolerance']
  return Q,D,A,dict(label=label,rank=Q.shape[1],condition_M=cond,min_cosine=float(s.min()),projector_2norm=float(1/s.min()),condition_raw_right=float(np.linalg.cond(R0)),idempotency=idempot,right_invariance=jr,left_invariance=lc,JP_PJ_relative=comm,reliable=bool(reliable))
def main():
  assert not (ROOT/'spectral_status.json').exists();progress('spectral','running');start=time.time();safe()
  for name,digest in PLAN['sources'].items():assert sha(PROJECT/name)==digest,name
  if not (ROOT/'left_eigenpairs.npz').exists():
    with (ROOT/'left_worker.log').open('w') as log:subprocess.run([sys.executable,str(ROOT/'left_worker.py')],stdout=log,stderr=subprocess.STDOUT,timeout=PLAN['A']['left_solver']['wall_limit_seconds'],check=True)
  J=load_npz(T35/'F0_jacobian.npz');m=np.load(T36/'modes.npz');le=np.load(ROOT/'left_eigenpairs.npz');vals=m['eigenvalues'];right=m['vectors'].T;cost=abs(vals[:,None]-le['eigenvalues'][None,:]);rows,cols=linear_sum_assignment(cost);assert np.array_equal(rows,np.arange(45));assert cost[rows,cols].max()<1e-8
  left=le['vectors'][:,cols];units=json.loads((T36/'units.json').read_text());output={};audit={};full=np.load(T35/'F0_dense.npz')['eigenvalues']
  def realcols(v,selected):
    cs=[]
    for u in units:
      if not set(u['members']).issubset(set(selected)):continue
      w=v[:,u['representative']];cs.append(w.real)
      if u['kind']=='complex_pair':cs.append(w.imag)
    return np.column_stack(cs)
  for label,selected in [('P11',list(range(11))),('P45',list(range(45)))]:
    Q,D,A,a=build(J,realcols(right,selected),realcols(left,selected),label);rr,cc=linear_sum_assignment(abs(vals[selected,None]-full[None,:]));other=np.delete(full,cc);a['separation_to_complement']=float(abs(vals[selected,None]-other[None,:]).min());a['eigenvalue_matching_error']=float(cost[selected,cols[selected]].max());output.update({label+'_Q':Q,label+'_D':D,label+'_A':A});audit[label]=a
  for u in units[:9]:
    s=u['members'];Q,D,A,a=build(J,realcols(right,s),realcols(left,s),u['id']);output.update({u['id']+'_Q':Q,u['id']+'_D':D,u['id']+'_A':A});audit[u['id']]=a
  X=np.random.default_rng(400003).normal(size=(9216,8));psum=sum(output[u['id']+'_Q']@(output[u['id']+'_D']@X) for u in units[:9]);p11=output['P11_Q']@(output['P11_D']@X);audit['sum_primary_units_relative']=float(np.linalg.norm(psum-p11)/np.linalg.norm(p11));assert audit['sum_primary_units_relative']<1e-6
  save('projectors.npz',**output);write('projector_audit.json',audit);progress('spectral','complete',seconds=time.time()-start,primary_reliable=audit['P11']['reliable'],secondary_reliable=audit['P45']['reliable']);print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
