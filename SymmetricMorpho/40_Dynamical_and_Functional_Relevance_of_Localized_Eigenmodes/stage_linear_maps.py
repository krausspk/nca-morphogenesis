"""StageB1 excitation susceptibility and full-grid readout sensitivity by adjoints."""
import time
import numpy as np
from scipy.sparse import load_npz
from common import *
def main():
  assert not (ROOT/'linear_maps_status.json').exists();progress('linear_maps','running');start=time.time();p=np.load(ROOT/'projectors.npz');J=load_npz(T35/'F0_jacobian.npz');modes=np.load(T36/'modes.npz');w=modes['readout_w'];output={};audit=json.loads((ROOT/'projector_audit.json').read_text())
  for label in ['P11','P45']:
    Q=p[label+'_Q'];D=p[label+'_D'];output[label+'_excitation']=np.sum(D.reshape(D.shape[0],576,16)**2,axis=(0,2)).reshape(24,24)/16;output[label+'_right_leverage']=np.sum(Q.reshape(576,16,Q.shape[1])**2,axis=(1,2)).reshape(24,24)/Q.shape[1];L=np.linalg.qr(D.T,mode='reduced')[0];output[label+'_left_leverage']=np.sum(L.reshape(576,16,L.shape[1])**2,axis=(1,2)).reshape(24,24)/L.shape[1]
  Ctranspose=np.zeros((9216,576));Ctranspose[np.arange(9216),np.repeat(np.arange(576),16)]=np.tile(w,576);adjoint=Ctranspose.copy();times=PLAN['B']['readout_horizons'];output['readout_times']=np.array(times);maps=[]
  for s in range(max(times)+1):
    if s in times:maps.append(np.sum(adjoint.reshape(576,16,576)**2,axis=(1,2)).reshape(24,24)/16)
    if s<max(times):adjoint=J.T@adjoint
  output['readout_susceptibility']=np.stack(maps);assert np.allclose(maps[0],np.dot(w,w)/16)
  output.update(target=modes['target'],distance_F=modes['distance_F'],stationary_FW_energy=modes['stationary_FW_energy']);save('linear_maps.npz',**output);progress('linear_maps','complete',seconds=time.time()-start,readout_horizons=times,full_cells=576,oblique_reliability={k:audit[k]['reliable'] for k in ['P11','P45']});print('Linear maps complete',time.time()-start)
if __name__=='__main__':main()
