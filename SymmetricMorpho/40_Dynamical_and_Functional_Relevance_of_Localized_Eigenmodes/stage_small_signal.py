"""Predetermined small-signal local checks, with matched control and linear vectors."""
import time,csv
import numpy as np
import torch
from scipy.sparse import load_npz
from common import *
def main():
  assert not (ROOT/'small_signal_status.json').exists();progress('small_signal','running');m=model_for();W,F,target=arrays();dirs=np.load(ROOT/'directions.npz')['unit_component_RMS'];cfg=PLAN['B']['small_signal'];records=[dict(site=s,direction=d) for s in cfg['sites'] for d in cfg['directions']];states=np.repeat(F[None],len(records)+1,axis=0);delta=np.zeros((len(records),9216))
  for i,r in enumerate(records):states[i,r['site']//24,r['site']%24]+=cfg['amplitude']*dirs[r['direction']];delta[i]=(states[i]-F).reshape(-1)
  h=torch.from_numpy(states);J=load_npz(T35/'F0_jacobian.npz');linear=delta.T;w=m.readout.weight.numpy().reshape(16);rows=[]
  for t in range(33):
    if t in [0,1,8,32]:
      field=h.numpy();actual_logit=m.logits(h).numpy();difference=actual_logit[:-1]-actual_logit[-1:];prediction=linear.T.reshape(len(records),24,24,16)@w
      for i,r in enumerate(records):
        err=np.linalg.norm(difference[i]-prediction[i]);den=np.linalg.norm(difference[i]);rows.append(dict(**r,t=t,cell_RMS=cfg['amplitude'],absolute_logit_error_L2=float(err),relative_logit_error=float(err/den) if den>1e-13 else None))
    if t<32:h=G(m,h);linear=J@linear
  with (ROOT/'small_signal.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
  progress('small_signal','complete',cases=len(records),horizon=32)
if __name__=='__main__':main()
