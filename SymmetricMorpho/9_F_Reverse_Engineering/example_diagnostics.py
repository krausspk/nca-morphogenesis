"""Evaluate window sensitivity and additional PC–angle correlations on both examples."""

import json
from pathlib import Path

import numpy as np

from measure import COUPLING_LAGS, FLOOR


def lag_correlation(x,y,lag):
  if lag>0:
    x,y = x[:-lag],y[lag:]
  elif lag<0:
    x,y = x[-lag:],y[:lag]
  x,y = x-x.mean(0),y-y.mean(0)
  variance_x = np.mean(x*x,axis=0)
  variance_y = np.mean(y*y,axis=0)
  valid = (variance_x>=FLOOR**2)[...,None] & (variance_y>=FLOOR**2)[:,None,:]
  scale = np.sqrt(variance_x[...,None]*variance_y[:,None,:])
  values = np.divide(np.einsum("tnp,tnq->npq",x,y)/len(x),scale,
                     where=valid,out=np.zeros_like(scale))
  return np.abs(values),valid


def diagnostics(run):
  with np.load(run/"geometry.npz") as raw:
    region = raw["region"]
  report = {"lags":COUPLING_LAGS,"signals":["sin(theta)","cos(theta)","delta_theta"],"examples":{}}
  for path in sorted(run.glob("example_*.npz")):
    with np.load(path) as raw:
      early = int(raw["start"])
      h,a = raw["h"],raw["theta"]
    pc_windows = {}
    for lo,hi in ((256,1024),(1024,2560),(2560,4096),(1024,4096)):
      grid = h[lo-early:hi-early+1:16].reshape(-1,9216).astype(np.float64)
      grid -= grid.mean(0)
      eigen = np.linalg.eigvalsh(grid@grid.T).clip(min=0)[::-1]
      fraction = eigen/eigen.sum()
      pc_windows[f"{lo}-{hi}"] = {"PR":float(1/(fraction@fraction)),
                                  "PC123_fraction":float(fraction[:3].sum()),
                                  "samples":len(grid)}
    h,a = h[1024-early:].astype(np.float64),a[1024-early:].astype(np.float64)
    h -= h.mean(0)
    pooled = h.reshape(-1,16)
    basis = np.linalg.eigh(pooled.T@pooled)[1][:,-3:][:,::-1]
    x = (h@basis)[:-1]
    delta = (np.diff(a,axis=0)+np.pi)%(2*np.pi)-np.pi
    y = np.stack((np.sin(a[:-1]),np.cos(a[:-1]),delta),axis=-1)
    correlations = {}
    for name,i in zip(("F","Rand","Umgebung","Fern"),range(4)):
      results = []
      for lag in COUPLING_LAGS:
        corr,valid = lag_correlation(x[:,region==i],y[:,region==i],lag)
        n = valid.sum(0)
        m = np.divide(corr.sum(0),n,where=n>0,out=np.zeros_like(n,dtype=float))
        results.append({"mean_absolute_correlation":m.tolist(),"valid_sites":n.tolist()})
      correlations[name] = results
    report["examples"][path.stem] = {"full_grid_PCA_windows":pc_windows,
                                     "angle_correlations_PC1_PC2_PC3":correlations}
  (run/"example_diagnostics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
  diagnostics(Path(__file__).resolve().parent/"runs/observation")
