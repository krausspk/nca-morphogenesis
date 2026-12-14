"""Reduce the organism-level archives, preserving the independent sampling unit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiment import SHA, REGIONS, ACTIVITY, SPECTRAL, LINES, write_json
from measure import FLOOR


BOOT = 95741


def eig(c):
  return np.linalg.eigvalsh(c.astype(np.float64))[...,::-1].clip(min=0)


def profile(values):
  total = values.sum(-1)
  relative = np.divide(values,total[...,None],out=np.zeros_like(values),where=total[...,None]>0)
  pr = np.divide(1,(relative**2).sum(-1),out=np.zeros_like(total),where=total>0)
  return relative,pr


def describe(x,draw):
  x = np.asarray(x)
  return {"mean":float(x.mean()),"seed_ci95":np.quantile(x[draw].mean(1),[.025,.975]).tolist()}


def rank(x):
  order = np.argsort(x)
  y = x[order]
  changes = np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(x)]
  out = np.empty(len(x))
  for lo,hi in zip(changes[:-1],changes[1:]):
    out[order[lo:hi]] = .5*(lo+hi-1)
  return out


def rho(x,y):
  if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:
    return None
  return float(np.corrcoef(rank(x),rank(y))[0,1])


def full_grid_pca(run,cfg):
  """Separate temporal PCA of the 9,216-dimensional example states."""
  arrays,metadata = {}, {}
  for path in sorted(run.glob("example_*.npz")):
    with np.load(path) as stream:
      start = cfg["mature"]-int(stream["start"])
      z = stream["h"][start::16].astype(np.float64).reshape(-1,9216)
    z = z-z.mean(0)
    spectrum,vectors = np.linalg.eigh(z@z.T/len(z))
    spectrum = spectrum[::-1].clip(min=0)
    ratio,pr = profile(spectrum)
    arrays[path.stem] = vectors[:,-3:][:,::-1]*np.sqrt(spectrum[:3]*len(z))[None]
    metadata[path.stem] = {"samples":len(z),"stride":16,"PR":float(pr),
                           "variance_fraction":ratio[:16].tolist()}
  if arrays:
    np.savez_compressed(run/"full_grid_example_pca.npz",**arrays)
  return metadata


def summary(run,task6):
  cfg = json.loads((run/"config.json").read_text())
  cohort = json.loads((run/"cohort.json").read_text())
  source6 = json.loads((task6/"config.json").read_text())
  assert cfg["checkpoint_sha256"]==source6["checkpoint_sha256"]==SHA
  with np.load(run/"geometry.npz") as f:
    geo = dict(f)
  region = geo["region"]
  with np.load(task6/"maps.npz") as f:
    np.testing.assert_array_equal(f["distance"],geo["distance"])
    sensitivity = f["loss_probability"]
  n = len(cohort["eligible"])
  if not n:
    raise ValueError("No organism retained exact morphology over the requested horizon")
  draw = np.random.default_rng(BOOT).integers(0,n,(1500,n))
  data, coupling, pc_coupling, laglines = {}, [], [], []
  spectral_curves = []
  trace_errors = []
  for batch in sorted(run.glob("stats_*.npz")):
    with np.load(batch) as f:
      accept = f["eligible"]
      row = np.flatnonzero(accept)
      if not len(row):
        continue
      for j in row:
        assert (f["errors"][j,int(f["first"][j]):]==0).all()
      trace_errors.extend(f["first"][accept])
      for key in ("activity","pca_cell","mean","var","step_channel","slope","correlates","angles","angle_edges",
                  "spectral","recurrence","edge_statistics","pca_dynamic","pca_pooled",
                  *(f"{m}_{i}" for i in range(4)
                    for m in ("dynamic","pooled","early","half1","half2"))):
        data.setdefault(key,[]).append(f[key])
      curves = f["regional_spectra"],f["regional_acf"],f["valid_counts"]
      spectral_curves.append(curves)
      corr = f["coupling"].astype(np.float32)
      valid = corr!=2
      coupling.append((np.where(valid,np.abs(corr),0).sum(3),valid.sum(3)))
      pc_coupling.append((np.where(valid[...,16,:],np.abs(corr[...,16,:]),0),valid[...,16,:]))
      laglines.append(f["lagged_lines"])
  data = {key:np.concatenate(batches) for key,batches in data.items()}
  assert data["activity"].shape==(n,576,len(ACTIVITY))
  assert np.isfinite(data["activity"]).all()
  profiles,pr = profile(data["pca_cell"])
  active = data["activity"][...,0]>=FLOOR
  activity = data["activity"]
  x = data["spectral"]
  psi = x[...,SPECTRAL.index("resolved")]>0
  dominant = x[...,SPECTRAL.index("frequency")]
  acf_0 = np.concatenate([x[1] for x in spectral_curves])
  psd_0 = np.concatenate([x[0] for x in spectral_curves])
  valid_count = np.concatenate([x[2] for x in spectral_curves])
  summed = np.concatenate([v[0] for v in coupling])
  counts = np.concatenate([v[1] for v in coupling])
  pc_sum = np.concatenate([v[0] for v in pc_coupling])
  pc_n = np.concatenate([v[1] for v in pc_coupling])
  laglines = np.concatenate(laglines)
  freq = np.fft.rfftfreq(cfg["nfft"])
  regions = {}
  for i,name in enumerate(REGIONS):
    pick = region==i
    a = activity[:,pick]
    values = {label:describe(a[...,j].mean(1),draw) for j,label in enumerate(ACTIVITY)}
    values["parallel_variance_fraction"] = describe((a[...,1]**2).sum(1)/(a[...,0]**2).sum(1),draw)
    values["parallel_step_fraction"] = describe((a[...,4]**2).sum(1)/(a[...,3]**2).sum(1),draw)
    values["active_cell_fraction"] = describe(active[:,pick].mean(1),draw)
    valid_cells = active[:,pick]
    if valid_cells.any():
      seeds = valid_cells.any(1)
      per_seed = (pr[:,pick]*valid_cells).sum(1)/valid_cells.sum(1).clip(min=1)
      values["cell_PR"] = float(per_seed[seeds].mean())
      values["cell_PC1_fraction"] = float((profiles[:,pick,0]*valid_cells).sum()/valid_cells.sum())
      values["cell_PC123_fraction"] = float((profiles[:,pick,:3].sum(-1)*valid_cells).sum()/valid_cells.sum())
    else:
      values["cell_PR"] = None
    values["n_cells"] = int(pick.sum())
    angular = data["angles"][:,pick]
    net = angular[...,3]
    freq_angle = angular[...,5]
    resolved_angle = freq_angle>0
    values["angles"] = {
      "positive":describe((net>=1).mean(1),draw),"negative":describe((net<=-1).mean(1),draw),
      "bounded":describe((angular[...,4]<1).mean(1),draw),
      "bounded_resolved":describe(((angular[...,4]<1)&resolved_angle).mean(1),draw),
      "speed":describe(angular[...,0].mean(1),draw),
      "absolute_step":describe(angular[...,1].mean(1),draw),
      "circular_variance":describe((1-angular[...,2]).mean(1),draw),
      "phase_R":describe(angular[...,7].mean(1),draw),
      "edge_R":describe(data["angle_edges"][:,i,0],draw),
      "edge_abs_gap":describe(data["angle_edges"][:,i,1],draw),
      "resolved_median_period":float(np.median(1/freq_angle[resolved_angle])) if resolved_angle.any() else None,
      "rotor_median_period_from_speed":float(2*np.pi/np.median(np.abs(angular[...,0][np.abs(net)>=1])))
      if (np.abs(net)>=1).any() else None,
    }
    values["spectrally_resolved_fraction"] = float(psi[:,pick].mean())
    resolved = psi[:,pick]
    frequencies = dominant[:,pick][resolved]
    values["resolved_period_quantiles"] = np.quantile(1/frequencies,[.1,.5,.9]).tolist() if len(frequencies) else []
    values["resolved_near_background_fraction"] = float(
      (np.abs(frequencies-1/38.5)<=2/cfg["nfft"]).mean()) if len(frequencies) else None
    spec = x[:,pick]
    for metric in ("peak_fraction","bandwidth","harmonic2","harmonic3","background_frequency_fraction"):
      values[f"resolved_{metric}_mean"] = float(spec[...,SPECTRAL.index(metric)][resolved].mean()) \
        if resolved.any() else None
    k = psd_0[:,i].sum(1).mean(0)
    values["pooled_power_peak_period"] = float(1/freq[k[1:].argmax()+1])
    values["edge_mean_pose_distance"] = describe(data["edge_statistics"][:,i,0],draw)
    values["edge_dynamic_similarity"] = describe(data["edge_statistics"][:,i,1],draw)
    values["edge_active_origin_fraction"] = float(data["edge_statistics"][:,i,2].mean())
    values["full_16D_recurrence"] = {
      str(l):describe(data["recurrence"][:,pick,j].mean(1),draw)
      for j,l in enumerate(cfg["recurrence_lags"])
    }
    for mode in ("dynamic","pooled","early","half1","half2"):
      v = eig(data[f"{mode}_{i}"])
      r,p = profile(v)
      values[f"{mode}_PR_one_organism"] = describe(p,draw)
      values[f"{mode}_PC123"] = describe(r[:,:3].sum(1),draw)
    c = summed[:,pick].sum((0,1))
    num = counts[:,pick].sum((0,1))
    values["channel_angle_abs_corr"] = np.divide(c,num,out=np.zeros_like(c),where=num>0).tolist()
    values["channel_angle_counts"] = num.tolist()
    c = pc_sum[:,pick].sum((0,1))
    num = pc_n[:,pick].sum((0,1))
    values["pc1_angle_abs_corr"] = np.divide(c,num,out=np.zeros_like(c),where=num>0).tolist()
    values["pc1_angle_counts"] = num.tolist()
    regions[name] = values
  mean_site = data["mean"].mean(0,dtype=np.float64)
  center = data["mean"]-mean_site
  covariance_between = np.einsum("bni,bnj->ij",center,center)/(n*len(region))
  ensemble = data["pca_dynamic"].mean(0,dtype=np.float64)+covariance_between
  ensemble_pooled = ensemble+(mean_site-mean_site.mean(0)).T@(mean_site-mean_site.mean(0))/len(region)
  train = data["pca_dynamic"]
  scalar = {}
  for key,c in (("anatomy_centered",ensemble),("global_centered",ensemble_pooled),
                ("dynamic_first_half_seeds",train[:max(1,n//2)].mean(0)),
                ("dynamic_last_half_seeds",train[n//2:].mean(0))):
    components,p = profile(eig(c))
    scalar[key] = {"PR":float(p),"variance_fraction":components.tolist()}
  for key in ("pca_dynamic","pca_pooled"):
    components,p = profile(eig(data[key]))
    scalar[f"{key}_over_organisms"] = {"PR":describe(p,draw),
                                       "variance_fraction":components.mean(0).tolist()}
  regions_cov = []
  for i in range(4):
    mask = region==i
    d = center[:,mask]
    c = data[f"dynamic_{i}"].mean(0,dtype=np.float64)+np.einsum("bni,bnj->ij",d,d)/(n*mask.sum())
    components,p = profile(eig(c))
    regions_cov.append(c)
    regions[REGIONS[i]]["ensemble_anatomy_PR"] = float(p)
    regions[REGIONS[i]]["ensemble_anatomy_variance_fraction"] = components.tolist()
  spatial = {}
  for j,line in enumerate(geo["lines"]):
    edges = int((line>=0).sum())-1
    a = laglines[:,j,:,:edges]
    strongest = a.max(1)
    delay = a.argmax(1)-12
    spatial[LINES[j]] = {
      "lags_median_by_edge":[float(np.median(delay[:,i][strongest[:,i]>.25]))
                             if (strongest[:,i]>.25).any() else None for i in range(edges)],
      "lag_support_fraction_by_edge":(strongest>.25).mean(0).tolist(),
      "mean_strength":float(strongest.mean()),
      "positive_lag_fraction":float(((delay>0)&(strongest>.25)).sum()/max(1,(strongest>.25).sum())),
      "negative_lag_fraction":float(((delay<0)&(strongest>.25)).sum()/max(1,(strongest>.25).sum())),
    }
  fts = dict(zip(ACTIVITY,activity.mean(0).T))
  fts.update(zip(("omega","abs_omega","gradient","laplacian"),data["correlates"].mean(0).T))
  fts["abs_mean_state"] = np.linalg.norm(mean_site,axis=1)
  fts["cell_PR"] = np.mean(np.where(active,pr,0),axis=0)/active.mean(0).clip(min=1/n)
  _,v = np.linalg.eigh(ensemble_pooled)
  for j in range(3):
    fts[f"mean_state_PC{j+1}"] = (mean_site-mean_site.mean(0))@v[:,-j-1]
  pulse_report = {}
  for p,rate in zip((90,180),sensitivity):
    subset = {"all":np.ones(576,bool),"d_le_3":geo["distance"]<=3,"rim":region==1}
    association = {key:{name:rho(values[mask],rate[mask]) for name,values in fts.items()}
                   for key,mask in subset.items()}
    groups = (("rim_sensitive",(region==1)&(rate>0)),("rim_robust",(region==1)&(rate==0)),
              ("F",region==0),("far",region==3))
    compare = {}
    for name,mask in groups:
      if mask.any():
        compare[name] = {"n":int(mask.sum()),"means":{key:float(z[mask].mean()) for key,z in fts.items()}}
    pulse_report[str(p)] = {"correlations":association,"groups":compare}
  k = x[...,0].mean(0).argmax(1)
  sample_mean, sample_std = data["mean"].mean(0),np.sqrt(data["var"].mean(0))
  var_share = (activity[...,1]**2).sum(0)/np.maximum((activity[...,0]**2).sum(0),1e-24)
  step_share = (activity[...,4]**2).sum(0)/np.maximum((activity[...,3]**2).sum(0),1e-24)
  zphase = (data["angles"][...,7]*np.exp(1j*data["angles"][...,6])).mean(0)
  np.savez_compressed(run/"plot_data.npz",**fts,mean=sample_mean,std=sample_std,
                      angles=data["angles"].mean(0),phase=np.angle(zphase),phase_R=np.abs(zphase),
                      activity=activity.mean(0),frequency_cohort=np.where(psi,dominant,np.nan),
                      spectral_peak_channel=k,spectral_mean=x.mean(0),sensitivity=sensitivity,
                      power=psd_0.mean(0),acf_total=acf_0.sum(0),acf_count=valid_count.sum(0),
                      pca_ensemble=ensemble,ensemble_pooled=ensemble_pooled,anatomy_mean=mean_site,
                      regional_cov=np.stack(regions_cov),organism_cov=data["pca_pooled"][0],
                      cell_pr=pr,cell_active=active,laglines=laglines.mean(0),
                      parallel_variance_map=var_share,parallel_step_map=step_share)
  report = {"n":n,"excluded":cohort["excluded"],"first_exact":[int(min(trace_errors)),
            float(np.median(trace_errors)),int(max(trace_errors))],
            "readout_norm":float(np.linalg.norm(geo["readout"][:16])),
            "readout_weights":geo["readout"][:16].tolist(),"readout_bias":float(geo["readout"][16]),
            "regions":regions,"pca_ensemble":scalar,"spatial":spatial,"task6":pulse_report,
            "task6_maps_sha256":hashlib.sha256((task6/"maps.npz").read_bytes()).hexdigest(),"bootstrap_seed":BOOT}
  report["far_depth"] = {
    str(d): {"activity":float(activity[:,geo["distance"]==d,0].mean()),
             "step":float(activity[:,geo["distance"]==d,3].mean()),
             "active_fraction":float(active[:,geo["distance"]==d].mean())}
    for d in range(8,int(geo["distance"].max())+1)
  }
  report["full_grid_recurrence"] = {
    str(l):describe(np.sqrt((data["recurrence"][...,i]**2).mean(1)),draw)
    for i,l in enumerate(cfg["recurrence_lags"])
  }
  report["full_grid_example_PCA"] = full_grid_pca(run,cfg)
  write_json(run/"summary.json",report)
  print(f"Verified and analyzed {n} complete histories.")


if __name__=="__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run",type=Path)
  parser.add_argument("--task6",type=Path,default=Path("../6_Angle_Sensitivity/runs/main_v1"))
  args = parser.parse_args()
  summary(args.run,args.task6)
