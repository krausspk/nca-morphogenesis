"""Aggregate the sensitivity sweep and quantify descriptive spatial associations."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import torch

from core import NEIGHBORS, N, geometry, move
from experiment import NAMES, FEATURES, PULSES, load_model, write_json
from model import TAU


BOOT_SEED = 65741
REGIONS = ("J","rim","middle","far")
METRICS = ("loss_probability","median_first_error","maximum_error_mean","recovered_given_error",
           "final_exact","integrated_error_mean","mean_soft_iou","mean_minimum_soft_iou",
           "recovered_all")


def load(run,horizon=None):
  c = json.loads((run/"config.json").read_text())
  e = json.loads((run/"layout.json").read_text())
  end = c["follow"] if horizon is None else horizon
  eligible = np.asarray(e["eligible_ids"])
  sites = np.asarray(e["relative_sites"])
  data = []
  for pulse in PULSES:
    parts = []
    for f in sorted(run.glob(f"pulse_{pulse}_*.npz")):
      with np.load(f) as raw:
        parts.append(raw[f"t{end}"])
    data.append(np.concatenate(parts).reshape(len(sites),len(eligible),len(NAMES)))
  return c,e,sites,eligible,np.stack(data)


def ranks(values):
  sorted_indices = np.argsort(values)
  sorted_values = values[sorted_indices]
  cuts = np.r_[0,np.flatnonzero(sorted_values[1:]!=sorted_values[:-1])+1,len(values)]
  result = np.empty(len(values),dtype=float)
  for start,stop in zip(cuts[:-1],cuts[1:]):
    result[sorted_indices[start:stop]] = 0.5*(start+stop-1)
  return result


def rho(x,y):
  if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:
    return None
  return float(np.corrcoef(ranks(x),ranks(y))[0,1])


def population_region(raw, mask, bootstrap):
  selected = raw[mask]
  loss = selected[...,0]>=0
  individual = loss.mean(0)
  errors = selected[...,1]
  return {
    "sites": int(mask.sum()),"loss_probability": float(loss.mean()),
    "loss_count": int(loss.sum()),"branches":int(loss.size),
    "loss_ci95_seed_bootstrap": np.quantile(individual[bootstrap].mean(1),[.025,.975]).tolist(),
    "final_exact": float((errors==0).mean()),"final_at_most_two": float((errors<=2).mean()),
    "mean_max_error": float(selected[...,2].mean()),"mean_integrated_error": float(selected[...,3].mean()),
    "mean_soft_iou": float(selected[...,5].mean()),"mean_minimum_soft_iou": float(selected[...,6].mean()),
  }


@torch.inference_mode()
def first_step_response(h,theta,positions):
  """Each cell's first h update only uses its own angle and the old h field."""
  torch.set_num_threads(2)
  model = load_model("cpu")
  maps = []
  for start in range(0,len(positions),32):
    pos = positions[start:start+32]
    state = torch.from_numpy(h[start:start+32])
    angle = torch.from_numpy(theta[start:start+32])
    baseline,_ = model.step(state,angle)
    aligned = move(np.broadcast_to(np.arange(N),(len(pos),N)),pos)
    pair = []
    for pulse in PULSES:
      shifted = (angle+pulse*np.pi/180).remainder(TAU)
      alternative,_ = model.step(state,shifted)
      response = (alternative-baseline).square().mean(3).sqrt().flatten(1)
      if start==0:
        # A one-cell pulse gives the same h response at that cell and zero
        # at other cells on the first update.
        local = angle.clone().flatten(1)
        local[:,0] = shifted.flatten(1)[:,0]
        isolated,_ = model.step(state,local.reshape_as(angle))
        torch.testing.assert_close(isolated[:,0,0],alternative[:,0,0],atol=0,rtol=0)
        torch.testing.assert_close(isolated.flatten(1,2)[:,1:],baseline.flatten(1,2)[:,1:],
                                   atol=0,rtol=0)
      pair.append(response.gather(1,torch.as_tensor(aligned)).numpy())
    maps.append(np.stack(pair,axis=1))
  return np.concatenate(maps).mean(0)


def analyze(run):
  config,layout,sites,eligible,raw = load(run)
  assert len(sites)==N and (run/"completed").exists()
  assert raw.shape==(2,N,len(eligible),7) and np.isfinite(raw).all()
  with np.load(run/"anchors.npz") as f:
    np.testing.assert_array_equal(np.flatnonzero(f["eligible"]),eligible)
    assert (f["errors"][eligible,0]==0).all()
    ordered = f["maps"][eligible]
    assert np.isfinite(ordered).all()
    response = first_step_response(f["h"][eligible],f["theta"][eligible],f["pos"][eligible])
  dist,regions,_,_,_ = geometry()
  regions["middle"] = (dist>=2)&(dist<8)
  features = dict(zip(FEATURES,ordered.mean(0)))
  for concentration, phase, name in (("angle_R","angle_mean","angle"),("phase_R","phase_mean","relative_phase")):
    z = (ordered[:,FEATURES.index(concentration)]*np.exp(1j*ordered[:,FEATURES.index(phase)])).mean(0)
    features[f"{name}_cos_weighted"] = z.real
    features[f"{name}_sin_weighted"] = z.imag
    features[f"{name}_pooled_R"] = abs(z)
    features[f"{name}_pooled_mean"] = np.angle(z)
  features["angle_dispersion"] = 1-features["angle_R"]
  features["distance"] = dist
  affected = raw[...,0]>=0
  n_loss = affected.sum(2)
  recovered = raw[...,4]>=0
  assert (raw[...,0][affected]<=config["follow"]).all()
  assert (raw[...,4][recovered]>raw[...,0][recovered]).all() and not (recovered&~affected).any()
  assert np.array_equal(raw[...,2]>0, affected) and (raw[...,2]>=raw[...,1]).all()
  assert (raw[...,3]>=raw[...,2]).all() and (raw[...,5]+1e-5>=raw[...,6]).all()
  with warnings.catch_warnings():
    warnings.filterwarnings("ignore",message="All-NaN slice encountered")
    median = np.nanmedian(np.where(affected,raw[...,0],np.nan),axis=2)
  maps = dict(zip(METRICS,(affected.mean(2),median,raw[...,2].mean(2),
                          np.divide(recovered.sum(2),n_loss,out=np.full_like(median,np.nan),where=n_loss>0),
                          (raw[...,1]==0).mean(2),raw[...,3].mean(2),raw[...,5].mean(2),raw[...,6].mean(2),
                          recovered.mean(2))))
  np.savez_compressed(run/"maps.npz",**maps,**features,first_step_response=response,loss_count=n_loss,
                      censored_count=len(eligible)-n_loss)
  rng = np.random.default_rng(BOOT_SEED)
  draws = rng.integers(0,len(eligible),(2000,len(eligible)))
  selected_features = ("distance","omega","abs_omega","angle_dispersion","gradient","laplacian",
                       "angle_cos_weighted","angle_sin_weighted","relative_phase_cos_weighted",
                       "relative_phase_sin_weighted")
  output = {"n":len(eligible),"excluded_ids":layout["excluded_ids"],
            "control_continuous":layout["control_continuous"],"horizon":config["follow"],
            "bootstrap_seed":BOOT_SEED,"pulses":{}}
  for i,pulse in enumerate(PULSES):
    sensitivity = maps["loss_probability"][i]
    spatial_sets = dict(all=np.ones(N,bool), d_le_3=dist<=3,J=regions["J"],rim=regions["rim"])
    order = np.lexsort((np.arange(N),-maps["maximum_error_mean"][i],-sensitivity))
    top = []
    for site in order[:8]:
      neighbors = np.unique(np.r_[NEIGHBORS[:,site],np.where(NEIGHBORS==site)[1]])
      registered = raw[:,site,:,0]>=0
      first_recovered = raw[:,site,:,4]>=0
      top.append({
        "relative": [int(x) for x in divmod(int(site),24)],"site": int(site),"distance":int(dist[site]),
        "loss_per_pulse": registered.sum(1).tolist(),"neighbors": neighbors.tolist(),
        "neighbor_losses_per_pulse": n_loss[:,neighbors].tolist(),
        "first_recovered_per_pulse": first_recovered.sum(1).tolist(),
        "final_exact_per_pulse": (raw[:,site,:,1]==0).sum(1).tolist(),
        "features": {key:float(features[key][site]) for key in FEATURES
                     if key not in ("angle_mean","phase_mean")},
        "first_step_response_per_pulse": response[:,site].tolist(),
        "example_id_per_pulse": [int(eligible[np.flatnonzero(row)[0]]) if row.any() else None
                                  for row in registered],
      })
    grouped = {}
    for feature in ("abs_omega","gradient","laplacian","angle_dispersion"):
      local = features[feature][dist<=3]
      local_sensitivity = sensitivity[dist<=3]
      edges = np.quantile(local,[.25,.5,.75])
      labels = np.digitize(local,edges)
      grouped[feature] = [
        {"sites":int((labels==b).sum()),"mean_loss":float(local_sensitivity[labels==b].mean())}
        for b in range(4) if (labels==b).any()
      ]
    output["pulses"][str(pulse)] = {
      "total_loss": int(affected[i].sum()),"affected_sites":int((sensitivity>0).sum()),
      "total_recovered":int(recovered[i].sum()),"total_final_exact":int((raw[i,...,1]==0).sum()),
      "maximum_observed_error":int(raw[i,...,2].max()),
      "first_error_max":int(raw[i,...,0].max()),
      "first_recovery_max":int(raw[i,...,4].max()),
      "regions": {name:population_region(raw[i],regions[name],draws) for name in REGIONS},
      "spearman": {key:{name:rho(features[name][mask],sensitivity[mask])
                        for name in selected_features} for key,mask in spatial_sets.items()},
      "response_spearman": {key:rho(response[i,mask],sensitivity[mask])
                            for key,mask in spatial_sets.items()},
      "local_feature_quartiles":grouped,"highest_loss_sites":top,
    }
  write_json(run/"summary.json",output)
  print(f"Verified and summarized {len(raw)*len(sites)*len(eligible)} branches.")


def pilot(run):
  _,layout,sites,eligible,short = load(run,512)
  _,_,_,_,long = load(run,1024)
  print(f"Pilot: {len(eligible)} eligible, {len(sites)} sites; paired control exact: {layout['control_continuous']}")
  output = {}
  for i,pulse in enumerate(PULSES):
    a,b = short[i], long[i]
    record = {
      "branches":int(np.prod(a.shape[:2])),"loss_short":int((a[...,0]>=0).sum()),
      "loss_long":int((b[...,0]>=0).sum()),"recovery_short":int((a[...,4]>=0).sum()),
      "recovery_long":int((b[...,4]>=0).sum()),"end_exact_short":int((a[...,1]==0).sum()),
      "end_exact_long":int((b[...,1]==0).sum()),"last_first_error":int(b[...,0].max()),
      "last_first_recovery":int(b[...,4].max()),
    }
    output[str(pulse)] = record
    print(pulse,record)
  write_json(run/"horizon_comparison.json",output)


if __name__=="__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run",type=Path)
  parser.add_argument("--pilot",action="store_true")
  args = parser.parse_args()
  (pilot if args.pilot else analyze)(args.run)
