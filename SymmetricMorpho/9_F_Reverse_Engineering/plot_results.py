"""Generate the seven primary figures and detailed channel maps."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LogNorm
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np

from experiment import REGIONS, LINES


COLORS = ("#274f83","#b45135","#426f64","#9397a3")
CELLS = (502,552,68,478,2,250)
LABELS = ("Oberer Balken","Mittlerer Balken","Schaft","Rand",
          "Umgebung","Ferner Hintergrund")


def close(fig,run,name):
  fig.savefig(run/name,dpi=160)
  plt.close(fig)


def aligned(a):
  return np.roll(a.reshape(24,24),(12,12),(0,1))


def outline(ax,mask):
  lines = []
  for r,c in zip(*np.nonzero(mask)):
    for dr,dc,line in (
      (-1,0,[(c-.5,r-.5),(c+.5,r-.5)]),(1,0,[(c-.5,r+.5),(c+.5,r+.5)]),
      (0,-1,[(c-.5,r-.5),(c-.5,r+.5)]),(0,1,[(c+.5,r-.5),(c+.5,r+.5)]),
    ):
      if not mask[(r+dr)%24,(c+dc)%24]:
        lines.append(line)
  ax.add_collection(LineCollection(lines,colors="#202326",linewidths=1.9))
  ax.add_collection(LineCollection(lines,colors="white",linewidths=.75))


def raster(ax,values,geo,**kw):
  image = ax.imshow(aligned(values),interpolation="nearest",**kw)
  outline(ax,aligned(geo["region"]==0))
  ax.set_xticks([])
  ax.set_yticks([])
  return image


def activity_maps(run,data,geo):
  fig,axes = plt.subplots(2,4,figsize=(13,6.6),constrained_layout=True)
  a = data["activity"]
  values = (
    (a[:,0],"Zeitliche 16D-Variabilität",True),(a[:,3],"16D-Schrittänderung",True),
    (a[:,6],"Mittlere 16D-Norm",False),(a[:,7],"Früh–spät-Abstand",True),
    (data["parallel_variance_map"],"Variabilität parallel zum Readout",False),
    (data["parallel_step_map"],"Schrittenergie parallel zum Readout",False),
    (a[:,9],"Logit-Standardabweichung",True),(a[:,10],"Sigmoid-Standardabweichung",True),
  )
  for ax,(x,name,log) in zip(axes.flat,values):
    style = {"norm":LogNorm(1e-7,max(2e-7,float(x.max())))} if log else {}
    image = raster(ax,np.maximum(x,1e-7) if log else x,geo,cmap="viridis",**style)
    ax.set_title(name,fontsize=10)
    fig.colorbar(image,ax=ax,shrink=.76)
  fig.suptitle("Interne Bewegung bei pixelgenau stabiler Form",fontsize=15)
  close(fig,run,"01_h_activity_maps.png")
  for key,name in (("mean","Zeitmittel"),("std","Zeitliche Standardabweichung")):
    fig,axes = plt.subplots(4,4,figsize=(10,9),constrained_layout=True)
    matrix = data[key]
    scale = max(.001,float(np.abs(matrix).max()))
    for k,ax in enumerate(axes.flat):
      image = raster(ax,matrix[:,k],geo,cmap="coolwarm" if key=="mean" else "magma",
                     vmin=-scale if key=="mean" else 0,vmax=scale)
      ax.set_title(f"h{k+1}",fontsize=9)
    fig.colorbar(image,ax=list(axes.flat),shrink=.8,label=name)
    close(fig,run,f"01_channels_{key}.png")


def traces(run,examples,geo,mature):
  fig,axes = plt.subplots(len(CELLS),4,figsize=(13.5,12),constrained_layout=True)
  palette = plt.get_cmap("tab20")
  for i,site in enumerate(CELLS):
    example = examples[i%len(examples)]
    h,a = example["h"],example["theta"]
    lo = mature-int(example["start"])
    sl = slice(lo,lo+180)
    t = np.arange(mature,mature+len(h[sl]))
    x = h[sl,site]
    b = a[sl,site]
    z = x@geo["readout"][:16]+geo["readout"][16]
    for k in range(16):
      axes[i,0].plot(t,x[:,k]-x[:,k].mean(),color=palette(k),linewidth=.85,label=str(k+1))
    for group in np.split(np.arange(len(b)),np.flatnonzero(np.abs(np.diff(b))>np.pi)+1):
      axes[i,1].plot(t[group],b[group]/np.pi,color="#29507b",linewidth=1)
    axes[i,1].plot(t,np.sin(b),color="#b65a40",linewidth=1)
    axes[i,2].plot(t,z,color="#29507b")
    axes[i,3].plot(t,(z>=0).astype(int),color="#29507b")
    axes[i,3].set(ylim=(-.15,1.15),yticks=[0,1])
    r,c = ((s+12)%24-12 for s in divmod(site,24))
    axes[i,0].set_ylabel(f"{LABELS[i]}\n({r}, {c}) · Start {int(example['source'])}",fontsize=8)
    for ax in axes[i]:
      ax.grid(alpha=.13)
  for ax,title in zip(axes[0],("16 Kanäle, zeitlich zentriert","θ/π (blau), sin θ (rot)",
                              "Readout-Logit","Binärer Pixel")):
    ax.set_title(title,fontsize=10)
  axes[0,0].legend(title="h-Kanal",ncol=8,fontsize=6,title_fontsize=7,frameon=False,
                   loc="lower center",bbox_to_anchor=(.5,1.12))
  for ax in axes[-1]:
    ax.set_xlabel("Automatenschritt")
  close(fig,run,"02_cell_traces.png")


def spectral(run,data,geo,cfg):
  fig,axes = plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
  freq = np.fft.rfftfreq(cfg["nfft"])
  for i,name in enumerate(REGIONS):
    p = data["power"][i].mean(0)/(geo["region"]==i).sum()
    axes[0,0].semilogy(freq[1:],np.maximum(p[1:],1e-19),label=name,color=COLORS[i])
    acf = data["acf_total"][i].sum(0)/max(1,data["acf_count"][i].sum())
    axes[0,1].plot(cfg["lags"],acf,color=COLORS[i],marker=".",label=name)
  far_period = json.loads((run/"summary.json").read_text(encoding="utf-8"))["regions"]["Fern"]["angles"]["rotor_median_period_from_speed"]
  axes[0,0].axvline(1/far_period,color="#28303b",alpha=.5,linestyle="--")
  axes[0,0].set(xlim=(0,.13),xlabel="Frequenz (1/Schritt)",ylabel="Mittlere Leistung pro Bin",
                title=f"Hann-Spektren · gestrichelt: Winkelperiode fern ({far_period:.1f})")
  axes[0,0].legend(frameon=False,fontsize=8)
  axes[0,1].set(xlabel="Verzögerung (Schritte)",ylabel="Autokorrelation",
                title="Autokorrelation aktiver Kanäle")
  k = data["spectral_peak_channel"]
  n = np.arange(576)
  metrics = data["spectral_mean"][n,k]
  p = data["frequency_cohort"][:,n,k]
  masked_mean = np.nansum(p,axis=0)/np.maximum(np.isfinite(p).sum(0),1)
  masked_mean[np.isfinite(p).mean(0)<.5] = np.nan
  style = plt.get_cmap("viridis").copy()
  style.set_bad("#c7c9cb")
  im = raster(axes[1,0],masked_mean,geo,cmap=style,vmin=.005,vmax=.08)
  axes[1,0].set_title("Frequenz des stärksten Kanals\nGrau bei <50 % aufgelösten Läufen",fontsize=10)
  fig.colorbar(im,ax=axes[1,0],shrink=.78,label="1/Schritt")
  im = raster(axes[1,1],np.maximum(metrics[:,0],1e-7),geo,cmap="magma",
              norm=LogNorm(1e-7,max(2e-7,float(metrics[:,0].max()))))
  axes[1,1].set_title("Amplitude des stärksten Kanals",fontsize=10)
  fig.colorbar(im,ax=axes[1,1],shrink=.78,label="Detrendete Standardabweichung")
  close(fig,run,"03_power_spectra.png")


def axes3(c):
  return np.linalg.eigh(c.astype(np.float64))[1][:,-3:][:,::-1]


def pca(run,examples,data,summary,cfg):
  fig = plt.figure(figsize=(13,7.7),constrained_layout=True)
  master = fig.add_gridspec(2,3)
  begin = cfg["mature"]-int(examples[0]["start"])
  h = examples[0]["h"][begin:]
  site = 502
  x = h[:,site]
  transforms = (axes3(np.cov(x,rowvar=False)),axes3(data["organism_cov"]),
                axes3(data["pca_ensemble"]))
  for i,(basis,title) in enumerate(zip(transforms,(
      "Eine Zelle · lokales Zeitmittel","Ein Organismus · globaler Fit",
      "Ensemble · anatomisch zentriert",
  ))):
    ax = fig.add_subplot(master[0,i],projection="3d")
    for j,example in enumerate(examples):
      series = example["h"][begin:,site]
      offset = series.mean(0) if i<2 else data["anatomy_mean"][site]
      z = (series-offset)@basis
      t = np.arange(min(324,len(z)))
      scatter = ax.scatter(*z[t].T,c=t+cfg["mature"],cmap="viridis",s=5,marker="." if j==0 else "x")
    for label,axis in zip(("PC1","PC2","PC3"),(ax.set_xlabel,ax.set_ylabel,ax.set_zlabel)):
      axis(label,fontsize=8)
    ax.set_title(title,fontsize=10)
  fig.colorbar(scatter,ax=fig.axes[:3],shrink=.66,label="Automatenschritt")
  ax = fig.add_subplot(master[1,0])
  for key,label in (("anatomy_centered","Seed-relativ"),("global_centered","Global"),
                    ("pca_dynamic_over_organisms","Dynamik pro Organismus")):
    power = summary["pca_ensemble"][key]["variance_fraction"]
    ax.plot(np.arange(1,17),np.cumsum(power),marker=".",label=label)
  ax.set(xlabel="Anzahl PCs",ylabel="Kumulierte Varianz",ylim=(.35,1.025))
  ax.legend(fontsize=8,frameon=False)
  ax = fig.add_subplot(master[1,1])
  for i,name in enumerate(REGIONS):
    d = summary["regions"][name]
    values = [d[f"{v}_PR_one_organism"]["mean"] for v in ("early","half1","half2")]
    ax.plot(values,marker="o",label=name,color=COLORS[i])
  ax.set(xticks=[0,1,2],xticklabels=["t=256–1024","Reif, Hälfte 1","Reif, Hälfte 2"],
         ylabel="Participation Ratio der Dynamik")
  ax.legend(fontsize=8,frameon=False)
  ax = fig.add_subplot(master[1,2])
  for i,name in enumerate(REGIONS):
    d = summary["regions"][name]["full_16D_recurrence"]
    ax.plot([int(t) for t in d],[v["mean"] for v in d.values()],marker=".",label=name,color=COLORS[i])
  ax.set(xlabel="Zeitverzögerung (Schritte)",ylabel="Vollständiger 16D-RMS-Abstand",yscale="log")
  close(fig,run,"04_pca_trajectories.png")
  path = run/"full_grid_example_pca.npz"
  if path.is_file():
    with np.load(path) as raw:
      names = list(raw.files)
      fig = plt.figure(figsize=(5.3*len(names),4.6),constrained_layout=True)
      axes = []
      for index,name in enumerate(names,1):
        ax = fig.add_subplot(1,len(names),index,projection="3d")
        z = raw[name]
        scatter = ax.scatter(*z.T,c=cfg["mature"]+16*np.arange(len(z)),s=7,cmap="viridis")
        ax.set(xlabel="PC1",ylabel="PC2",zlabel="PC3",
               title=f"Start {int(name.rsplit('_',1)[1])} · PR {summary['full_grid_example_PCA'][name]['PR']:.2f}")
        axes.append(ax)
      fig.colorbar(scatter,ax=axes,label="Automatenschritt",shrink=.75)
      fig.suptitle("Zeit-PCA der vollständigen 9.216D-Gitterzustände",fontsize=14)
      close(fig,run,"04_full_grid_examples.png")


def spatial(run,examples,data,geo,cfg):
  fig,axes = plt.subplots(len(LINES),3,figsize=(11.5,11.5),constrained_layout=True)
  component = axes3(data["pca_ensemble"])[:,0]
  begin = cfg["mature"]-int(examples[0]["start"])
  h = examples[0]["h"][begin:begin+180]
  for j,(line,name) in enumerate(zip(geo["lines"],LINES)):
    line = line[line>=0]
    x = h[:,line]-h[:,line].mean(0)
    modes = (x[:,:,np.mean(x*x,axis=(0,1)).argmax()], x@component,
             data["laglines"][j,:,:len(line)-1])
    for i,a in enumerate(modes):
      peak = max(1e-9,float(np.abs(a).max())) if i<2 else 1
      im = axes[j,i].imshow(a.T,origin="lower",aspect="auto",cmap="coolwarm",
                           vmin=-peak,vmax=peak,interpolation="nearest",
                           extent=(-.5,len(a)-.5,-.5,a.shape[1]-.5) if i<2 else (-12.5,12.5,-.5,a.shape[1]-.5))
      fig.colorbar(im,ax=axes[j,i],shrink=.8)
    axes[j,0].set_ylabel(name)
  names = ("Aktivster Kanal (Beispiel 0)","Ensemble-PC1 (Beispiel 0)",
           "Vektor-Kreuzkorrelation von Nachbarn")
  for i,name in enumerate(names):
    axes[0,i].set_title(name,fontsize=10)
    axes[-1,i].set_xlabel("Schritte nach t=1024" if i<2 else "Verzögerung (Schritte)")
  close(fig,run,"05_space_time.png")


def association(run,d,geo,cfg):
  fig,axes = plt.subplots(2,3,figsize=(11.5,6),constrained_layout=True)
  labels = ("cos θ","sin θ","Δθ")
  for i,label in enumerate(labels):
    ax = axes[0,i]
    for region,color in zip(REGIONS,COLORS):
      v = d["regions"][region]
      combined = np.asarray(v["channel_angle_abs_corr"])[:,i]
      pc = np.asarray(v["pc1_angle_abs_corr"])[:,i]
      ax.plot(cfg["coupling_lags"],np.where(np.asarray(v["channel_angle_counts"])[:,i]>0,combined,np.nan),
              color=color,marker=".",label=region)
      ax.plot(cfg["coupling_lags"],np.where(np.asarray(v["pc1_angle_counts"])[:,i]>0,pc,np.nan),
              linestyle=":",color=color)
    ax.set(xlabel="θ-Signal relativ zu h (Schritte)",ylabel="Mittleres |r|",title=label)
  axes[0,0].legend(fontsize=8,frameon=False)
  for i,label in enumerate(labels):
    a = data_for_coupling(run,i)
    palette = plt.get_cmap("viridis").copy()
    palette.set_bad("#c7c9cb")
    im = raster(axes[1,i],a,geo,cmap=palette,vmin=0,vmax=1)
    fig.colorbar(im,ax=axes[1,i],shrink=.75)
    axes[1,i].set_title(f"Mittleres |r| bei Verzögerung 0 · {label}",fontsize=10)
  fig.suptitle("Winkelbezug · gepunktet: PC1 allein · grau: unter der Aktivitätsschwelle",fontsize=13)
  close(fig,run,"06_angle_h_coupling.png")


def data_for_coupling(run,i):
  values,counts = np.zeros(576),np.zeros(576)
  for path in sorted(run.glob("stats_*.npz")):
    with np.load(path) as f:
      c = f["coupling"][:,:,3,:,i].astype(np.float32)
    accept = c!=2
    values += np.where(accept,np.abs(c),0).sum((0,2))
    counts += accept.sum((0,2))
  return np.divide(values,counts,out=np.full_like(values,np.nan),where=counts>0)


def hotspots(run,data,geo):
  fig,axes = plt.subplots(2,4,figsize=(13,6),constrained_layout=True)
  d = geo["distance"]
  keys = ("step","gradient","abs_omega")
  for i,pulse in enumerate((90,180)):
    rate = data["sensitivity"][i]
    im = raster(axes[i,0],rate,geo,cmap="magma",vmin=0,vmax=1)
    fig.colorbar(im,ax=axes[i,0],shrink=.8)
    axes[i,0].set_title(f"F · +{pulse}°",fontsize=10)
    for j,key in enumerate(keys,1):
      a = axes[i,j]
      for site_class,color in enumerate(COLORS):
        mask = (geo["region"]==site_class)&(d<=3)
        a.scatter(data[key][mask],rate[mask],s=12,c=color,alpha=.7,label=REGIONS[site_class])
      a.set(xlabel=("16D-Schritt-RMS","h-Gradient","Absoluter Winkelschritt")[j-1],
            ylabel="Wahrscheinlichkeit eines Fehlers",ylim=(-.04,1.04))
  axes[0,2].legend(fontsize=7,frameon=False)
  close(fig,run,"07_task6_hotspot_comparison.png")


def read(path):
  with np.load(path) as raw:
    return dict(raw)


def main(run):
  data = read(run/"plot_data.npz")
  geo = read(run/"geometry.npz")
  config = json.loads((run/"config.json").read_text())
  summary = json.loads((run/"summary.json").read_text())
  examples = [read(path) for path in sorted(run.glob("example_*.npz"))]
  activity_maps(run,data,geo)
  traces(run,examples,geo,config["mature"])
  spectral(run,data,geo,config)
  pca(run,examples,data,summary,config)
  spatial(run,examples,data,geo,config)
  association(run,summary,geo,config)
  hotspots(run,data,geo)


if __name__=="__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run",type=Path)
  main(parser.parse_args().run)
