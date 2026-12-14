"""Build the eight main figures from the archived measurements."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from plot_results import main as observation_figures, raster


ROOT = Path(__file__).resolve().parent
RUN = ROOT/"runs"


def read(path):
  return json.loads(path.read_text(encoding="utf-8"))


def save(fig,name):
  fig.savefig(ROOT/name,dpi=165,facecolor="white")
  plt.close(fig)


def combine(folder,name,files):
  images = []
  for source in files:
    with Image.open(folder/source) as image:
      image = image.convert("RGB")
      image.thumbnail((1800,1650),getattr(Image,"Resampling",Image).LANCZOS)
      images.append(image)
  width = max(im.width for im in images)
  canvas = Image.new("RGB",(width,sum(im.height for im in images)),"white")
  y = 0
  for image in images:
    canvas.paste(image,((width-image.width)//2,y))
    y += image.height
  canvas.save(ROOT/name)


def maps(geo):
  with np.load(RUN/"observation"/"plot_data.npz") as raw:
    data = dict(raw)
  angles = data["angles"]
  phase = np.ma.masked_where(data["phase_R"]<.5,data["phase"])
  plots = (
    ("h: zeitliche RMS-Streuung",data["variability"],"magma",{}),
    ("h: RMS-Schrittänderung",data["step"],"magma",{}),
    ("h: Readout-paralleler Varianzanteil",data["parallel_variance_map"],"viridis",{"vmin":0,"vmax":1}),
    ("θ: Netto-Umdrehungen",angles[:,3],"coolwarm",{}),
    ("θ: relative Phasenkohärenz",data["phase_R"],"viridis",{"vmin":0,"vmax":1}),
    ("θ: Phase zur Fernreferenz (R ≥ 0,5)",phase,"twilight",{"vmin":-np.pi,"vmax":np.pi}),
    ("Logit: zeitliche Standardabweichung",data["logit_sd"],"magma",{}),
    ("θ: Winkeländerung |Δθ| in rad/Schritt",angles[:,1],"magma",{}),
    ("θ: zirkuläre Varianz",1-angles[:,2],"viridis",{"vmin":0,"vmax":1}),
  )
  fig,axs = plt.subplots(3,3,figsize=(12,10),constrained_layout=True)
  for ax,(title,values,cmap,opts) in zip(axs.flat,plots):
    art = raster(ax,values,geo,cmap=cmap,**opts)
    ax.set_title(title,fontsize=10)
    fig.colorbar(art,ax=ax,shrink=.78)
  fig.suptitle("F · interne Aktivität und Orientierung · 256 Starts, t = 1024–4096")
  save(fig,"01_F_h_theta_maps.png")


def sensitivity(geo):
  columns = (("loss_probability","Je ein Fehler"),("median_first_error","Median der Latenz"),
    ("maximum_error_mean","Max. Pixelfehler, Ø"),("integrated_error_mean","Fehler × Schritte, Ø"),
    ("recovered_given_error","Erholt bei Fehler"),("final_exact","Ende exakt"),
    ("mean_soft_iou","Soft-IoU, Ø"),("mean_minimum_soft_iou","Min. Soft-IoU, Ø"))
  fig,axs = plt.subplots(4,4,figsize=(13,11),constrained_layout=True)
  with np.load(RUN/"sweep"/"maps.npz") as raw:
    for p,angle in enumerate((90,180)):
      for j,(key,title) in enumerate(columns):
        ax = axs[2*p+j//4,j%4]
        opts = {"vmin":0,"vmax":1} if key in ("loss_probability","recovered_given_error","final_exact") else {}
        image = raster(ax,raw[key][p],geo,cmap="viridis",**opts)
        ax.set_title(f"+{angle}° · {title}",fontsize=9)
        fig.colorbar(image,ax=ax,shrink=.74)
  fig.suptitle("Einzelzell-Winkelpulse bei t = 512 · 576 Orte × 32 Starts je Puls")
  save(fig,"05_F_theta_sensitivity.png")


def pool_angle(pulse,steps):
  totals = np.zeros((576,len(steps),13,3))
  counts = np.zeros(576)
  for path in sorted((RUN/"sweep").glob(f"pulse_{pulse}_*.npz")):
    with np.load(path) as raw:
      site,n = raw["response_site"].T
      np.add.at(totals,site,raw["response_sum"])
      np.add.at(counts,site,n)
  assert (counts==32).all()
  return totals/counts[:,None,None,None]


SIGNALS = ("h RMS / Kanal","zirkuläre |Δθ| [rad]","|ΔLogit|")


def radial(ax,arr,steps,title):
  finite_max = np.max(arr)
  im = ax.imshow(np.log10(np.maximum(arr.T,1e-9)),origin="lower",aspect="auto",
                 cmap="magma",vmin=max(-9,np.log10(max(finite_max,1e-8))-7))
  ax.set_xticks(range(len(steps)))
  ax.set_xticklabels(steps)
  ax.set_yticks((0,3,6,9,12))
  ax.set_yticklabels(("0","3","6","9","≥12"))
  ax.set_title(title,fontsize=10)
  ax.set_xlabel("Schritte nach Puls")
  ax.set_ylabel("Torusabstand")
  return im


def response(geo):
  cfg = read(RUN/"interventions"/"config.json")
  steps = cfg["response_times"]
  fig,axs = plt.subplots(2,5,figsize=(16,7),constrained_layout=True)
  with np.load(RUN/"sweep"/"maps.npz") as raw:
    hotspots = raw["loss_probability"].argmax(1)
  for p,degrees in enumerate((90,180)):
    response = pool_angle(degrees,steps)
    site = int(hotspots[p])
    ax = axs[p,0]
    im = raster(ax,response[:,0,0,0],geo,cmap="magma")
    ax.set_title(f"+{degrees}° · h nach 1 Update",fontsize=10)
    fig.colorbar(im,ax=ax,shrink=.75)
    for j,signal in enumerate(SIGNALS):
      ax = axs[p,j+1]
      im = radial(ax,response[site,:,:,j],steps,f"+{degrees}° · Ort {divmod(site,24)}\n{signal}")
      fig.colorbar(im,ax=ax,shrink=.75,label="log₁₀")
    with np.load(RUN/"interventions"/f"example_theta_{degrees}.npz") as raw:
      errors = ((raw["logits"]>=0)!=raw["target"]).reshape(len(raw["logits"]),2,-1).sum(-1)
    ax = axs[p,4]
    ax.plot(errors[:,1],label="Puls",color="#97623e")
    ax.plot(errors[:,0],label="Kontrolle",color="#354f76",linestyle="--")
    ax.set(xlabel="Schritte nach Puls",ylabel="Fehlpixel",title="Ein Hotspot-Beispiel")
    if errors[:,1].any():
      ax.set_xlim(0,min(len(errors)-1,80))
    ax.legend(fontsize=8,loc="upper right")
  fig.suptitle("Winkelpulse · räumliche Antwort relativ zur gepaarten Kontrolle")
  save(fig,"06_F_theta_pulse_h_response.png")


def hidden():
  folder = RUN/"interventions"
  report,cfg = read(folder/"results.json"),read(folder/"config.json")
  keys = [k for k in report if k.startswith(("hidden","extension"))]
  fig,axs = plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
  ax = axs[0,0]
  labels = [k.replace("hidden_","Pilot ").replace("extension_","Scan ").replace("_"," ×") for k in keys]
  hits = [report[k]["affected"] for k in keys]
  n = [report[k]["n"] for k in keys]
  bars = ax.barh(labels,np.array(hits)/n,color="#426f64")
  ax.bar_label(bars,[f"{x}/{y}" for x,y in zip(hits,n)],padding=3,fontsize=8)
  ax.set(xlim=(0,max(.08,max(np.array(hits)/n)*1.35)),xlabel="Anteil mit Formfehler",
         title="Morphologie nach h-Puls")
  ax.invert_yaxis()
  for j,ax in enumerate(axs[0,1:]):
    for mode,linestyle in (("random","-"),("pca","--")):
      path = folder/f"example_hidden_{mode}_4.npz"
      if path.exists():
        with np.load(path) as raw:
          if j==0:
            delta = raw["h"][:,1]-raw["h"][:,0]
            e = np.sqrt(np.mean(delta**2,axis=(1,2,3)))
          else:
            delta = raw["theta"][:,1]-raw["theta"][:,0]
            e = 1e6*np.mean(np.abs(np.arctan2(np.sin(delta),np.cos(delta))),axis=(1,2))
        ax.plot(e,label=mode,ls=linestyle)
    ax.legend(fontsize=8)
    ax.set(xlabel="Schritte nach Puls",ylabel=SIGNALS[0] if j==0 else "zirkuläre |Δθ| [µrad]",
           title="Gittermittel · Beispiel bei ×4")
  profiles = []
  for key in keys:
    with np.load(folder/f"{key}.npz") as raw:
      cohort = raw["response"].mean(1)
      site = int(np.argmax(cohort[:,0,0,0]))
      profiles.append((float(cohort[site,0,0,0]),key,int(raw["sites"][site,0]),cohort[site]))
  _,key,idx,arr = max(profiles,key=lambda row: row[0])
  for j,signal in enumerate(SIGNALS):
    ax = axs[1,j]
    im = radial(ax,arr[:,:,j],cfg["response_times"],signal)
    fig.colorbar(im,ax=ax,shrink=.75,label="log₁₀")
  fig.suptitle(f"Readout-orthogonale h-Pulse · Antwortprofil unten: {key}, Ort {divmod(idx,24)}")
  save(fig,"07_F_hidden_h_pulse.png")


def comparison():
  parent = ROOT.parent
  jp = read(parent/"5_Phase_Organization/runs/main_v1/results.json")
  jh = read(parent/"7_Hidden_State_Dynamics/runs/precision_v2/summary.json")
  jb = read(parent/"6_Angle_Sensitivity/runs/main_v1/summary.json")
  f = read(RUN/"observation"/"summary.json")
  fb = read(RUN/"sweep"/"summary.json")
  assert fb["horizon"]==jb["horizon"]==512
  rows = []
  mean = lambda stats,key: stats[key]["mean"]
  for fl,jl,bl in (("F","J","F"),("Rand","rim","rim"),("Fern","far","far")):
    fr,jr = f["regions"][fl],jh["regions"]["Rand" if jl=="rim" else "Fern" if jl=="far" else jl]
    a = fr["angles"]
    j = jp["regional_means"]
    jpulse = jb["pulses"]["180"]["regions"][jl]["loss_probability"]
    fpulse = fb["pulses"]["180"]["regions"][bl]["loss_probability"]
    rows.append(("Figur" if fl=="F" else fl,f'{mean(a,"positive"):.1%} / {mean(a,"negative"):.1%}',
      f'{j[jl+".fraction_positive_net_rotation"]:.1%} / {j[jl+".fraction_negative_net_rotation"]:.1%}',
      f'{mean(fr,"variability"):.4g} / {mean(jr,"variability"):.4g}',
      f'{fr["pooled_power_peak_period"]:.1f} / {jr["pooled_power_peak_period"]:.1f}',
      f'{mean(fr,"dynamic_PR_one_organism"):.2f} / {mean(jr,"dynamic_PR_one_organism"):.2f}',
      f'{fpulse:.2%} / {jpulse:.2%}'))
  fig,ax = plt.subplots(figsize=(13,3.8),constrained_layout=True)
  ax.axis("off")
  table = ax.table(cellText=rows,cellLoc="center",loc="center",
    colLabels=("Region","F: +θ / −θ","J: +θ / −θ","h-RMS\nF / J","h-Peakperiode\nF / J",
               "h-PR je Organismus\nF / J","+180° Fehlerquote\nF / J"))
  table.auto_set_font_size(False)
  table.set_fontsize(10)
  table.scale(1,2)
  for (row,col),cell in table.get_celld().items():
    cell.set_facecolor("#dfe9ed" if row==0 else ("#f2f5f6" if row%2 else "white"))
    cell.set_edgecolor("white")
  ax.set_title("Unabhängig trainierte F- und J-NCAs · gleiche reife Zeitfenster und Pulshorizonte",
               loc="left",fontsize=14)
  ax.text(0,.06,f"Beobachtung h: F n={f['n']}, J n={jh['n']}  ·  Winkelpulse: F n={fb['n']}, J n={jb['n']}  ·  +θ und −θ: mindestens eine Netto-Umdrehung",
          transform=ax.transAxes,fontsize=9)
  save(fig,"08_F_vs_J_comparison.png")


if __name__=="__main__":
  observation = RUN/"observation"
  observation_figures(observation)
  with np.load(observation/"geometry.npz") as f:
    geo = dict(f)
  maps(geo)
  combine(observation,"02_F_cell_traces_spectra.png",("02_cell_traces.png","03_power_spectra.png"))
  combine(observation,"03_F_pca_dynamics.png",("04_pca_trajectories.png","04_full_grid_examples.png"))
  combine(observation,"04_F_space_time_and_coupling.png",("05_space_time.png","06_angle_h_coupling.png"))
  sensitivity(geo)
  response(geo)
  hidden()
  comparison()

