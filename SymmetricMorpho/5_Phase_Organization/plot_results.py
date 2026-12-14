"""Rebuild phase maps and intervention figures from saved arrays."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.collections import LineCollection
import numpy as np

from analysis import DWELL, TOLERANCE
from core import DISTANCE, N
from model import SIZE


NAMES = {"far": "Fern", "rim": "Am J", "random": "Zufälliger Hintergrund"}
COLORS = {"far": "#197b80", "rim": "#ab442d", "random": "#65549a"}
STYLES = {90: "--", 180: "-"}


def outline(ax, mask, color="white"):
  lines = []
  for r,c in zip(*np.nonzero(mask)):
    for dr,dc,edge in (
      (-1,0,[(c-.5,r-.5),(c+.5,r-.5)]), (1,0,[(c-.5,r+.5),(c+.5,r+.5)]),
      (0,-1,[(c-.5,r-.5),(c-.5,r+.5)]), (0,1,[(c+.5,r-.5),(c+.5,r+.5)]),
    ):
      if not mask[(r+dr)%SIZE,(c+dc)%SIZE]:
        lines.append(edge)
  ax.add_collection(LineCollection(lines,colors="#1c2032",linewidths=2.0))
  ax.add_collection(LineCollection(lines,colors=color,linewidths=0.85))


def save(figure, path):
  figure.savefig(path,dpi=180)
  plt.close(figure)


def phase_figure(run, control, start=0):
  centered = (12,12)
  mask = np.roll(control["j_distance"]==0,centered,(0,1))
  roll = lambda name: np.roll(control[name][start], centered, (0,1))
  phi,R = roll("phi"),roll("R")
  turns, excursion = roll("net_turns"),roll("excursion_turns")
  rotation = np.select(
    [turns<=-1,excursion<1,turns>=1],[0,1,3],default=2
  )
  cyc = plt.get_cmap("twilight").copy()
  cyc.set_bad("#c3c3c3")
  categoric = ListedColormap(("#375f91","#bbbdbf","#e1c77c","#a43e31"))
  fig,axes = plt.subplots(2,3,figsize=(12.5,8),constrained_layout=True)
  speed = roll("omega")
  scale = max(.16,float(np.abs(speed).max()))
  specs = [
    ("Relative mittlere Phase φ",np.ma.masked_where(R<.5,phi),cyc,-np.pi,np.pi,"rad"),
    ("Phasenbindung R",R,"viridis",0,1,""),
    ("Mittlere Winkelgeschwindigkeit",speed,"coolwarm",-scale,scale,"rad/Schritt"),
    ("Streuung der Winkelschritte",roll("omega_sd"),"magma",0,None,"rad/Schritt"),
    ("Entfaltete Nettoumdrehungen",turns,"viridis",None,None,"Umdrehungen"),
    ("Rotationssinn und Auslenkung",rotation,categoric,-.5,3.5,""),
  ]
  for i,(ax,(title,z,cmap,low,high,label)) in enumerate(zip(axes.flat,specs)):
    image = ax.imshow(z,cmap=cmap,vmin=low,vmax=high,interpolation="nearest")
    outline(ax,mask)
    ax.set_title(title,fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    bar = fig.colorbar(image,ax=ax,shrink=.81,label=label)
    if i==0:
      bar.set_ticks([-np.pi,0,np.pi])
      bar.set_ticklabels(["−π","0","π"])
      row,col = divmod(int(control["reference"]),SIZE)
      ax.plot((col+12)%SIZE,(row+12)%SIZE,"wo",markeredgecolor="#222",markersize=4)
    if i==5:
      bar.set_ticks([0,1,2,3])
      bar.set_ticklabels(["−", "< 1 Umlauf","wechselnd","+"])
  fig.suptitle("Phasenstruktur im ersten Kontrolllauf · graue Phase bei R < 0,5",fontsize=15)
  save(fig,run/"phase_maps.png")


def group_arrays(data,group,degrees,key):
  return np.concatenate([data[f"{group}_{repeat}_{degrees}"][key] for repeat in (1,2)])


def outcomes(run,control,data,settings):
  t = np.arange(settings["follow"]+1)
  fig,axes = plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
  curves, panels = plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
  cols = [(0,"Absoluter Fehler im Störfeld"),(1,"Fehler nach globaler Phasenkorrektur"),
          (2,"Fehler der Phasendifferenz an Patchkanten"),(7,"Restfehler im fernen Hintergrund")]
  for group in NAMES:
    for deg in (90,180):
      label = f"{NAMES[group]} · {deg}°"
      styles = dict(color=COLORS[group],linestyle=STYLES[deg],label=label,linewidth=1.5)
      times = group_arrays(data,group,deg,"values")
      for ax,(k,title) in zip(panels.flat,cols):
        ax.plot(t,times[...,k].mean(0),**styles)
        ax.set(ylabel="Mittlerer Fehler (rad)",title=title,xlabel="Schritte nach Eingriff")
      e = group_arrays(data,group,deg,"errors")
      exact = e==0
      q = group_arrays(data,group,deg,"soft_iou")
      f = group_arrays(data,group,deg,"first_relative")
      axes[0,0].plot(t,np.logical_and.accumulate(exact,axis=1).mean(0),**styles)
      axes[0,1].plot(t,exact.mean(0),**styles)
      axes[1,0].plot(t,q.mean(0),**styles)
      axes[1,1].plot(t,((f[:,None]>=0)&(f[:,None]<=t)).mean(0),**styles)
  e = control["errors"][control["eligible"],settings["anchor"]:settings["anchor"]+len(t)]
  q = control["soft_iou"][control["eligible"],settings["anchor"]:settings["anchor"]+len(t)]
  for ax,series in zip(axes.flat, (np.logical_and.accumulate(e==0,axis=1).mean(0),
                                  (e==0).mean(0),q.mean(0),np.ones(len(t)))):
    ax.plot(t,series,color="#222329",linewidth=1,label="Kontrolle / SHAM")
  for ax,title in zip(axes.flat,("Seit Eingriff pixelgenau","Momentan pixelgenau","Mittlere Soft-IoU",
                                "Erste relative Rückkehr über 64 Schritte")):
    ax.set(title=title,xlabel="Schritte nach Eingriff")
  for ax in (*axes.flat,*panels.flat):
    ax.grid(axis="y",alpha=.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
  axes[0,0].legend(frameon=False,fontsize=7,loc="best")
  panels[0,0].legend(frameon=False,fontsize=7,loc="best")
  save(fig,run/"paired_shape.png")
  save(curves,run/"paired_phase.png")


def spread_figure(run,control,data):
  fig,axes = plt.subplots(2,3,figsize=(13,7.4),constrained_layout=True)
  for j,group in enumerate(NAMES):
    case = data[f"{group}_1_180"]
    field = case["example_field"]
    patch = case["example_patch"]
    distance = DISTANCE[patch].min(0)
    r = np.stack([field[:,distance==d].mean(1) for d in range(distance.max()+1)])
    view = min(256,len(field)-1)
    img = axes[0,j].imshow(r[:,:view+1],origin="lower",aspect="auto",cmap="magma",vmin=0,vmax=np.pi,
                          extent=(-.5,view+.5,-.5,r.shape[0]-.5))
    axes[0,j].set(xlabel="Schritte nach Eingriff",ylabel="Torusabstand zum Patch",title=NAMES[group])
    fig.colorbar(img,ax=axes[0,j],shrink=.8,label="Phasenfehler (rad)")
    exceeded = field>TOLERANCE
    last = np.max(np.where(exceeded,np.arange(len(field))[:,None],-1),axis=0)+1
    recover = np.ma.masked_where(len(field)-last<DWELL,last).reshape(SIZE,SIZE)
    row,col = divmod(int(case["example_pos"]),SIZE)
    centered = (12-row,12-col)
    relative_j = control["j_distance"]==0
    patch_map = np.isin(np.arange(N),patch).reshape(SIZE,SIZE)
    palette = plt.get_cmap("viridis").copy()
    palette.set_bad("#c9c9c9")
    end = np.roll(recover,centered,(0,1))
    img = axes[1,j].imshow(end,cmap=palette,vmin=0,vmax=len(field)-1,interpolation="nearest")
    outline(axes[1,j],np.roll(relative_j,(12,12),(0,1)))
    outline(axes[1,j],np.roll(patch_map,centered,(0,1)),color="#ff763f")
    axes[1,j].set_xticks([])
    axes[1,j].set_yticks([])
    fig.colorbar(img,ax=axes[1,j],shrink=.8,label="Beginn der anhaltenden Rückkehr")
  fig.suptitle("Erster gepaarter Start · 180° · graue Zellen ohne anhaltende Rückkehr",fontsize=14)
  save(fig,run/"space_time_recovery.png")


def main(run):
  settings = json.loads((run/"config.json").read_text())
  with np.load(run/"control.npz") as stream:
    control = dict(stream)
  phase_figure(run,control)
  data = {}
  for region in NAMES:
    for repeat in (1,2):
      for degrees in (90,180):
        tag = f"{region}_{repeat}_{degrees}"
        with np.load(run/f"{tag}.npz") as stream:
          data[tag] = dict(stream)
  outcomes(run,control,data,settings)
  spread_figure(run,control,data)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run",type=Path)
  main(parser.parse_args().run)
