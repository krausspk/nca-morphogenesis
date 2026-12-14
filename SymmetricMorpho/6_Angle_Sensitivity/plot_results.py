"""Draw sensitivity maps and descriptive associations for both pulse angles."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from experiment import PULSES
from model import SIZE


CENTER = (12,12)
REGIONS = {"J":"J","rim":"Direkter Außenrand","middle":"Weitere Umgebung","far":"Ferner Hintergrund"}
COLORS = {"J":"#224e86","rim":"#b05a29","middle":"#537f72","far":"#a9adb3"}


def centered(x):
  return np.roll(x.reshape(SIZE,SIZE),CENTER,(0,1))


def outline(ax,mask,color,linewidth):
  edges = []
  for r,c in zip(*np.nonzero(mask)):
    for dr,dc,line in (
      (-1,0,[(c-.5,r-.5),(c+.5,r-.5)]),(1,0,[(c-.5,r+.5),(c+.5,r+.5)]),
      (0,-1,[(c-.5,r-.5),(c-.5,r+.5)]),(0,1,[(c+.5,r-.5),(c+.5,r+.5)]),
    ):
      if not mask[(r+dr)%SIZE,(c+dc)%SIZE]:
        edges.append(line)
  ax.add_collection(LineCollection(edges,colors=color,linewidths=linewidth))


def mark(ax,dist):
  outline(ax,dist<=1,"#b4e1e1",.75)
  outline(ax,dist==0,"#151923",2.1)
  outline(ax,dist==0,"white",.85)


def maps(run,metrics,zoom=False):
  fig,axes = plt.subplots(2,5,figsize=(14,6.8 if not zoom else 6.4),constrained_layout=True)
  dist = centered(metrics["distance"])
  latency = float(np.nanmax(metrics["median_first_error"])) if np.isfinite(metrics["median_first_error"]).any() else 1
  size = max(1,float(metrics["maximum_error_mean"].max()))
  aspects = (
    ("loss_probability","Formverlust",1,"magma"),
    ("median_first_error","Median erster Fehler",latency,"viridis"),
    ("maximum_error_mean","Mittleres Fehlermaximum",size,"magma"),
    ("recovered_given_error","Erholung nach Fehler",1,"viridis"),
    ("final_exact","Am Ende exakt",1,"viridis"),
  )
  for column,(key,title,upper,palette) in enumerate(aspects):
    cmap = plt.get_cmap(palette).copy()
    cmap.set_bad("#c9cbce")
    for row,pulse in enumerate(PULSES):
      ax = axes[row,column]
      data = np.ma.masked_invalid(centered(metrics[key][row]))
      vmin = 1 if key=="median_first_error" and upper>1 else 0
      image = ax.imshow(data,cmap=cmap,vmin=vmin,vmax=upper,interpolation="nearest")
      mark(ax,dist)
      if zoom:
        ax.set(xlim=(4.5,18.5),ylim=(18.5,4.5))
      ax.set_xticks([])
      ax.set_yticks([])
      if row==0:
        ax.set_title(title,fontsize=10)
      if column==0:
        ax.set_ylabel(f"+{pulse}°", fontsize=12)
    fig.colorbar(image,ax=axes[:,column],orientation="horizontal",shrink=.85,pad=.02,
                 label="Schritte" if column==1 else ("Pixel" if column==2 else "Anteil"))
  fig.suptitle("Einzelzellimpulse · graue Felder ohne beobachteten Fehler",fontsize=14)
  fig.savefig(run/("sensitivity_zoom.png" if zoom else "sensitivity_maps.png"),dpi=180)
  plt.close(fig)


def correlates(run,data):
  fig,axes = plt.subplots(2,3,figsize=(11.2,7.2),constrained_layout=True,sharey=True)
  d = data["distance"]
  regions = {"J":d==0,"rim":d==1,"middle":(d>=2)&(d<8),"far":d>=8}
  for i,pulse in enumerate(PULSES):
    for ax,(feature,label) in zip(axes[i],(
        ("abs_omega","Mittlerer absoluter Winkelschritt (rad)"),
        ("gradient","Mittlere Gradientenstärke (RMS)"),
        ("angle_dispersion","Zirkuläre Winkelstreuung (1 − R)"),
    )):
      for name,mask in regions.items():
        ax.scatter(data[feature][mask],data["loss_probability"][i,mask],
                   color=COLORS[name],s=12,alpha=.68,label=REGIONS[name],linewidths=0)
      if feature=="gradient":
        ax.set_xscale("symlog",linthresh=1e-6)
      ax.set_xlabel(label,fontsize=9)
      ax.set_ylim(-.045,1.045)
      ax.grid(axis="y",alpha=.2)
      ax.spines["top"].set_visible(False)
      ax.spines["right"].set_visible(False)
    axes[i,0].set_ylabel(f"+{pulse}° · Wahrscheinlichkeit des Formverlusts",fontsize=9)
  axes[0,2].legend(fontsize=8,frameon=False)
  fig.suptitle("Räumliche Korrelationen der Einzelzell-Sensitivität",fontsize=14)
  fig.savefig(run/"mechanistic_correlates.png",dpi=180)
  plt.close(fig)


def main(run):
  with np.load(run/"maps.npz") as source:
    data = dict(source)
  maps(run,data)
  maps(run,data,zoom=True)
  correlates(run,data)


if __name__=="__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run",type=Path)
  main(parser.parse_args().run)
