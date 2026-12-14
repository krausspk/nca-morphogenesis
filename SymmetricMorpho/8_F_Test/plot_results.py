"""Show the learned F and the measured orientation dynamics."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from targets import GLYPH


def main(run):
  report = json.loads((run/"results.json").read_text())
  with np.load(run/"measurements.npz") as src, np.load(run/"example.npz") as clip:
    data,example = dict(src),dict(clip)
  mask = data["eligible"]
  if not mask.any():
    mask = np.ones(len(mask),dtype=bool)
  exact = data["errors"]==0
  state = data["speed"][mask].mean(0)
  direction = data["net_turns"][mask]
  balance = (direction>=1).mean(0)-(direction<=-1).mean(0)
  turns = data["excursion"][mask].mean(0)
  F = np.zeros((24,24),bool)
  F[8:16,8:16] = [[v=="1" for v in row] for row in GLYPH]
  fig,axes = plt.subplots(2,3,figsize=(11,7.3),constrained_layout=True)
  t = np.arange(exact.shape[1])
  axes[0,0].plot(t,exact.mean(0),label="Momentan exakt")
  axes[0,0].plot(t[32:],exact[:,32:].cumprod(1).mean(0),linestyle="--",
                 label="Durchgehend ab Schritt 32")
  axes[0,0].set(xlabel="Schritt",ylabel="Anteil",ylim=(-.03,1.03),title="Formerhaltung")
  axes[0,0].legend(frameon=False,fontsize=8)
  source = int(example.get("source",0))
  images = ((example["visible"][-1],f"Letztes Bild · Start {source}","gray_r",0,1),
            (turns,"Entfaltete Winkelspannweite","viridis",0,None),
            (state,"Mittlere Winkelgeschwindigkeit","coolwarm",-0.2,.2),
            (balance,"Anteil positiv minus negativ rotierend","coolwarm",-1,1))
  for ax,(x,title,cmap,lo,hi) in zip((axes[0,1],axes[0,2],axes[1,0],axes[1,1]),images):
    visual = np.roll(x.reshape(24,24),(12,12),(0,1))
    im = ax.imshow(visual,cmap=cmap,vmin=lo,vmax=hi,interpolation="nearest")
    if ax is not axes[0,1]:
      ax.contour(F,levels=[.5],colors="black",linewidths=1.6)
      ax.contour(F,levels=[.5],colors="white",linewidths=.7)
      fig.colorbar(im,ax=ax,shrink=.8,label="rad/Schritt" if ax is axes[1,0] else "")
    ax.set(xticks=[],yticks=[],title=title)
  positions = ((-4,-2,"Oberer Balken"),(-1,0,"Mittlerer Balken"),(2,-4,"Schaft"))
  ax = axes[1,2]
  for r,c,label in positions:
    series = example["theta"][:1000,(r%24)*24+c%24]
    ax.plot(report["window"]+np.arange(len(series)),np.sin(series),label=label)
  ax.set(title=f"Richtungsspuren · Start {source}",ylabel="sin θ",xlabel="Schritt",ylim=(-1.08,1.08))
  ax.legend(frameon=False,fontsize=8,ncol=2)
  fig.savefig(run/"F_Dynamik.png",dpi=170)
  plt.close(fig)
  probes = (*positions,(-4,-5,"Direkter Rand"),(9,10,"Ferner Hintergrund"))
  fig, axes = plt.subplots(len(probes),1,figsize=(9,8),constrained_layout=True)
  for i,(ax,(r,c,label)) in enumerate(zip(axes,probes)):
    limit = 1000 if i<3 else 166
    series = example["theta"][:limit,(r%24)*24+c%24]
    ax.plot(report["window"]+np.arange(len(series)),np.sin(series),color="#23688a")
    if i!=3:
      ax.set_ylim(-1.08,1.08)
    ax.set(title=f"{label} ({r}, {c})",ylabel="sin θ")
    ax.grid(alpha=.2)
  axes[-1].set_xlabel("Automatenschritt")
  fig.suptitle(f"Lokale Richtungsvektoren bei stabilem F · Start {source}")
  fig.savefig(run/"F_Winkelspuren.png",dpi=170)
  plt.close(fig)


if __name__=="__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("run",type=Path)
  main(parser.parse_args().run)
