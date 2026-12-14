"""Replay paired examples at the strongest positions and one recovery example."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

from analyze import load
from core import move, N
from experiment import PULSES, load_model, write_json
from model import SIZE, TAU
from plot_results import outline
from targets import offsets, targets


def ordering(raw):
  return np.lexsort((np.arange(N),-raw[...,2].mean(1),-(raw[...,0]>=0).sum(1)))


def cases(raw,eligible):
  chosen = []
  for i,pulse in enumerate(PULSES):
    order = ordering(raw[i])
    site = order[0]
    indices = np.flatnonzero(raw[i,site,:,0]>=0)
    if len(indices):
      chosen.append((i,int(site),int(eligible[indices[0]]),"Höchste Ausfallrate"))
  i = 1
  for site in ordering(raw[i]):
    indices = np.flatnonzero(raw[i,site,:,1]>0)
    other = next((int(eligible[j]) for j in indices
                  if all(key[:3]!=(i,site,int(eligible[j])) for key in chosen)),None)
    if other is not None:
      chosen.append((i,int(site),other,"Fehler am Testende"))
      break
  return chosen


@torch.no_grad()
def replay(model,anchors,site,source,pulse,horizon,device):
  seed = anchors["pos"][source]
  h = torch.as_tensor(anchors["h"][source:source+1],device=device).repeat(2,1,1,1)
  theta = torch.as_tensor(anchors["theta"][source:source+1],device=device).repeat(2,1,1)
  row,col = np.unravel_index(move(np.array([[site]]),np.array([seed]))[0,0],(SIZE,SIZE))
  theta[1,row,col] = (theta[1,row,col]+pulse*np.pi/180).remainder(TAU)
  target = targets(torch.tensor([seed],device=device),offsets(device),1)[0,0].bool()
  target_cpu = target.cpu().numpy()
  pixels = []
  for t in range(horizon+1):
    pixels.append(model.logits(h).sigmoid().cpu().numpy())
    if t<horizon:
      h,theta = model.step(h,theta)
  pixels = np.stack(pixels,axis=1)
  error = np.count_nonzero((pixels>=.5)!=target_cpu,axis=(2,3))
  soft = (pixels*target_cpu).sum((2,3))/(21+(pixels*~target_cpu).sum((2,3)))
  return pixels,error,soft,target_cpu,int(seed)


def draw(output,entries):
  fig,axes = plt.subplots(len(entries),7,figsize=(16,2.7*len(entries)+.6),
                          constrained_layout=True,squeeze=False)
  for row,entry in enumerate(entries):
    error, quality, pixels, times, mask, impulse, tag = entry
    axes[row,0].plot(error[0],color="#657681",label="Kontrolle")
    axes[row,0].plot(error[1],color="#b05429",label=tag)
    axes[row,0].set(xlabel="Schritte nach Impuls",ylabel="Pixelfehler",ylim=(-.2,max(1.2,error.max()+.3)))
    axes[row,0].legend(fontsize=7,frameon=False)
    axes[row,0].grid(axis="y",alpha=.2)
    peak = int(error[1].argmax())
    columns = [(0,peak)] + [(1,t) for t in times]
    for j,(condition,t) in enumerate(columns):
      ax = axes[row,j+1]
      ax.imshow(pixels[condition,t],cmap="gray_r",vmin=0,vmax=1,interpolation="nearest")
      outline(ax,mask,"#5c8ba0",.8)
      r,c = impulse
      if condition:
        ax.add_patch(Rectangle((c-.5,r-.5),1,1,fill=False,edgecolor="#ec5029",linewidth=1.6))
      title = f"+{t} · {error[1,t]} Fehler" if condition else f"Kontrolle bei +{t}"
      ax.set(xlim=(4.5,18.5),ylim=(18.5,4.5),xticks=[],yticks=[],title=title)
    for ax in axes[row,len(columns)+1:]:
      ax.set_axis_off()
  fig.suptitle("Gepaarte Fortsetzungen · Zielkontur blau, gestörte Zelle orange",fontsize=14)
  fig.savefig(output,dpi=170)
  plt.close(fig)


def main(run,device):
  torch.set_num_threads(2)
  config,_,_,eligible,raw = load(run)
  model = load_model(device)
  entries,report = [],[]
  with np.load(run/"anchors.npz") as source:
    anchors = dict(source)
  for i,site,seed,label in cases(raw,eligible):
    pixels,error,quality,target,position = replay(model,anchors,site,seed,PULSES[i],config["follow"],device)
    expected = raw[i,site,np.flatnonzero(eligible==seed)[0]]
    # Different batch sizes/devices can change late rounding. Record whether
    # the replay reproduces the discrete metrics of the exhaustive sweep.
    fail = np.flatnonzero(error[1]>0)
    first = int(fail[0]) if len(fail) else -1
    recovery = np.flatnonzero((error[1]==0)&(np.arange(error.shape[1])>first)) if first>=0 else []
    recovered = int(recovery[0]) if len(recovery) else -1
    agreement = np.array_equal([first,error[1,-1],error[1].max(),error[1,1:].sum(),recovered],expected[:5])
    shift = tuple(12-x for x in divmod(position,SIZE))
    r,c = divmod(site,SIZE)
    impulse = ((r+12)%SIZE,(c+12)%SIZE)
    image = np.roll(pixels,shift,(-2,-1))
    mask = np.roll(target,shift,(0,1))
    times = sorted({0, first if first>=0 else 1, int(error[1].argmax()),
                    recovered if recovered>=0 else error.shape[1]//2,error.shape[1]-1})
    entries.append((error,quality,image,times,mask,impulse,f"{label} +{PULSES[i]}°"))
    report.append({"pulse":PULSES[i],"relative_site":site,"source":seed,"first_error":first,
                   "first_recovery":recovered,"discrete_sweep_match":bool(agreement)})
    np.savez_compressed(run/f"example_{len(entries)}.npz",error=error,soft_iou=quality,
                        frames=image[:,times],times=times,relative_site=site,source=seed)
  if entries:
    draw(run/"paired_examples.png",entries)
  write_json(run/"examples.json",report)


if __name__=="__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run",type=Path)
  parser.add_argument("--device",default="cpu")
  args = parser.parse_args()
  main(args.run,args.device)
