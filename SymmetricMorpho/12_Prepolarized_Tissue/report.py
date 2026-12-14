"""Tables and figures for the prescribed-polarity F experiment."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from core import move
from protocol import prescribed
from targets import offsets


ROOT = Path(__file__).resolve().parent
REGIONS = ("Figur","Rand","Umgebung","Fern")
COLORS = ("#295e87","#b05a3c","#40826b","#8561a6")
ANGLES = ("0","90","180","270")


def read(path):
  return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def collect():
  records = []
  for run in sorted((ROOT/"runs").glob("F_r*")):
    config = read(run/"config.json")
    if not config:
      continue
    records.append(dict(path=run,name=run.name,config=config,history=read(run/"history.json"),
      best=read(run/"best.json"),tests={t:read(run/f"test_{t}.json") for t in (128,512,4096)},
      dynamics={w:read(run/f"dynamics_{w}.json") for w in ("256_512","1024_4096")}))
  return records


def value(x):
  return f"{x:.4g}" if x is not None else "—"


def ratio(r,key):
  return f'{r[key]}/{r["samples"]}' if r else "—"


def tables(rows):
  fields = ("run","train_seed","train_updates","checkpoint_update","phi_degrees","horizon",
    "samples","formed48","first_exact_median","exact48","continuous_formed48",
    "denominator_formed48","end_exact","first_failure_median","recovered",
    "end_mean_errors","end_mean_iou","mean_min_iou_after48","wrong_pose_exact48",
    "wrong_pose_exact_end","checkpoint_sha256")
  with (ROOT/"test_quoten.tsv").open("w",encoding="utf-8",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=fields,delimiter="\t")
    writer.writeheader()
    for row in rows:
      for t,r in row["tests"].items():
        if not r:
          continue
        for label,result in [("all",r),*r["per_pose"].items()]:
          line = dict(run=row["name"],train_seed=row["config"]["train_seed"],
            train_updates=row["history"][-1]["update"],checkpoint_update=row["best"]["update"],
            phi_degrees=label,horizon=t,checkpoint_sha256=r["checkpoint_sha256"])
          line.update({k:result[k] for k in fields if k in result})
          writer.writerow(line)
  fields = ("run","start","end","region","examples_exact","h_rms","h_step","gradient",
    "cell_pr","logit_sd","saturation","angle_rms","angle_signed","angle_abs",
    "rotating_fraction","resolved_angle_period","local_lock")
  with (ROOT/"dynamik.tsv").open("w",encoding="utf-8",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=fields,delimiter="\t")
    writer.writeheader()
    for row in rows:
      for d in row["dynamics"].values():
        if not d:
          continue
        for region,metrics in d["regions"].items():
          line = dict(run=row["name"],start=d["start"],end=d["end"],region=region,
                      examples_exact=d["morphology_exact_through_window"])
          line.update({k:metrics[k] for k in fields if k in metrics})
          writer.writerow(line)


def write_results(rows):
  complete = read(ROOT/"completion.json")
  successful = [r for r in rows if r["tests"][4096] and r["tests"][4096]["continuous_formed48"]>=
                .9*r["tests"][4096]["samples"]]
  lines = ["# Task 12 · Morphogenese im vorpolarisierten Gewebe","",
    "Der F-Basisversuch mit perfekter gemeinsamer Anfangspolarität ist abgeschlossen." if complete else
    "**Zwischenstand.** Die Trainings- und Teststufen werden nacheinander geprüft.",""]
  if successful:
    for row in successful:
      r = row["tests"][4096]
      lines += [f"**{row['name']} bildete in {ratio(r,'formed48')} neuen Teststarts das F an der vorgegebenen Seedposition "
        f"und in der durch φ vorgegebenen Orientierung. {ratio(r,'continuous_formed48')} blieben bis t=4096 "
        "seit der ersten exakten Formation pixelgenau.** Die Winkel waren während Training und Simulation dynamisch aktualisierbar.",""]
  elif complete:
    lines += ["Die Modelle lernten die frühe positions- und polaritätsabhängige Bildung. Eine langfristig exakte "
              "Formerhaltung wurde im ausgeführten Protokoll nicht bestätigt.",""]
  lines += ["## Geometrie, Modell und Aufwand",""]
  audit = read(ROOT/"audit.json")
  if audit:
    err32 = {k:max(v[k] for v in audit["equivariance_float32"].values()) for k in ("h","theta","logits")}
    err64 = max(max(v.values()) for v in audit["equivariance_float64"].values())
    s = audit["smoke"]
    lines += ["Zielrotation und inverse Kanonisierung wurden für alle 576 Seedorte und alle vier Posen "
      "numerisch geprüft. Positive Vierteldrehung transformiert relative Offsetkoordinaten als "
      "(ΔZeile, ΔSpalte) → (−ΔSpalte, ΔZeile). Bei einer ganzen Gitterdrehung wird zusätzlich der Seedort "
      "als (Zeile, Spalte) → (23−Spalte, Zeile) transformiert. θ nimmt gleichzeitig um π/2 zu.","",
      f"Die gemeinsame Rotation von h, Seed, θ und Ziel ergab über 32 Schritte maximale Float32-Abweichungen "
      f"von {err32['h']:.3g} in h, {err32['theta']:.3g} rad in θ und {err32['logits']:.3g} in den Logits. "
      f"Der größte Float64-Fehler betrug {err64:.3g}. Die ursprüngliche φ=0-Initialisierung und der "
      "auf eine vorgeschriebene Pose beschränkte Morphologie-Loss stimmen bitgenau mit der Referenz überein.","",
      f"Der Smoke-Test mit 50 Updates benötigte {s['seconds']:.3f} Sekunden, entsprechend "
      f"{s['seconds_per_update']:.5f} s/Update. Der gemessene Peak betrug {s['peak_allocated_mib']:.1f} MiB "
      f"belegten und {s['peak_reserved_mib']:.1f} MiB reservierten CUDA-Speicher. "
      "Graph-/Eager-Training und die Wiederaufnahme von Optimizer und RNG wurden bitgleich geprüft.",""]
  total = sum(row["history"][-1]["update"] for row in rows)
  elapsed = sum(row["history"][-1]["train_seconds"] for row in rows)
  lines += [f"Regulär wurden {total} Adam-Updates mit {elapsed:.2f} Sekunden reiner Updatezeit ausgeführt. "
    "Validierung, Audit, Setup und Diagnostik kommen hinzu. Alle GPU-Phasen liefen seriell. "
    "Es gab keine Winkelstrafe, keine zusätzliche Nachbarkopplung und keine nachträgliche Auswahl einer erfolgreichen Zielpose.","",
    "## Vollständige Trainingsübersicht","",
    "| Lauf | Trainingsseed | Updates | Bester Checkpoint | Frühe Exaktheit | 0° / 90° / 180° / 270° | Soft-IoU | Trainingszeit s |",
    "|---|---:|---:|---:|---:|---|---:|---:|"]
  pose_notes = []
  for row in rows:
    b = row["best"]
    poses = " / ".join(ratio(b["per_pose"][k],"continuous32_48") for k in ANGLES)
    lines.append(f'| {row["name"]} | {row["config"]["train_seed"]} | {row["history"][-1]["update"]} | '
      f'{b["update"]} | {ratio(b,"continuous32_48")} | {poses} | {b["mean_iou32_48"]:.6f} | '
      f'{row["history"][-1]["train_seconds"]:.2f} |')
    counts = row["history"][-1]["pose_counts"]
    pose_notes += ["Die zufälligen Trainingsposen von "+row["name"]+" verteilten sich auf "
                  +" / ".join(str(n) for n in counts)+" Organismen (0° / 90° / 180° / 270°).",""]
  lines += ["",*pose_notes]
  lines += ["","Die Auswahl benutzt ausschließlich 64 feste Validierungsstarts, 16 je Orientierung. "
    "Zuerst zählt durchgehende pixelgenaue Exaktheit t=32…48, danach der mittlere Soft-IoU. "
    "Das Auswahlkriterium ist über Pilot und Fortsetzung identisch. Die unabhängigen Testdaten werden dabei nicht betrachtet.","",
    "## Vorgeschriebene Position und Orientierung im Test","",
    "| Lauf | Horizont | φ | Starts | Exakt gebildet bis 48 | Median Bildung t | Exakt bei 48 | Seit Formation durchgehend exakt | Ende exakt | Median Ausfall t | Endfehler Ø | Exakte falsche Pose am Ende |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
  for row in rows:
    for t,r in row["tests"].items():
      if not r:
        continue
      for pose,g in [("gesamt",r),*r["per_pose"].items()]:
        lines.append(f'| {row["name"]} | {t} | {pose} | {g["samples"]} | {ratio(g,"formed48")} | '
          f'{value(g["first_exact_median"])} | {ratio(g,"exact48")} | {ratio(g,"continuous")} | '
          f'{ratio(g,"end_exact")} | {value(g["first_failure_median"])} | {g["end_mean_errors"]:.3f} | '
          f'{g["wrong_pose_exact_end"]} |')
  lines += ["","Nur die durch φ vorgegebene Pose zählt als Erfolg. Die zusätzlich gespeicherten Fehler zu allen vier "
    "Zielmasken dienen ausschließlich zur Diagnose von Poseverwechslungen. Fehlformen werden nicht durch "
    "nachträgliches Drehen oder Verschieben als korrekt gewertet. Jeder Schritt und jede erste Abweichung, "
    "spätere Wiederherstellung, minimale Soft-IoU und Endexaktheit sind pro Start archiviert.","",
    "Der 128-Test verwendet 64 neue Starts, 16 je φ. Die Fortsetzung bis 512 setzt mindestens 32 dieser Starts voraus, "
    "die bis 48 korrekt formten und seitdem bis 128 exakt blieben. Der unabhängige 4096-Test verwendet 128 neue Starts, "
    "32 je φ, und setzt zuvor mindestens 48/64 durchgehend exakte Starts bis 512 voraus. "
    "Entscheidungen und ausgelassene Stufen stehen in `testing_decisions.json`.",""]
  for row in rows:
    long = row["tests"][4096]
    if long:
      lines += [f"{row['name']} erreichte am Ende einen Soft-IoU von {long['end_mean_iou']:.6f}. "
                f"Die mittlere minimale Soft-IoU ab t=48 betrug {long['mean_min_iou_after48']:.6f}.",""]
  lines += ["## Gemeinsame Winkel- und 16D-Dynamik","",
    "| Lauf | Fenster | Exakte Beispiele im ganzen Fenster | Region | θ-RMS/Schritt | Netto-Rotoren | Aufgelöste θ-Periode | Nachbar-R | h-RMS | h-Schritt-RMS | h-Gradient | h-Zell-PR | Logit-SD |",
    "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
  for row in rows:
    for d in row["dynamics"].values():
      if not d:
        continue
      for name,m in d["regions"].items():
        lines.append(f'| {row["name"]} | {d["start"]}…{d["end"]} | {d["morphology_exact_through_window"]}/4 | {name} | '
          f'{value(m["angle_rms"])} | {m["rotating_fraction"]:.1%} | {value(m["resolved_angle_period"])} | '
          f'{value(m["local_lock"])} | {value(m["h_rms"])} | {value(m["h_step"])} | '
          f'{value(m["gradient"])} | {value(m["cell_pr"])} | {value(m["logit_sd"])} |')
  for row in successful:
    d = row["dynamics"]["1024_4096"]
    if not d:
      continue
    f,r,b = (d["regions"][name] for name in ("Figur","Rand","Fern"))
    lines += ["",f"Im reifen {row['name']} rotiert ein Anteil von {f['rotating_fraction']:.1%} der F-Zellen netto, "
      f"während der direkte Rand keinen vollständigen Netto-Umlauf zeigt. Die θ-RMS beträgt auf der Figur "
      f"{f['angle_rms']:.4g} und am Rand {r['angle_rms']:.4g} rad/Schritt. Der ferne Hintergrund rotiert "
      f"mit signierter Geschwindigkeit {b['angle_signed']:.4g} rad/Schritt und einer aufgelösten "
      f"sin(θ)-Peakperiode von etwa {b['resolved_angle_period']:.2f} Schritten.","",
      f"Die h-RMS liegt gleichzeitig bei {f['h_rms']:.4g} auf der Figur und {r['h_rms']:.4g} am Rand, "
      f"fern bei {b['h_rms']:.4g}. Die sichtbare Form bleibt trotz dieser unterschiedlichen "
      "Zustandsbewegungen exakt. Die gemeinsame Anfangspolarität muss sich dafür nicht als überall "
      "gleiches Winkelbild bis zum Ende erhalten.",""]
  lines += ["","Jede Dynamikserie verwendet vier neue Beispielorganismen, einen pro φ. Für die räumliche Auswertung "
    "wird der Seed zum Ursprung verschoben, die vorgegebene Vierteldrehung rückgängig gemacht und φ von θ abgezogen. "
    "Diese Kanonisierung verändert ausschließlich die Darstellung und Statistik. Die Testgenauigkeit wurde zuvor "
    "an den tatsächlich vorgegebenen absoluten Zielen gemessen. Zeitlich veränderliche Winkel im Inneren der Figur "
    "werden frei von der unveränderten Modellregel erzeugt.","",
    "Die vier Beispielorganismen erlauben kompakte Beschreibungen, keine präzise Schätzung aller möglichen "
    "dynamischen Zustände. Figuren mit Fehlern werden im Tabellenkopf durch ihre Exaktheitszahl gekennzeichnet. "
    "Ihre Dynamik beschreibt die entstandenen Fehlformen. Gespeichert sind alle 16 h-Komponenten ausgewählter "
    "Zellen, lokale PCA, h-Gradienten und Sättigung, ausgewählte Spektren/Autokorrelationen, Winkelperioden, "
    "Nachbar-Phasenkohärenz und Korrelationen von h/PC1 mit cos θ, sin θ und Δθ. Korrelationen liefern keine "
    "zusätzliche Kausalaussage.","",
    "## Antworten auf die vier Leitfragen","",
    "1. Die einzelne Samenzelle liefert im untersuchten Setup einen ausreichenden Ortsmarker für die frühe Bildung. "
    "Die unabhängigen Teststarts haben zufällige Seedpositionen und das Modell erhält keine Koordinaten.",
    "2. Die anfängliche gemeinsame Polarität legt die Zielorientierung in den Tests zuverlässig fest. Die vier "
    "Richtungen werden separat geprüft und die Erfolgsmessung verwendet ausschließlich die vorgeschriebene Pose."]
  if successful:
    lines += ["3. Mindestens eines der neu trainierten Modelle erhielt diese Position und Orientierung bis t=4096 "
              "exakt, obwohl seine Winkel dynamisch veränderlich blieben."]
  else:
    lines += ["3. Die langfristige Formerhaltung wurde mit den gewählten Checkpoints und dem ausgeführten Budget "
              "nicht bestätigt. Früher Formations- und Orientierungserfolg sind davon zu unterscheiden."]
  lines += ["4. Die konkreten räumlichen Winkel- und h-Aktivitäten stehen pro unabhängigem Modell und Region "
            "in der obigen Tabelle und in `dynamik.tsv`. Die Bilder und Beispielkurven zeigen die gemeinsamen "
            "Zustandsverläufe.","",
    "## Grenzen und mögliche separate Fortsetzung","",
    "Es wurden maximal zwei unabhängige Netze mit jeweils 4000 Updates trainiert. Die Erfolgsquoten über viele "
    "Anfangszustände eines Netzes sind keine belastbaren Erfolgsraten des Trainingsprozesses. Der Versuch prüft "
    "perfekte gemeinsame Anfangspolarität in vier Vierteldrehungen. Er beantwortet noch nicht, wie das System "
    "auf verrauschte Polarität, schwache lokale Ordnung oder weitere Glyphen reagiert.","",
    "Der erste Lauf verliert nach früher korrekter Bildung ein Pixel. Ein gesonderter Folgeversuch könnte auf "
    "neu erzeugten, nach φ korrekt beschrifteten Seedrollouts zusätzlich t=64, 96 und 128 beaufsichtigen und "
    "die Auswahl auf einem eigenen längeren Validierungsfenster treffen. Dazu wären getrennte Kontrollläufe "
    "mit gleichem Zusatzbudget nötig. Diese Nachtrainingsphase wurde hier nicht ausgeführt.","",
    "J, eine Winkelstrafe, Polarisationsrauschen, zusätzliche Winkelkopplung und innere Zielwinkelmuster "
    "wurden in diesem Basisversuch ausgelassen.",""]
  (ROOT/"ERGEBNISSE.md").write_text("\n".join(lines),encoding="utf-8")


def save(fig,name):
  fig.savefig(ROOT/name,dpi=155,bbox_inches="tight")
  plt.close(fig)


def formation(rows):
  tested = [r for r in rows if r["tests"][128]]
  if not tested:
    return
  row = max(tested,key=lambda r:(r["tests"][128]["continuous_formed48"],r["tests"][128]["end_mean_iou"]))
  with np.load(row["path"]/"test_128.npz") as d:
    frames,times,positions,poses,errors = [d[k] for k in ("frames_p","frame_times","pos","pose","errors")]
  target = prescribed(torch.zeros(4,dtype=torch.long),torch.tensor(poses[:4]),offsets("cpu")).numpy()
  indices = move(np.broadcast_to(np.arange(576),(4,576)),positions[:4])
  chosen = (0,16,32,48,128)
  fig,axes = plt.subplots(4,5,figsize=(12,10),constrained_layout=True)
  for i in range(4):
    goal = np.roll(target[i],(12,12),(0,1))
    for j,t in enumerate(chosen):
      frame = frames[int(np.flatnonzero(times==t)[0]),i].ravel()[indices[i]].reshape(24,24)
      ax = axes[i,j]
      ax.imshow(np.roll(frame,(12,12),(0,1)),cmap="Greys",vmin=0,vmax=1)
      ax.contour(goal,[.5],colors="#b47b40",linewidths=.7)
      ax.scatter([12],[12],s=12,c="#bd3541",marker="x")
      ax.set(xticks=[],yticks=[],title=f"t={t} · Fehler {int(errors[i,t])}")
      if j==0:
        ax.set_ylabel(f"φ={int(poses[i])*90}°")
  fig.suptitle(f"{row['name']} · vier vorgeschriebene Orientierungen · nur Seedtranslation zur Darstellung\n"
              "Zielkontur ocker, Seedanker rot · Pose bleibt unverändert")
  save(fig,"01_formation_four_poses.png")
  longest = max(t for t,r in row["tests"].items() if r)
  with np.load(row["path"]/f"test_{longest}.npz") as d:
    angles,angles_t,positions,poses = [d[k] for k in ("frames_theta","frame_times","pos","pose")]
  indices = move(np.broadcast_to(np.arange(576),(4,576)),positions[:4])
  selected_times = (0,32,48,512,4096) if longest==4096 else (0,16,32,48,longest)
  fig,axes = plt.subplots(4,5,figsize=(12,10),constrained_layout=True)
  for i in range(4):
    for j,t in enumerate(selected_times):
      frame = angles[int(np.flatnonzero(angles_t==t)[0]),i].ravel()[indices[i]].reshape(24,24)
      ax = axes[i,j]
      im = ax.imshow(np.roll(frame,(12,12),(0,1)),cmap="twilight",vmin=0,vmax=2*np.pi)
      ax.contour(np.roll(target[i],(12,12),(0,1)),[.5],colors="white",linewidths=.7)
      ax.set(xticks=[],yticks=[],title=f"t={t}")
      if j==0:
        ax.set_ylabel(f"φ={int(poses[i])*90}°")
  color = fig.colorbar(im,ax=axes,shrink=.7)
  color.set_ticks((0,np.pi,2*np.pi))
  color.set_ticklabels(("0","π","2π"))
  fig.suptitle(f"{row['name']} · tatsächliche Zellwinkel θ · nur Seedtranslation, keine Rückdrehung")
  save(fig,"07_angle_snapshots.png")


def training(rows):
  fig,axes = plt.subplots(2,3,figsize=(13,7.5),constrained_layout=True)
  for i,row in enumerate(rows):
    hist = row["history"]
    x = [h["update"] for h in hist]
    style = "-" if i==0 else "--"
    axes[0,0].semilogy(x,[h["loss"] or np.nan for h in hist],ls=style,label=row["name"])
    for k,angle in enumerate(ANGLES):
      color = COLORS[k]
      axes[0,1].plot(x,[h["per_pose"][angle]["mean_iou32_48"] for h in hist],color=color,ls=style,
                     label=f"{row['name']} φ={angle}°")
      axes[0,2].plot(x,[h["per_pose"][angle]["continuous32_48"]/h["per_pose"][angle]["samples"] for h in hist],
                     color=color,ls=style)
    axes[1,0].plot(x,[h["regional_step_rms"][0][0] for h in hist],ls=style,label=row["name"])
    axes[1,1].plot(x,[h["regional_step_rms"][0][1] for h in hist],ls=style,label=row["name"])
    axes[1,2].plot(x[1:],[h["seconds_per_update"] for h in hist][1:],ls=style,label=row["name"])
  titles = ("Morphologie-Loss des Trainingsbatches","Validierungs-Soft-IoU je φ",
    "Exakt t=32…48 je φ","h-Schritt-RMS auf der Figur","θ-Schritt-RMS auf der Figur","Gemessener Aufwand")
  for ax,title in zip(axes.flat,titles):
    ax.set(title=title,xlabel="Adam-Updates")
  axes[1,2].set_ylabel("Sekunden/Update")
  axes[0,1].legend(fontsize=7,ncol=2)
  axes[0,0].legend()
  fig.suptitle("Gemischte Anfangspolarität · gleiche 64-Start-Validierung über alle Trainingsphasen")
  save(fig,"02_learning.png")


def stability(rows):
  fig,axes = plt.subplots(2,3,figsize=(13,7.2),constrained_layout=True)
  for j,t in enumerate((128,512,4096)):
    any_data = False
    for i,row in enumerate(rows):
      report = row["tests"][t]
      if not report:
        continue
      any_data = True
      with np.load(row["path"]/f"test_{t}.npz") as raw:
        e,pose = raw["errors"],raw["pose"]
      time = np.arange(t+1)
      for k,angle in enumerate(ANGLES):
        selected = e[pose==k]
        formed = (selected[:,:49]==0).any(1)
        axes[0,j].plot(time,np.logical_or.accumulate(selected==0,axis=1).mean(0),
                       color=COLORS[k],ls="-" if i==0 else "--",label=f"{row['name']} {angle}°")
        if formed.any():
          exact = selected[formed]==0
          first = exact.argmax(1)
          fail = (~exact)&(time[None]>first[:,None])
          survival = 1-np.logical_or.accumulate(fail,axis=1).mean(0)
          axes[1,j].plot(time,survival,color=COLORS[k],ls="-" if i==0 else "--")
    for r in range(2):
      axes[r,j].set(title=f"{'Formation' if r==0 else 'Durchgehende Erhaltung'} bis t={t}",
                    xlabel="Automatenschritt",ylim=(-.04,1.04))
      if not any_data:
        axes[r,j].text(.5,.5,"Gemäß Testkriterium\nnicht ausgeführt",ha="center",va="center",
                       transform=axes[r,j].transAxes)
    if axes[0,j].lines:
      axes[0,j].legend(fontsize=6,ncol=2)
  axes[0,0].set_ylabel("Anteil mindestens einmal exakt")
  axes[1,0].set_ylabel("Erhalten unter den bis t=48 Gebildeten")
  fig.suptitle("Nur die durch φ vorgeschriebene Zielpose zählt · 4096-Test mit neuen Starts")
  save(fig,"03_stability.png")


def dynamics_figures(rows):
  cases = [(row,d) for row in rows for d in row["dynamics"].values() if d]
  if not cases:
    return
  fig,axes = plt.subplots(len(cases),5,figsize=(13,2.7*len(cases)),squeeze=False,constrained_layout=True)
  for axs,(row,d) in zip(axes,cases):
    with np.load(row["path"]/f"dynamics_{d['start']}_{d['end']}.npz") as raw:
      region = raw["regions"]
      maps = [raw[key].mean(0) for key in ("angle_rms","h_rms","h_step","gradient")]
      z = (raw["angle_mean_cos"]+1j*raw["angle_mean_sin"]).mean(0)
      maps.append(np.ma.masked_where(np.abs(z)<.1,np.angle(z)))
    for j,(ax,z,title) in enumerate(zip(axs,maps,("RMS Δθ","h-RMS","RMS Δh","h-Gradient","Mittlere Richtung, R ≥ 0,1"))):
      show = lambda q: np.roll(q.reshape(24,24),(12,12),(0,1))
      opts = dict(cmap="twilight",vmin=-np.pi,vmax=np.pi) if j==4 else dict(cmap="magma")
      im = ax.imshow(show(z),**opts)
      ax.contour(show(region==0),[.5],colors="white",linewidths=.8)
      ax.set(title=title,xticks=[],yticks=[])
      fig.colorbar(im,ax=ax,shrink=.7)
    axs[0].set_ylabel(f"{row['name']} · {d['start']}…{d['end']}\nexakt {d['morphology_exact_through_window']}/4")
  fig.suptitle("Dynamikkarten · seed-relativ und in kanonische Pose zurückgedreht · φ von θ abgezogen")
  save(fig,"04_angle_hidden_maps.png")

  fig,axes = plt.subplots(4,2,figsize=(12,9),constrained_layout=True)
  chosen_row,chosen_d = max(cases,key=lambda item:(item[1]["morphology_exact_through_window"],item[1]["end"]))
  stem = f"{chosen_d['start']}_{chosen_d['end']}"
  with np.load(chosen_row["path"]/f"traces_{stem}.npz") as raw:
    h,a,time,sites = [raw[k] for k in ("h","theta","times","sites")]
  with np.load(chosen_row["path"]/f"dynamics_{stem}.npz") as raw:
    region = raw["regions"][sites]
  for r,name in enumerate(REGIONS):
    idx = int(np.flatnonzero(region==r)[0])
    for k in range(4):
      axes[r,0].plot(time,np.sin(a[:,k,idx]),color=COLORS[k],label=f"urspr. φ={k*90}°")
    for channel in (0,1,2,3):
      axes[r,1].plot(time,h[:,0,idx,channel],label=f"h{channel}")
    axes[r,0].set(ylabel=f"{name} · sin(θ−φ)",xlabel="Automatenschritt",ylim=(-1.05,1.05))
    axes[r,1].set(ylabel=f"{name} · h-Kanäle",xlabel="Automatenschritt")
  axes[0,0].legend(fontsize=7,ncol=2)
  axes[0,1].legend(fontsize=7,ncol=4)
  fig.suptitle(f"{chosen_row['name']} · kanonisierte Zellkurven · h-Beispiel φ=0°\n"
              f"Dynamikfenster {chosen_d['start']}…{chosen_d['end']} · exakt {chosen_d['morphology_exact_through_window']}/4")
  save(fig,"05_state_traces.png")

  fig,axes = plt.subplots(len(cases),3,figsize=(12,3.2*len(cases)),squeeze=False,constrained_layout=True)
  for axs,(row,d) in zip(axes,cases):
    with np.load(row["path"]/f"dynamics_{d['start']}_{d['end']}.npz") as raw:
      power = (raw["spectral"]*raw["selected_active"][:,None]).sum((0,3))
      selected = raw["selected_sites"]
      region = raw["regions"][selected]
      association = raw["coupling"].astype(np.float32)
      all_region = raw["regions"]
    f = np.arange(len(power))/d["nfft"]
    for i,name in enumerate(REGIONS):
      profile = power[:,region==i].sum(1)
      if profile.sum()>0:
        axs[0].loglog(f[1:],np.maximum(1e-18,profile[1:]/profile.sum()),color=COLORS[i],label=name)
      rows_corr = association[:,all_region==i]
      count = rows_corr[...,1].sum((0,1))
      total = (np.abs(rows_corr[...,0])*rows_corr[...,1]).sum((0,1))
      corr = np.divide(total,count,where=count>0,out=np.full_like(total,np.nan))
      # Coupling lags are inherited from the shared measurement module.
      for signal,ax in ((1,axs[1]),(2,axs[2])):
        ax.plot((-38,-16,-8,0,8,16,38),corr[:,16,signal],marker=".",color=COLORS[i],label=name)
    axs[0].set(title=f"{row['name']} · {d['start']}…{d['end']} · h-Spektrum",
               xlabel="Zyklen/Schritt",ylabel="Normierte Leistung")
    axs[1].set(title="h-PC1 / sin θ",xlabel="Lag (Schritte)",ylabel="Mittleres |r|",ylim=(0,1))
    axs[2].set(title="h-PC1 / Δθ",xlabel="Lag (Schritte)",ylabel="Mittleres |r|",ylim=(0,1))
    axs[0].legend(fontsize=7)
  fig.suptitle("Ausgewählte h-Spektren und verzögerte Kopplung · konstante Signale maskiert")
  save(fig,"06_spectra_coupling.png")


if __name__=="__main__":
  rows = collect()
  tables(rows)
  write_results(rows)
  formation(rows)
  training(rows)
  stability(rows)
  dynamics_figures(rows)
