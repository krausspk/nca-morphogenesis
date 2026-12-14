"""Regenerate the three requested figures and the per-network result report."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
REGIONS = ("Figur","Rand","Umgebung","Fern")
LABELS = dict(A="A · dynamisch",B="B · fixiert null",C="C · fixiert zufällig")
COLORS = dict(A="#265c87",B="#b35435",C="#44846c")


def read(path):
  return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def data():
  rows = []
  for run in sorted((ROOT/"runs").glob("F_*_r*")):
    cfg = read(run/"config.json")
    if cfg is None:
      continue
    stage = "comparison" if (run/"best_comparison.json").exists() else "pilot"
    short = read(run/"dynamics_256_512.json")
    long = read(run/"dynamics_1024_4096.json")
    rows.append(dict(path=run,name=run.name,config=cfg,stage=stage,
      history=read(run/"history.json"),best=read(run/f"best_{stage}.json"),
      tests={t:read(run/f"test_{t}.json") for t in (128,512,4096)},short=short,long=long))
  return rows


def fraction(report,key):
  return f'{report[key]}/{report["samples"]}' if report else "—"


def val(x):
  return f"{x:.4g}" if x is not None else "—"


def table(rows):
  columns = ("run","variant","train_seed","updates","best_update","early_exact",
    "test_horizon","samples","formed48","continuous_formed48","ever_formed","continuous","end_exact",
    "mean_errors48","end_mean_errors","end_mean_soft_iou","min_end_soft_iou","mean_soft_iou","mean_min_soft_iou",
    "mean_soft_iou_after48","mean_min_soft_iou_after48","recovered",
    "first48_median","first_failure_median","checkpoint_sha256")
  with (ROOT/"auswertung.tsv").open("w",encoding="utf-8",newline="") as stream:
    writer = csv.DictWriter(stream,fieldnames=columns,delimiter="\t")
    writer.writeheader()
    for row in rows:
      for t,report in row["tests"].items():
        line = dict(run=row["name"],variant=row["config"]["variant"],train_seed=row["config"]["train_seed"],
          updates=row["history"][-1]["update"],best_update=row["best"]["update"],
          early_exact=fraction(row["best"],"continuous32_48"),test_horizon=t)
        if report:
          line.update({k:report[k] for k in columns if k in report})
        writer.writerow(line)


def results(rows):
  done = read(ROOT/"completion.json")
  lines = ["# Task 11 · A/B/C-Ablation der Winkelvariablen","",
    "Der F-Vergleich ist abgeschlossen." if done else "**Zwischenstand.** Der F-Vergleich wird stufenweise ausgewertet.",
    "","## Rechenaufwand und Korrektheit",""]
  if done:
    lines[4:4] = ["**Dynamische Winkel sind für die hier getestete F-Morphogenese keine notwendige Bedingung.** "
      "B mit Trainingsseed 115720 lernte mit θ=0 während des gesamten Trainings und Tests ein exaktes F. "
      "Im getrennten Langzeittest bildeten 128/128 neue Starts die Form bis t=48 und erhielten sie ohne ein einziges Fehlerpixel "
      "bis t=4096. Die mediane erste exakte Formation lag bei t=28. "
      "Der dafür ausgewählte Checkpoint stammt von Update 3600 eines 4000-Update-Laufs.","",
      "Der zweite B-Seed formte das F ebenfalls exakt, verlor es später. Die beiden frisch trainierten A-Modelle formten "
      "es im kurzen Fenster und waren im Test bis 512 instabil. C erreichte in beiden Seeds keine exakte Formation. "
      "Der Befund für B ist ein Machbarkeitsnachweis innerhalb dieses Budgets. B besitzt eine feste globale Orientierung "
      "und damit eine andere C4-Eigenschaft als das gemeinsame Gitter/Winkel-System A.",""]
  zero = read(ROOT/"phase0.json")
  if zero:
    s = zero["smoke"]
    seconds = sum(row["history"][-1]["train_seconds"] for row in rows)
    count = sum(row["history"][-1]["update"] for row in rows)
    lines += [f"Der 50-Update-Smoke-Test benötigte {s['seconds']:.3f} Sekunden ({s['seconds_per_update']:.5f} s/Update), "
      f"mit {s['peak_allocated_mib']:.1f} MiB belegtem und {s['peak_reserved_mib']:.1f} MiB reserviertem GPU-Peak. "
      f"Die regulären Trainings umfassen {count} Adam-Updates und {seconds:.1f} Sekunden gemessene Updatezeit, "
      "zuzüglich Validierung, Diagnostik und Graph-Setup.","",
      "A reproduzierte die h-, θ- und Logit-Trajektorien und den Morphologie-Loss der Referenz bitgenau. "
      "B blieb in jedem geprüften Schritt exakt bei θ=0. C behielt sein ursprüngliches Feld exakt. "
      "Die C-Uniformitätsprobe mit 73.728 Werten hatte einen KS-Abstand "
      f"{zero['C_uniform']['ks_discrepancy']:.5f} und eine zirkuläre Resultante {zero['C_uniform']['resultant']:.5f}. "
      "Eager-/Graph-Training und Wiederaufnahme waren für jede Variante im Implementierungstest bitgleich.","",
      "Alle Varianten haben 5282 nominelle Parameter. Bei B/C sind 65 Parameter der letzten Ausgangszeile "
      "wirkungslos und haben exakt null Gradienten. Damit haben A 5282 und B/C 5217 funktionell trainierbare Parameter. "
      "Die sonstigen Layer, h-Gleichungen und Readouts sind gleich. "
      "Im ersten Audit unterschieden sich Eager- und Graph-Adam um bis zu 2,98×10⁻⁸, weil der Eager-Optimierer "
      "eine andere capturable-Einstellung hatte. Nach identischer Einstellung waren die Prüfungen bitgleich. "
      "Das betraf den Audit vor Beginn der regulären Trainings.",""]
  lines += ["## Trainingsreplikate","",
    "| Lauf | Trainingsseed | Updates | Bester Update | Exakt t=32…48 | Soft-IoU | Bildung bis 48 | Trainingszeit s |",
    "|---|---:|---:|---:|---:|---:|---:|---:|"]
  for row in rows:
    best = row["best"]
    lines.append(f'| {row["name"]} | {row["config"]["train_seed"]} | {row["history"][-1]["update"]} | '
      f'{best["update"]} | {fraction(best,"continuous32_48")} | {best["mean_iou32_48"]:.6f} | '
      f'{fraction(best,"formed48")} | {row["history"][-1]["train_seconds"]:.2f} |')
  lines += ["","Die Piloten mit Seed 115720 wurden mit ihren Gewichten, Adam-Momenten und RNG-Zuständen fortgesetzt. "
    "Der zweite Trainingsseed ist 115721. Die Auswahl erfolgt ausschließlich anhand der festen frühen Validierung. "
    "Die 32-Start-Pilotvalidierung und die 64-Start-Vergleichsvalidierung haben getrennte Seeds. "
    "Beide 64-Start-Phasen einer eventuellen Fortsetzung verwenden dieselbe Checkpoint-Rangfolge.",""]
  for filename in ("phase1_decision.json","phase2_decision.json"):
    decision = read(ROOT/filename)
    if decision:
      lines += [f"Die Entscheidung aus `{filename}` lautet: {decision['reason']}",""]
  lines += ["## Bildung und Erhaltung","",
    "| Lauf | Horizont | Teststarts | Exakt gebildet bis 48 | Durchgehend exakt seit erster Formation | Durchgehend exakt unter den bis 48 gebildeten | Ende exakt | Mittlere Endfehler | End-Soft-IoU | Ausfallmedian t | Erholung |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
  for row in rows:
    for t,report in row["tests"].items():
      if report:
        lines.append(f'| {row["name"]} | {t} | {report["samples"]} | {fraction(report,"formed48")} | '
          f'{fraction(report,"continuous")} | {report["continuous_formed48"]}/{report["denominator_formed48"]} | '
          f'{fraction(report,"end_exact")} | {report["end_mean_errors"]:.3f} | {report["end_mean_soft_iou"]:.6f} | '
          f'{val(report["first_failure_median"])} | {report["recovered"]} |')
      elif done:
        lines.append(f'| {row["name"]} | {t} | übersprungen gemäß Testkriterium | — | — | — | — | — | — | — | — |')
  lines += ["","t=128 und t=512 verwenden dieselben 64 Starts, die ab dem gespeicherten Zustand bei 128 weiterlaufen. "
    "Für t=4096 werden 128 neue Starts mit einem neuen gemeinsamen Seed verwendet. "
    "Ein 512-Test setzt eine exakte Formation bis 128 oder eine aussichtsreiche Endform (≤3 Fehler, Soft-IoU ≥0,9) voraus. "
    "Für den 4096-Test sind mindestens 32/64 durchgehend exakte, bis t=48 gebildete Starts bei 512 erforderlich. "
    "Die Nenner der bedingten Erhaltungskurven enthalten nur die bereits bis t=48 exakt gebildeten Starts. "
    "Alle Erstformations-, Ausfall- und Erholungszeiten sowie minimale Soft-IoU stehen zusätzlich pro Start in den NPZ-Dateien und aggregiert in der TSV.",""]
  lines += ["## Gemeinsame θ- und h-Dynamik","",
    "| Lauf | Fenster | Durchgehend exakte Form im Fenster | Region | RMS Δθ | Zeitliche h-RMS | RMS Δh | h-Gradient | h-Zell-PR | Logit-SD | Readout gesättigt |",
    "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
  for row in rows:
    for key in ("short","long"):
      report = row[key]
      if not report:
        continue
      for name,z in report["regions"].items():
        lines.append(f'| {row["name"]} | {report["start"]}…{report["end"]} | {report["morphology_exact_through_window"]}/4 | '
          f'{name} | {val(z["angle_rms"])} | {val(z["h_rms"])} | {val(z["h_step"])} | '
          f'{val(z["gradient"])} | {val(z["cell_pr"])} | {val(z["logit_sd"])} | {z["saturation"]:.1%} |')
  lines += ["","Die dynamischen Messungen verwenden vier gepaarte Beispielstarts pro Netzwerk und Fenster. "
    "Bei Fehlformen beschreiben sie den Zustand des sich falsch entwickelnden Netzes. "
    "Spektren, lineare Autokorrelationen, lokale PCA und die Zeit-PCA eines ganzen 9216D-Gitters sind "
    "in den Dynamikarchiven gespeichert. Readout-Sättigung bezeichnet p<0,01 oder p>0,99. "
    "Nahezu konstante Signale unter einer detrendeten RMS von 10⁻⁵ zählen nicht als spektral aufgelöst.",""]
  pairs = []
  for replica in (0,1):
    a = next((r for r in rows if r["config"]["variant"]=="A" and r["config"]["replica"]==replica),None)
    if not a:
      continue
    for variant in ("B","C"):
      b = next((r for r in rows if r["config"]["variant"]==variant and r["config"]["replica"]==replica),None)
      if not b:
        continue
      for key in ("short","long"):
        if not a[key] or not b[key]:
          continue
        change = [b[key]["regions"][n]["h_rms"]-a[key]["regions"][n]["h_rms"] for n in REGIONS]
        pairs.append(f"- Seed {a['config']['train_seed']}, {variant}−A, Fenster {a[key]['start']}…{a[key]['end']}: "
                     +" / ".join(val(x) for x in change)+" (Figur / Rand / Umgebung / fern).")
  if pairs:
    lines += ["Änderung der h-RMS im gepaarten Trainingsseed gegenüber A:","",*pairs,""]
  lines += ["## Interpretation und offene Stufen",""]
  successful = [r for r in rows if r["tests"][4096] and r["tests"][4096]["continuous_formed48"]>=
                .9*r["tests"][4096]["samples"]]
  fixed = [r for r in successful if r["config"]["variant"] in ("B","C")]
  if fixed:
    names = ", ".join(r["name"] for r in fixed)
    lines += [f"Die von zufälligen Gewichten trainierten Modelle {names} lernten mit während des gesamten Trainings "
      "und Tests festen Winkeln ein exaktes, langfristig stabiles F. Für diese konkrete Aufgabe sind dynamische "
      "Winkel damit keine notwendige Bedingung. B benötigt auch kein zufällig vorgegebenes Orientierungsfeld.",""]
    lines += ["Im reifen B-Fenster t=1024…4096 sind alle Winkelinkremente exakt null. "
      "Die interne 16D-Dynamik bleibt klein und messbar. Auf der Figur beträgt die mittlere zeitliche h-RMS "
      "0,000139 und die Schritt-RMS 0,00000616, am Rand 0,000274 bzw. 0,0000130. "
      "Die Logit-SD liegt bei 0,000430 auf der Figur und 0,000358 am Rand. "
      "Die binäre Form bleibt dabei in allen vier Dynamikbeispielen über das Fenster exakt.",""]
  elif done:
    lines += ["Im ausgeführten Budget wurde kein B/C-Modell mit nennenswerter durchgehender Erhaltung bis 4096 gefunden. "
      "Frühe Bildung und spätere Stabilität sind anhand der Tabellen getrennt zu beurteilen. "
      "Dieses Ergebnis liefert keinen prinzipiellen Notwendigkeitsbeweis für dynamische Winkel.",""]
  if any(r["config"]["variant"]=="C" and r["tests"][128] and not r["tests"][128]["ever_formed"] for r in rows):
    lines += ["C erhielt für jeden Trainings- und Teststart ein neues, über die Trajektorie konstantes Uniformfeld. "
      "Sein schlechteres Trainingsergebnis kann eine schwierigere Lernaufgabe durch die wechselnden lokalen Koordinatenrahmen "
      "anzeigen. Es wird als Befund innerhalb des ausgeführten Budgets ausgewiesen.",""]
  lines += ["A ist bei gemeinsamer Transformation von Gitter und Winkeln C4-äquivariant. "
    "B mit festem θ=0 hat diese Eigenschaft als Gesamtverfahren nicht. C kann mit seinem Orientierungsfeld transformiert "
    "werden, enthält aber ein eingefrorenes Zufallsfeld. Alle Genauigkeitswerte betreffen dieselbe vorgegebene seed-relative F-Pose.","",
    "Zwei Trainingsseeds erlauben einen ersten Machbarkeitsvergleich. Sie schätzen die Erfolgswahrscheinlichkeit "
    "des Trainingsprozesses nur sehr ungenau. Die zahlreichen Teststarts eines einzelnen Netzes ersetzen keine "
    "unabhängig trainierten Netze. Ein automatisches Langzeit-Finetuning wurde nicht angesetzt. "
    "Die optionale J-Stufe wird in `completion.json` dokumentiert.",""]
  (ROOT/"ERGEBNISSE.md").write_text("\n".join(lines),encoding="utf-8")


def save(fig,name):
  fig.savefig(ROOT/name,dpi=160,bbox_inches="tight")
  plt.close(fig)


def figures(rows):
  fig,axes = plt.subplots(2,3,figsize=(13,7.5),constrained_layout=True)
  for row in rows:
    cfg = row["config"]
    hist = row["history"]
    v,rep = cfg["variant"],cfg["replica"]
    label = f"{LABELS[v]} · Seed {rep+1}"
    opt = dict(color=COLORS[v],linestyle="-" if rep==0 else "--",alpha=.9)
    x = [z["update"] for z in hist]
    for ax,y,title in zip(axes[0],([z["loss"] or np.nan for z in hist],
      [z["mean_iou32_48"] for z in hist],[z["continuous32_48"]/z["samples"] for z in hist]),
      ("Morphologie-Loss","Soft-IoU t=32…48","Durchgehend exakt t=32…48")):
      ax.plot(x,y,label=label,**opt)
      ax.set(xlabel="Adam-Updates",title=title)
    for ax,col,title in zip(axes[1,:2],(0,1),("Δh-RMS auf der Figur","Δθ-RMS auf der Figur")):
      ax.plot(x,[z["regional_step_rms"][0][col] for z in hist],**opt)
      ax.set(xlabel="Adam-Updates",title=title)
    axes[1,2].plot(x[1:],[z["seconds_per_update"] for z in hist][1:],**opt)
  axes[0,0].set_yscale("log")
  axes[1,0].set_yscale("symlog",linthresh=1e-6)
  axes[1,1].set_yscale("symlog",linthresh=1e-6)
  axes[1,2].set(xlabel="Adam-Updates",ylabel="Sekunden/Update",title="Gemessener Aufwand")
  axes[0,1].legend(fontsize=7,ncol=2)
  fig.suptitle("F · A/B/C-Training · 32-Start-Pilot, danach feste 64-Start-Validierung")
  save(fig,"01_training_ABC.png")

  fig,axes = plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
  for row in rows:
    v,rep = row["config"]["variant"],row["config"]["replica"]
    label = f"{v} Seed {rep+1}"
    for j,t in enumerate((128,512,4096)):
      report = row["tests"][t]
      if not report:
        continue
      folder = row["path"]
      with np.load(folder/f"test_{t}.npz") as raw:
        errors = raw["errors"]
      formed = (errors[:,:49]==0).any(1)
      x = np.arange(errors.shape[1])
      cumulative_formed = np.logical_or.accumulate(errors==0,axis=1).mean(0)
      axes[0,j].plot(x,cumulative_formed,color=COLORS[v],ls="-" if rep==0 else "--",label=label)
      if formed.any():
        first = (errors[formed]==0).argmax(1)
        fail = (errors[formed]>0)&(x[None]>first[:,None])
        survival = 1-np.logical_or.accumulate(fail,axis=1).mean(0)
        axes[1,j].plot(x,survival,color=COLORS[v],ls="-" if rep==0 else "--",label=label)
      axes[0,j].set(title=f"Formation bis t={t} · n={report['samples']}",ylabel="Anteil mindestens einmal exakt",
                    xlabel="Automatenschritt",ylim=(-.04,1.04))
      axes[1,j].set(title=f"Erhaltung bis t={t}",ylabel="Erhalten unter bis t=48 Gebildeten",
                    xlabel="Automatenschritt",ylim=(-.04,1.04))
  for ax in axes.flat:
    if ax.lines:
      ax.legend(fontsize=7,ncol=2)
  fig.suptitle("F · Bildung und durchgehende Erhaltung · 4096 nur nach bestandenem 512-Test")
  save(fig,"02_formation_stability_ABC.png")

  measured = [(r,key) for r in rows for key in ("short","long") if r[key]]
  if not measured:
    return
  fig,axes = plt.subplots(2,4,figsize=(14,8),constrained_layout=True)
  fields = (("angle_rms","RMS Δθ"),("h_rms","h-RMS-Streuung"),("h_step","RMS Δh"),("cell_pr","Lokale h-PR"))
  for j,(field,title) in enumerate(fields):
    for row,key in measured:
      v,rep = row["config"]["variant"],row["config"]["replica"]
      report = row[key]
      label = f"{v} S{rep+1} · {report['start']}…{report['end']} · exakt {report['morphology_exact_through_window']}/4"
      values = [report["regions"][name][field] for name in REGIONS]
      axes[0,j].plot(range(4),values,color=COLORS[v],marker="o" if rep==0 else "s",
        ls="-" if key=="short" else "--",alpha=.85,label=label)
    axes[0,j].set(title=title,xticks=range(4),xticklabels=REGIONS)
    if field!="cell_pr":
      axes[0,j].set_yscale("symlog",linthresh=1e-7)
      axes[0,j].set_ylim(bottom=0)
  handles,labels = axes[0,3].get_legend_handles_labels()
  fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,-.08),ncol=3,fontsize=7)
  for v in ("A","B","C"):
    candidates = [(r,k) for r,k in measured if r["config"]["variant"]==v]
    if not candidates:
      continue
    row,key = max(candidates,key=lambda entry:(entry[0][entry[1]]["morphology_exact_through_window"],
                                              entry[1]=="long",entry[0]["best"]["mean_iou32_48"]))
    report = row[key]
    lo,hi = report["start"],report["end"]
    with np.load(row["path"]/f"dynamics_{lo}_{hi}.npz") as d:
      power = d["regional_spectra"][:,0].sum((0,1))
      acf = d["regional_acf"][:,0].sum((0,1))
      count = d["valid_counts"][:,0].sum()
      gradient = d["gradient"].mean(0)
    f = np.arange(len(power))/4096
    if power.sum()>0:
      axes[1,0].loglog(f[1:],np.maximum(1e-18,power[1:]/power.sum()),color=COLORS[v],label=row["name"])
    lags = np.array(report["acf_lags"])
    active = lags<=(hi-lo+1)//4
    if count>0:
      axes[1,1].semilogx(lags[active],acf[active]/count,color=COLORS[v],label=row["name"])
    axes[1,2].plot(range(4),[report["regions"][n]["gradient"] for n in REGIONS],marker="o",color=COLORS[v],label=row["name"])
    with np.load(row["path"]/f"example_{lo}_{hi}.npz") as d:
      score = d["pca"]
      scale = np.sqrt(np.mean(np.sum(score**2,axis=1)))
      score = score/max(scale,1e-30)
      axes[1,3].plot(score[:,0],score[:,1],color=COLORS[v],alpha=.8,
                     label=f"{row['name']} · PR {float(d['grid_pr']):.2f}")
  for ax,title in zip(axes[1],("h-Spektrum auf der Figur","h-Autokorrelation auf der Figur",
                               "Zentraler h-Gradient je Region","9216D-Zeit-PCA · eigene normierte Basis")):
    ax.set_title(title)
    if ax.lines:
      ax.legend(fontsize=6)
  axes[1,0].set(xlabel="Zyklen/Schritt",ylabel="Normierte Leistung")
  axes[1,1].set(xlabel="Lag",ylabel="Normierte Autokovarianz")
  axes[1,2].set(xticks=range(4),xticklabels=REGIONS)
  axes[1,3].set(xlabel="PC1 / Score-RMS",ylabel="PC2 / Score-RMS")
  fig.suptitle("θ und 16D-Dynamik · durchgehende Exaktheit kennzeichnet den Morphologiestatus")
  save(fig,"03_hidden_16D_ABC.png")
  fig,axes = plt.subplots(3,4,figsize=(12,8.5),constrained_layout=True)
  for i,v in enumerate(("A","B","C")):
    candidates = [(r,k) for r,k in measured if r["config"]["variant"]==v]
    if not candidates:
      continue
    row,key = max(candidates,key=lambda entry:(entry[0][entry[1]]["morphology_exact_through_window"],
                                              entry[1]=="long",entry[0]["best"]["mean_iou32_48"]))
    window = row[key]
    lo,hi = window["start"],window["end"]
    with np.load(row["path"]/f"dynamics_{lo}_{hi}.npz") as d:
      maps = [d[field].mean(0) for field in ("h_rms","h_step","gradient")]
      region = d["regions"]
    with np.load(row["path"]/f"example_{lo}_{hi}.npz") as d:
      maps.append(d["theta"][-1])
    for j,(z,title) in enumerate(zip(maps,("h-RMS","RMS Δh","h-Gradient","θ am Fensterende"))):
      show = lambda values: np.roll(values.reshape(24,24),(12,12),(0,1))
      opts = dict(cmap="twilight",vmin=0,vmax=2*np.pi) if j==3 else dict(cmap="magma")
      art = axes[i,j].imshow(show(z),**opts)
      axes[i,j].contour(show(region==0),[.5],colors="white",linewidths=.8)
      axes[i,j].set(xticks=[],yticks=[],title=title)
      fig.colorbar(art,ax=axes[i,j],shrink=.7)
    axes[i,0].set_ylabel(f"{row['name']} · {lo}…{hi}\nexakt {window['morphology_exact_through_window']}/4")
  fig.suptitle("Räumliche Dynamik · seed-relativer Torus · F-Zielkontur weiß")
  save(fig,"04_spatial_maps_ABC.png")


if __name__=="__main__":
  rows = data()
  table(rows)
  results(rows)
  figures(rows)
