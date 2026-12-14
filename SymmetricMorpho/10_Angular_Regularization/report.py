"""Regenerate the tables, all-replicate report and static figures from run archives."""

from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REGIONS = ("Figur","Rand","Umgebung","Fern")
ROOT = Path(__file__).resolve().parent
RUNS = ROOT/"runs"
COLORS = ("#265d83","#b3563c","#447e67","#71659e","#856b46")


def read(path):
  return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def logs(path):
  rows = []
  if path.is_file():
    for line in path.read_text(encoding="utf-8").splitlines():
      try:
        rows.append(json.loads(line))
      except json.JSONDecodeError:
        break
  return rows


def archive():
  rows = []
  for folder in sorted(RUNS.glob("*")):
    cfg = read(folder/"config.json")
    if not cfg or "dose" not in cfg:
      continue
    for path in (folder,folder/"extension"):
      if not path.exists():
        continue
      report = read(path/"test.json")
      valid = read(path/"best.json")
      training = logs(path/"validation.jsonl")
      completed = (path/"training_complete").exists()
      if (path/"training_failure.txt").exists():
        status = "numerischer Fehler"
      elif report:
        status = "getestet"
      elif completed:
        status = "Training fertig"
      else:
        status = f"Training bei {training[-1]['update']}" if training else "vorbereitet"
      rows.append(dict(name=folder.name,path=path,cfg=cfg,test=report,best=valid,history=training,
                       status=status,stage="Basis" if path==folder else "Langzeit",complete=completed))
  return rows


def results(row):
  t = row["test"]
  return t["metrics"]["4096"] if t and t["steps"]==4096 else None


def angle(row,region):
  d = row["test"]["regions"][region]
  return d["angle_rms"]


def robust(row):
  return results(row)["continuous"]>=.95*row["test"]["samples"]


def quiet(row,names):
  d = row["test"]["regions"]
  return all(d[name]["angle_rms"]<=1e-3 and d[name]["excursion_max_rad"]<=.1 for name in names)


def label(row):
  c = row["cfg"]
  return f"{c['glyph']} {c['scope']} λ={c['dose']:g} R{c['replica']+1}"


def numbers(value,precision=3):
  return f"{value:.{precision}g}" if value is not None else "—"


def fraction(row,t):
  if not row["test"] or str(t) not in row["test"]["metrics"]:
    return "—"
  return f'{row["test"]["metrics"][str(t)]["continuous"]}/{row["test"]["samples"]}'


def write_tables(rows):
  headers = ["Netz","Phase","Region","Seed","Status","Validierung_best","Checkpoint_SHA256",
    "t128","t512","t1024","t4096","Formation_median","Fehler_median","Endexakt","Erholt","Soft_IoU",
    "Winkel_RMS","Winkel_RMS_p95_Zellen","Winkel_Exkursion_max","Rotor_pos","Rotor_neg","R_Nachbarn",
    "h_RMS","h_Schritt","h_Gradient","h_PR","Logit_SD"]
  lines = ["\t".join(headers)]
  for row in rows:
    test = results(row)
    r = row["test"]["regions"] if test else {}
    for region in REGIONS:
      d = r.get(region,{})
      parts = [row["name"],row["stage"],region,str(row["cfg"]["train_seed"]),row["status"],
        str(row["best"]["update"]) if row["best"] else "",(row["test"] or {}).get("checkpoint_sha256",""),
        *[fraction(row,t) for t in (128,512,1024,4096)]]
      parts.extend(str(test.get(k,"")) if test else "" for k in ("median_first","median_first_error",
                                                      "exact_end","recovered","mean_soft_iou"))
      parts.extend(str(d.get(k,"")) for k in ("angle_rms","angle_p95_site_rms","excursion_max_rad",
        "rotating_positive","rotating_negative","phase_locking","h_rms","h_step_rms","h_gradient","cell_pr","logit_sd"))
      lines.append("\t".join(parts))
  (ROOT/"auswertung.tsv").write_text("\n".join(lines)+"\n",encoding="utf-8")


def write_report(rows,tests):
  complete = (RUNS/"experiment_complete").exists()
  selection = read(RUNS/"dose_selection.json")
  bases = [row for row in rows if row["stage"]=="Basis"]
  if complete:
    intro = f"Die Pflichtgruppen sind abgeschlossen. Es liegen {len(bases)} unabhängige Trainingsläufe und {len(tests)} Langzeitauswertungen vor."
  else:
    finished = sum(row["complete"] for row in bases)
    intro = (f"**Zwischenstand.** {finished} Basistrainings sind abgeschlossen. "
             f"Für {len(tests)} Checkpoints liegt der separate Test bis t=4096 vor. "
             "Fehlende Tests bleiben in den Tabellen offen.")
  lines = ["# Task 10 · Winkelregularisierung", "",intro,"",
           "Ein begonnener J-Lauf wurde nach Entdeckung einer falschen festen Zielpixelzahl in der Validierung verworfen und seedgleich neu gestartet. "
           "Die Korrektur zählt J mit 21 und F mit 20 Pixeln. Das Archiv `launch_attempts` dokumentiert diesen technischen Fehlversuch sowie einen Setupabbruch vor dem ersten Trainingsupdate.","",
           "## Trainingsreplikate","",
           "| Netz | Phase | RNG-Seed | Stand | Beste frühe Validierung / Update | t=128 | t=512 | t=1024 | t=4096 | θ-RMS Figur / Rand / fern |",
           "|---|---|---:|---|---|---:|---:|---:|---:|---|"]
  if complete:
    lines[4:4] = ["## Zusammenfassung","",
      "Das gemeinsame F-Langzeitprotokoll lieferte bei globalem λ=1 zwei robuste Netze von drei Replikaten, "
      "beide mit 256/256 durchgehend exakten Teststarts. Die reife Winkel-RMS auf der Figur betrug 0,000291 und 0,000155 rad/Schritt. "
      "Beide Netze zeigten weiterhin langsame Winkeländerungen. Keines der getesteten robusten Modelle erfüllte die strenge "
      "Schranke von höchstens 0,1 rad Exkursion aller Zellen im reifen Fenster.","",
      "Ein lokal regularisiertes F-Basismodell erhielt seine Form bei ab t=512 vollständig eingefrorenen Winkeln bis t=4096 "
      "in 32/32 gepaarten Starts. Die Kontrolltrajektorie blieb in 31/32 exakt. "
      "Für diese gereiften Zustände ist dauerhaftes Winkelupdate somit zur Formerhaltung entbehrlich. "
      "Die Formation selbst lief weiterhin mit veränderlichen Winkeln.","",
      "Bei J wurde λ=0,001 in der globalen und lokalen Variante je in einem von drei Trainingsreplikaten robust "
      "(je 256/256 exakte Teststarts). Bei λ=1 war kein J-Netz robust. "
      "Dieser Optimierungsbefund entscheidet die prinzipielle Notwendigkeit beweglicher Winkel nicht.",""]
  for row in rows:
    best = row["best"]
    if best and row["stage"]=="Basis":
      early = f'{best["times"]["48"]["exact_fixed_pose_since_32"]}/{best["samples"]} bei {best["update"]}'
    elif best:
      early = f'{best["stable_since_32"]["48"]}/64 bei {best["update"]}'
    else:
      early = "—"
    speeds = " / ".join(numbers(angle(row,r)) for r in ("Figur","Rand","Fern")) if results(row) else "—"
    vals = " | ".join(fraction(row,t) for t in (128,512,1024,4096))
    lines.append(f"| {label(row)} | {row['stage']} | {row['cfg']['train_seed']} | {row['status']} | {early} | {vals} | {speeds} |")
  lines += ["","Die Zahlen pro Zeitpunkt bezeichnen Startzustände mit durchgehend exakter Form seit ihrer ersten exakten Formation. "
              "Die Winkelwerte sind RMS der tatsächlichen Inkremente in rad/Schritt im reifen Fenster.",
            "","## Gruppenvergleich","",
            "| Figur | Strafe | λ | Phase | Robuste Netze / ausgewertete Netze | Mittlere Robustheit je Netz | Median θ-RMS Figur / Rand / fern | Median h-RMS Figur / Rand / fern |",
            "|---|---|---:|---|---:|---:|---|---|"]
  groups = defaultdict(list)
  for row in tests:
    c = row["cfg"]
    groups[c["glyph"],c["scope"],c["dose"],row["stage"]].append(row)
  for (glyph,scope,dose,stage), group in sorted(groups.items()):
    runs = sum(robust(row) for row in group)
    weights = [results(row)["continuous"]/row["test"]["samples"] for row in group]
    speeds = " / ".join(numbers(np.median([angle(row,r) for row in group])) for r in ("Figur","Rand","Fern"))
    hs = " / ".join(numbers(np.median([row["test"]["regions"][r]["h_rms"] for row in group])) for r in ("Figur","Rand","Fern"))
    lines.append(f"| {glyph} | {scope} | {dose:g} | {stage} | {runs}/{len(group)} | {np.mean(weights):.1%} | {speeds} | {hs} |")
  lines += ["","Ein robustes Netz hält in mindestens 95 % der 256 Teststarts die Form bis t=4096 durchgehend exakt. "
              "Die Netzzahl pro Gruppe ist klein. Unterschiede zwischen Initialzuständen desselben Netzes ersetzen keine unabhängigen Trainingsreplikate.",""]
  zero = {(r["cfg"]["glyph"],r["cfg"]["replica"],r["stage"]):r for r in tests if r["cfg"]["dose"]==0}
  paired = []
  for (glyph,scope,dose,stage), group in sorted(groups.items()):
    if dose==0:
      continue
    deals = [(r,zero.get((glyph,r["cfg"]["replica"],stage))) for r in group]
    deals = [(r,b) for r,b in deals if b is not None]
    if not deals:
      continue
    stable = [(r,b) for r,b in deals if robust(r) and robust(b)]
    source = stable or deals
    def contrast(key):
      return " / ".join(numbers(np.median([r["test"]["regions"][n][key]-b["test"]["regions"][n][key]
                                            for r,b in source])) for n in ("Figur","Rand","Fern"))
    paired.append(f"| {glyph} | {scope} | {dose:g} | {stage} | {len(stable)}/{len(deals)} | "
                  f"{contrast('angle_rms')} | {contrast('h_rms')} | {contrast('h_gradient')} |")
  if paired:
    lines += ["### Gepaarte Änderungen relativ zu λ=0","",
      "Die Änderungen werden pro Trainingsseed berechnet und innerhalb einer Gruppe als Median angegeben. "
      "Wenn beide Varianten mindestens eines Paars robust sind, gehen nur solche Paare in den Median ein. "
      "Bei 0 stabilen Paaren betreffen die Werte alle vorhandenen Paare und können Unterschiede der sichtbaren Form enthalten.","",
      "| Figur | Strafe | λ | Phase | Beidseits robuste Paare / Paare | Δ θ-RMS Figur / Rand / fern | Δ h-RMS Figur / Rand / fern | Δ h-Gradient Figur / Rand / fern |",
      "|---|---|---:|---|---:|---|---|---|",*paired,""]
  if selection:
    lines += [f"Für die lokale F-Strafe und die unabhängigen J-Trainings wurden die Dosen {', '.join(f'{x:g}' for x in selection['selected'])} ausgewählt. "
              "Die F-Pilotdaten dienen dabei der Dosisfindung. Die Entscheidung ist in `runs/dose_selection.json` abgelegt.",""]
    if selection["adaptive_reasons"]:
      lines += ["Die Ausgangsskala lieferte keine Halbierung der reifen Winkel-RMS in einer bewegten Region bei erhaltener früher Formation. "
                "Der ergänzende Dosisversuch verwendete die gemessenen Verlustverhältnisse beziehungsweise die beobachtete Formationsgrenze.",""]
  for glyph in ("F","J"):
    protocol = read(RUNS/f"{glyph}_long_protocol.json")
    if protocol:
      if protocol["extension"]:
        lines += [f"Für {glyph} wurde die gemeinsame Langzeit-Erweiterung ausgelöst. Grundlage waren separate Kalibrierstarts der Kontrollen.",""]
      else:
        lines += [f"Für {glyph} erfüllte mindestens eine unregularisierte Kontrolle das vordefinierte Langzeitkriterium auf den Kalibrierstarts. "
                  "Daher blieb es für alle Dosen dieser Figur beim 6.000-Update-Protokoll.",""]
        lines += ["Die 90-%-Kalibrierschwelle zur Auslösung der Erweiterung unterscheidet sich von der 95-%-Schwelle für "
                  "das Etikett robust im 256-Start-Test. Die J-Kontrolle R3 überschritt die erste Schwelle auf den Kalibrierstarts, "
                  "erreichte im Test aber 227/256 = 88,7 %. Daher wurde J protokollgemäß ohne Erweiterung ausgewertet. "
                  "Der abschließende F/J-Vergleich umfasst unterschiedliche Trainingshorizonte und wird zusätzlich auf der gemeinsamen Basisphase gezeigt.",""]
  lines += ["## Winkelruhe und h-Dynamik",""]
  strong = [row for row in tests if robust(row) and quiet(row,REGIONS)]
  core = [row for row in tests if robust(row) and quiet(row,REGIONS[:2])]
  slow = [row for row in tests if robust(row) and all(angle(row,r)<=.001 for r in REGIONS)]
  if tests:
    lines += [f"Das vorab definierte Ruhigkeitskriterium verlangt für jede betrachtete Region RMS(Δθ) ≤ 0,001 rad/Schritt und "
              f"eine maximale entfaltete Exkursion jeder beobachteten Zelle von höchstens 0,1 rad über t=1024…4096. "
              f"Es treffen {len(strong)} getestete robuste Checkpoints auf dem gesamten Gitter und {len(core)} auf Figur plus Rand zu.",""]
  if strong:
    lines.extend("- "+label(row)+f" ({row['stage']}, {fraction(row,4096)} durchgehend exakt)" for row in strong)
    lines += ["","Diese Beispiele erfüllen die strenge Messdefinition annähernd stationärer Winkel bei langfristig stabiler Form. "
                 "Das widerlegt die entsprechende starke Behauptung einer notwendigen andauernden Winkelbewegung. "
                 "Die Messung lässt kleine Restbewegungen zu.",""]
  elif complete:
    lines += ["In diesem Trainingsraster wurde kein robustes Modell mit der vorab festgelegten Winkelruhe über das ganze Gitter gefunden. "
              "Das Ergebnis zeigt die Grenzen der getesteten Optimierung und Dosen. Eine allgemeine Notwendigkeit wechselnder Winkel folgt daraus nicht.",""]
  if slow:
    lines += ["Robuste Lösungen mit global durchgehend geringer Schritt-RMS (≤0,001 in jeder Region):",""]
    for row in slow:
      worst = max(row["test"]["regions"][r]["excursion_max_rad"] for r in REGIONS)
      vals = " / ".join(numbers(angle(row,r)) for r in REGIONS)
      lines.append(f"- {label(row)} ({row['stage']}, {fraction(row,4096)} exakt), regionale θ-RMS {vals}, "
                   f"größte Winkel-Exkursion {numbers(worst)} rad.")
    lines += ["","Eine kleine Schritt-RMS ist mit langsamer Drift über Tausende Schritte vereinbar.",""]
  for glyph in ("F","J"):
    choices = [row for row in tests if row["cfg"]["glyph"]==glyph and robust(row)]
    if choices:
      best = min(choices,key=lambda row:max(angle(row,r) for r in REGIONS[:2]))
      fdata = best["test"]["regions"]["Figur"]
      lines += [f"Das robusteste Beispiel im Sinne der kleinsten Figur/Rand-Winkelbewegung für {glyph} ist {label(best)} "
        f"({best['stage']}). Sein h auf der Figur hat RMS-Streuung {numbers(fdata['h_rms'])}, "
        f"Schritt-RMS {numbers(fdata['h_step_rms'])}, Zell-PR {numbers(fdata['cell_pr'])}, "
        f"und einen h-Spektralpeak bei Periode {numbers(fdata['h_peak_period'])} Schritten.",""]
  lines += ["Die h- und θ-Metriken beruhen auf den ersten 16 gepaarten Teststarts pro Checkpoint. "
    "`test.json` vermerkt je Netz, wie viele davon durchgehend exakt blieben. PCA des ganzen 9216D-Gitters verwendet zwei Beispielstarts im 16-Schritt-Raster. "
    "Bei instabilen Netzen beschreibt dasselbe Analysefenster die tatsächlich erreichte Dynamik einschließlich Fehlformen.","",
    "Eine kompensierende Zunahme der h-Dynamik ist in den stabilen Beispielen nicht durchgehend erkennbar. "
    "Im beidseits robusten F-Paar R2 nach Erweiterung sinkt die Figur-Winkel-RMS von 0,0183 bei λ=0 auf 0,000155 bei globalem λ=1. "
    "Dabei sinkt die h-RMS von 0,0417 auf 0,00803 und die Schritt-RMS von 0,00451 auf 0,0000204. "
    "Die Gitter-Zeit-PCA der beiden Beispiele sinkt von PR≈3,59 auf PR≈1,20. Der h-Gradient am Rand steigt im selben Paar leicht "
    "von 1,975 auf 2,051, während er auf der Figur von 2,995 auf 2,849 sinkt. Das ist ein gepaartes Beispiel für gemeinsam "
    "gedämpfte θ- und h-Bewegung bei veränderter räumlicher Struktur.","",
    "Sehr langsame reife Verläufe haben häufig einen gepoolten h-Spektralpeak im niedrigsten FFT-Bin (Periode 4096 bei einem "
    "3073-Punkte-Fenster). Dieser Wert beschreibt niedrigfrequente Restdrift und weist keine aufgelöste Oszillationsperiode nach. "
    "Die separat ausgewiesenen spektral aufgelösten Signale erfordern mindestens vier FFT-Bins, ausreichende Leistung im Peakband "
    "und eine detrendete Amplitude von mindestens 10⁻⁵.","",
    "## Einfrieren und lokale Pulse","",
    "| Netz | Phase | Kontrolle exakt | θ eingefroren | Figur +90° / +180° | Rand +90° / +180° |",
    "|---|---|---:|---:|---|---|"]
  found = False
  keys = ("control","freeze","figure_90","figure_180","rim_90","rim_180")
  for row in tests:
    d = read(row["path"]/"causal.json")
    if d:
      found = True
      pairs = []
      for k in keys:
        info = d["branches"][k]
        pairs.append(f'{info["summary"]["continuous"]}/{info["eligible"]}' if info["summary"] else "—")
      lines.append(f"| {label(row)} | {row['stage']} | {pairs[0]} | {pairs[1]} | {pairs[2]} / {pairs[3]} | {pairs[4]} / {pairs[5]} |")
  if not found:
    lines.append("| — | — | — | — | — | — |")
  longer = []
  for row in tests:
    d = read(row["path"]/"freeze_long.json")
    if d and d["control"]:
      longer.append(f"| {label(row)} | {d['control']['continuous']}/{d['eligible']} | "
                    f"{d['freeze']['continuous']}/{d['eligible']} | {d['freeze']['exact_end']}/{d['eligible']} |")
  if longer:
    lines += ["","Zwei robuste F-Basismodelle wurden zusätzlich ab t=512 bis t=4096 mit gepaarten Kontrollen verfolgt.","",
              "| Netz | Kontrolle durchgehend exakt | Freeze durchgehend exakt | Freeze am Ende exakt |",
              "|---|---:|---:|---:|",*longer]
    all_exact = [r for r in tests if (r["path"]/"freeze_long.json").exists() and
                 (d := read(r["path"]/"freeze_long.json"))["eligible"]>0 and
                 d["freeze"]["continuous"]==d["eligible"]]
    if all_exact:
      lines += ["",f"Bei {', '.join(label(r) for r in all_exact)} blieben alle exakt geformten Ankerzustände "
                  "mit festen Winkeln bis t=4096 exakt. Für diese Zustände war nach t=512 kein weiteres Winkelupdate "
                  "zur Formerhaltung nötig. Während der Morphogenese konnten sich die Winkel ändern."]
  lines += ["","Die Eingriffe testen das bereits trainierte Netz. Winkelruhe, Abhängigkeit von Restbewegung und Robustheit gegen einzelne Pulse "
               "sind getrennte Messergebnisse. Auswahl und h-/θ-/Logit-Antwort zur gepaarten Kontrolle sind bei den jeweiligen Läufen archiviert.",
            "","Die optionale harte Trainingsablation mit identisch festen Winkeln gehört nicht zu diesem Versuchsplan.",""]
  (ROOT/"ERGEBNISSE.md").write_text("\n".join(lines),encoding="utf-8")


def save(fig,name):
  fig.savefig(ROOT/name,dpi=160)
  plt.close(fig)


def training_plot(rows):
  fig,axes = plt.subplots(2,3,figsize=(14,7),constrained_layout=True)
  for i,glyph in enumerate(("F","J")):
    relevant = [r for r in rows if r["cfg"]["glyph"]==glyph and r["stage"]=="Basis"]
    doses = sorted({r["cfg"]["dose"] for r in relevant})
    for row in relevant:
      c = row["cfg"]
      data = [r for r in row["history"] if "loss_morph" in r]
      if not data:
        continue
      x = [r["update"] for r in data]
      color = COLORS[doses.index(c["dose"])%len(COLORS)]
      for ax,key,title in zip(axes[i],("loss_morph","loss_angle","angle_rms_global"),
                             ("Morphologie-Loss","Winkel-Loss im Strafgebiet","Trainings-RMS(Δθ), global")):
        ax.semilogy(x,np.maximum(1e-16,[r[key] for r in data]),color=color,alpha=.65,
                    linestyle="--" if c["scope"]=="local" else "-",
                    label=f'λ={c["dose"]:g}' if c["replica"]==0 and c["scope"]=="global" else None)
        ax.set(xlabel="Adam-Update",title=f"{glyph} · {title}")
      if axes[i,0].lines:
        axes[i,0].legend(fontsize=8,ncol=3)
  fig.suptitle("Trainingskurven aller Replikate · gestrichelt: lokale Strafe")
  save(fig,"01_Training.png")


def tested_plots(rows):
  fig,axes = plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
  for i,glyph in enumerate(("F","J")):
    relevant = [r for r in rows if r["cfg"]["glyph"]==glyph]
    for scope,color in (("global",COLORS[0]),("local",COLORS[1])):
      group = [r for r in relevant if r["cfg"]["scope"]==scope and r["stage"]=="Basis"]
      by_dose = defaultdict(list)
      for r in group:
        by_dose[r["cfg"]["dose"]].append(r)
        marker = ("o","^","s")[r["cfg"]["replica"]]
        x = r["cfg"]["dose"]
        axes[i,1].scatter(x,max(1e-10,angle(r,"Figur")),marker=marker,color=color,alpha=.6)
        axes[i,2].scatter(max(1e-10,angle(r,"Figur")),results(r)["continuous"]/r["test"]["samples"],
                          color=color,marker=marker,alpha=.6)
      if by_dose:
        doses = sorted(by_dose)
        axes[i,0].plot(doses,[np.mean([robust(r) for r in by_dose[d]]) for d in doses],color=color,
                       marker="o",label=scope)
    for ax in axes[i,:2]:
      ax.set_xscale("symlog",linthresh=1e-4)
      ax.set_xlabel("λ")
    axes[i,0].set(title=f"{glyph} · robuste Trainingsreplikate",ylim=(-.05,1.05),ylabel="Anteil")
    if axes[i,0].lines:
      axes[i,0].legend()
    axes[i,1].set(title=f"{glyph} · RMS(Δθ) auf der Figur",yscale="log",ylabel="rad/Schritt")
    axes[i,2].set(title=f"{glyph} · Langzeitrobustheit und Winkelruhe",xscale="log",ylim=(-.05,1.05),
                  xlabel="RMS(Δθ) auf der Figur",ylabel="Anteil durchgehend exakter Teststarts")
  save(fig,"02_Stabilitaet_Winkelruhe.png")

  fig,axes = plt.subplots(2,4,figsize=(15,7),constrained_layout=True)
  fields = (("angle_rms","θ-RMS"),("rotors","Netto-Rotoren"),("h_rms","h-RMS"),("cell_pr","h-Zell-PR"))
  for i,glyph in enumerate(("F","J")):
    group = [r for r in rows if r["cfg"]["glyph"]==glyph and r["stage"]=="Basis"]
    for j,(key,title) in enumerate(fields):
      ax = axes[i,j]
      for r in group:
        marker = ("o","^","s")[r["cfg"]["replica"]]
        for k,region in enumerate(REGIONS):
          d = r["test"]["regions"][region]
          val = d["rotating_positive"]+d["rotating_negative"] if key=="rotors" else d[key]
          if val is not None:
            ax.scatter(r["cfg"]["dose"],val,marker=marker,c=COLORS[k],s=15,
                       alpha=.25 if r["cfg"]["scope"]=="local" else .7)
      ax.set(xlabel="λ",title=f"{glyph} · {title}")
      ax.set_xscale("symlog",linthresh=1e-4)
      if key in ("angle_rms","h_rms"):
        ax.set_yscale("symlog",linthresh=1e-6)
    for k,region in enumerate(REGIONS):
      axes[i,0].scatter([],[],s=18,color=COLORS[k],label=region)
    axes[i,0].legend(fontsize=7)
  fig.suptitle("Reife Dynamik nach Region · gefüllte Stärke: global dunkler, lokal heller")
  save(fig,"03_Regionale_Dynamik.png")


def best_maps(rows):
  groups = []
  for glyph in ("F","J"):
    for scope in ("zero","global","local"):
      relevant = [r for r in rows if r["cfg"]["glyph"]==glyph and
                  ((r["cfg"]["dose"]==0) if scope=="zero" else
                   (r["cfg"]["dose"]>0 and r["cfg"]["scope"]==scope))]
      if relevant:
        groups.append(min(relevant,key=lambda r:(not robust(r),max(angle(r,n) for n in REGIONS[:2]))))
  fig,axes = plt.subplots(len(groups),4,figsize=(11,2.6*len(groups)),squeeze=False,constrained_layout=True)
  for row,axs in zip(groups,axes):
    with np.load(row["path"]/"dynamics.npz") as d:
      sites = d["regions"]
      maps = [d["angle_rms"].mean(0),d["angle"][:,:,3].mean(0),d["activity"][:,:,0].mean(0),d["gradient"].mean(0)]
    for j,(ax,z,title) in enumerate(zip(axs,maps,("θ-RMS","Netto-Umdrehungen","h-RMS","h-Gradient"))):
      rotate = lambda value: np.roll(value.reshape(24,24),(12,12),(0,1))
      im = ax.imshow(rotate(z),cmap="coolwarm" if j==1 else "viridis")
      ax.contour(rotate(sites==0),[.5],colors="white",linewidths=.8)
      heading = f"{title} · {label(row)}\n{fraction(row,4096)} durchgehend exakt" if j==0 else title
      ax.set(xticks=[],yticks=[],title=heading)
      fig.colorbar(im,ax=ax,shrink=.72)
  save(fig,"04_Raumkarten.png")

  fig,axes = plt.subplots(len(groups),3,figsize=(13,2.8*len(groups)),squeeze=False,constrained_layout=True)
  lags = (1,4,8,16,24,32,38,40,43,48,64,96,128,256,512)
  for row,axs in zip(groups,axes):
    path = row["path"]
    with np.load(path/"dynamics.npz") as d:
      power = d["regional_spectra"].sum((0,2))
      acf = d["regional_acf"].sum((0,2))
      count = d["valid_counts"].sum((0,2))
    for k,region in enumerate(REGIONS):
      f = np.arange(power.shape[-1])/4096
      if power[k].sum()>0:
        axs[0].loglog(f[1:],np.maximum(1e-16,power[k,1:]/power[k].sum()),color=COLORS[k],label=region)
      if count[k]>0:
        axs[1].semilogx(lags,acf[k]/count[k],color=COLORS[k])
    with np.load(path/"example_0.npz") as d:
      x,y,_ = d["pca"].T
      axs[2].scatter(x,y,s=6,c=d["time"],cmap="viridis")
    if axs[0].lines:
      axs[0].legend(fontsize=7)
    axs[0].set(title=f"{label(row)} · h-Spektrum",xlabel="Zyklen pro Schritt",ylabel="Normierte Leistung")
    axs[1].set(title="h-Autokorrelation",xlabel="Lag",ylabel="Korrelation")
    axs[2].set(title="Zeit-PCA des 9216D-Gitters",xlabel="PC1",ylabel="PC2")
  save(fig,"05_Spektren_PCA.png")
  fig,axes = plt.subplots(len(groups),4,figsize=(14,2.4*len(groups)),squeeze=False,constrained_layout=True)
  lags = (-38,-16,-8,0,8,16,38)
  for row,axs in zip(groups,axes):
    with np.load(row["path"]/"dynamics.npz") as raw:
      value = raw["coupling"][...,16:,:,:].astype(np.float32)
      site_region = raw["regions"]
    for j,(region,ax) in enumerate(zip(REGIONS,axs)):
      selected = value[:,site_region==j]
      keep = selected[...,1]>0
      count = keep.sum((0,1))
      total = (np.abs(selected[...,0])*keep).sum((0,1))
      mean = np.divide(total,count,out=np.full_like(total,np.nan),where=count>0)
      for k,tag in enumerate(("cos θ","sin θ","Δθ")):
        ax.plot(lags,mean[:,0,k],color=COLORS[k],label=tag)
      ax.plot(lags,mean[:,1,2],ls="--",color=COLORS[2],label="PC2–Δθ")
      ax.plot(lags,mean[:,2,2],ls=":",color=COLORS[2],label="PC3–Δθ")
      label_text = f"{label(row)} · {region}" if j==0 else region
      ax.set(title=label_text,xlabel="Lag (Schritte)",ylim=(0,1),ylabel="mittleres |r|" if j==0 else "")
    axs[-1].legend(fontsize=6,ncol=2)
  fig.suptitle("h-PCs und Winkelsignale · nahezu konstante Paarungen maskiert")
  save(fig,"07_Kopplung.png")


def interventions(rows):
  chosen = [r for r in rows if (r["path"]/"causal.npz").is_file()]
  if not chosen:
    return
  fig,axes = plt.subplots(len(chosen),4,squeeze=False,figsize=(14,2.8*len(chosen)),constrained_layout=True)
  for r,axs in zip(chosen,axes):
    with np.load(r["path"]/"causal.npz") as d:
      metrics = d["metrics"]
      response = d["response"]
      for j,name in enumerate(d["branches"]):
        count = (metrics[0,j,:,0]==0)
        if not count.any():
          continue
        idx = np.flatnonzero(count)
        color = ("#121212",*COLORS)[j]
        axs[0].plot(np.take(metrics[:,j,:,0],idx,axis=1).mean(1),label=name,color=color)
        for k,ax in enumerate(axs[1:]):
          line = np.take(response[:,j,:,:,k],idx,axis=1).mean((1,2))
          ax.plot(line,color=color)
    axs[0].set_title(label(r)+" · Pixelfehler",fontsize=9)
    for k,title in enumerate(("h-RMS-Differenz","zirkuläre |Δθ|","|ΔLogit|")):
      axs[k+1].set_title(title)
    for ax in axs:
      ax.set_xlabel("Schritte nach Eingriff")
    if axs[0].lines:
      axs[0].legend(fontsize=6,ncol=2)
  save(fig,"06_Kausale_Kontrollen.png")
  longer = [r for r in chosen if (r["path"]/"freeze_long.npz").is_file()]
  if not longer:
    return
  fig,axes = plt.subplots(len(longer),4,squeeze=False,figsize=(14,2.9*len(longer)),constrained_layout=True)
  for r,axs in zip(longer,axes):
    with np.load(r["path"]/"freeze_long.npz") as data:
      error = data["scores"][...,0]
      keep = error[0,0]==0
      rates = np.logical_and.accumulate(error[:,:,keep]==0,axis=0).mean(2)
      axs[0].plot(np.arange(len(rates))+512,rates[:,0],label="Kontrolle")
      axs[0].plot(np.arange(len(rates))+512,rates[:,1],label="Freeze",ls="--")
      axs[0].set(title=f"{label(r)}",ylabel="Durchgehend exakt",ylim=(-.05,1.05))
      axs[0].legend(fontsize=8)
      response = data["response"][:,keep].mean(1)
      for j,title in enumerate(("h-RMS-Differenz","zirkuläre |Δθ|","|ΔLogit|")):
        axs[j+1].plot(data["probe_steps"]+512,response[:,j],marker=".")
        axs[j+1].set_title(title)
      for ax in axs:
        ax.set_xlabel("Automatenschritt")
  fig.suptitle("Gepaarter Langzeit-Freeze ab t = 512")
  save(fig,"08_Langzeit_Freeze.png")


def final_comparison(rows):
  manifest = read(RUNS/"manifest.json")
  if not manifest:
    return
  selected = set(manifest["analysis"])
  rows = [r for r in rows if r["path"].relative_to(ROOT).as_posix() in selected]
  groups = defaultdict(list)
  for r in rows:
    c = r["cfg"]
    groups[c["glyph"],c["scope"],c["dose"],r["stage"]].append(r)
  fig,axs = plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
  labels = [f"{g} {s} λ={d:g}\n{stage}" for g,s,d,stage in sorted(groups)]
  buckets = [groups[key] for key in sorted(groups)]
  x = np.arange(len(buckets))
  rates = [np.mean([robust(r) for r in group]) for group in buckets]
  axs[0,0].bar(x,rates,color=[COLORS[0] if key[0]=="F" else COLORS[1] for key in sorted(groups)])
  for i,group in enumerate(buckets):
    axs[0,0].text(i,rates[i]+.015,f"{sum(robust(r) for r in group)}/{len(group)}",ha="center",fontsize=8)
  axs[0,0].set(ylim=(0,1.15),title="Robuste Netze je Trainingsgruppe",ylabel="Anteil Trainingsreplikate")
  for i,group in enumerate(buckets):
    for r in group:
      t = r["test"]
      axs[0,1].scatter(i,results(r)["continuous"]/t["samples"],
                       marker=("o","^","s")[r["cfg"]["replica"]],color=COLORS[0])
      axs[1,0].scatter(i,max(1e-10,angle(r,"Figur")),marker=("o","^","s")[r["cfg"]["replica"]],color=COLORS[0])
      axs[1,1].scatter(i,max(1e-10,t["regions"]["Figur"]["h_rms"]),
                       marker=("o","^","s")[r["cfg"]["replica"]],color=COLORS[1])
  axs[0,1].set(ylim=(-.05,1.05),title="Langzeitrobustheit jedes Netzes",ylabel="Exakte Teststarts / 256")
  axs[1,0].set(yscale="log",title="Reife Winkelbewegung auf der Figur",ylabel="RMS(Δθ), rad/Schritt")
  axs[1,1].set(yscale="log",title="Reife h-Dynamik auf der Figur",ylabel="Zeitliche h-RMS-Streuung")
  for ax in axs.flat:
    ax.set_xticks(x)
    ax.set_xticklabels(labels,rotation=70,ha="right",fontsize=7)
  fig.suptitle("Abschließender Protokollvergleich · F mit Langzeiterweiterung, J ohne Erweiterung")
  save(fig,"09_Finaler_Protokollvergleich.png")


if __name__=="__main__":
  all_rows = archive()
  tested = [r for r in all_rows if results(r)]
  write_tables(all_rows)
  write_report(all_rows,tested)
  training_plot(all_rows)
  if tested:
    tested_plots(tested)
    with_dynamics = [r for r in tested if all((r["path"]/name).is_file()
                     for name in ("dynamics.npz","example_0.npz"))]
    if with_dynamics:
      best_maps(with_dynamics)
    interventions(tested)
    final_comparison(tested)
