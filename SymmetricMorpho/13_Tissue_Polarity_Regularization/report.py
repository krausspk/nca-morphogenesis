"""CPU-only tables, three scientific figures and a complete German report."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


ROOT = Path(__file__).resolve().parent
ARMS = ("K","M","A","MA")
REGIONS = ("Figur","Rand","Umgebung","Fern")
COLORS = dict(zip(ARMS,("#444444","#0072b2","#d55e00","#009e73")))


def read(path):
  return json.loads(path.read_text(encoding="utf-8-sig"))


def tsv(name,rows):
  keys = list(dict.fromkeys(k for row in rows for k in row))
  with (ROOT/name).open("w",newline="",encoding="utf-8") as f:
    writer = csv.DictWriter(f,keys,delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)


def fmt(x):
  if x is None:
    return "—"
  if isinstance(x,float):
    return f"{x:.5g}"
  return str(x)


def table(headers,rows):
  return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|",*
    ["| "+" | ".join(fmt(v) for v in row)+" |" for row in rows]])


def datasets():
  formations,regional,individual,channels,history = [],[],[],[],[]
  for arm in ARMS:
    run = ROOT/"runs"/arm
    for budget,path in ((400,run/"budget_400"),(800,run)):
      best = read(path/"best.json")
      for p in sorted(path.glob("test_*.json"),key=lambda p:int(p.stem.split("_")[-1])):
        r = read(p)
        for pose,row in [("all",r),*r["per_pose"].items()]:
          formations.append(dict(arm=arm,budget=budget,selected_update=best["update"],
            horizon=r["steps"],seed=r["seed"],pose=pose,
            **{k:v for k,v in row.items() if k!="seed" and (isinstance(v,(int,float)) or v is None)}))
      for p in sorted(path.glob("dynamics_*.json"),key=lambda p:tuple(map(int,p.stem.split("_")[1:]))):
        r = read(p)
        common = dict(arm=arm,budget=budget,selected_update=best["update"],start=r["start"],end=r["end"],
          samples=r["samples"],exact_through_window=r["morphology_exact_through_window"])
        for region,values in r["regions"].items():
          regional.append(dict(**common,region=region,**values))
        for i,values in enumerate(r["individual"]):
          for region,measurements in values.items():
            individual.append(dict(**common,organism=i,phi=i*90,region=region,
              **{k:v for k,v in measurements.items() if not isinstance(v,list)}))
        with np.load(p.with_suffix(".npz")) as raw:
          for i in range(4):
            for k,region in enumerate(REGIONS):
              for c in range(16):
                take = raw["regions"]==k
                channels.append(dict(**common,organism=i,phi=i*90,region=region,channel=c,
                  rms=float(raw["channel_rms"][i,take,c].mean()),
                  step_rms=float(raw["channel_step"][i,take,c].mean())))
    for r in read(run/"history.json"):
      history.append(dict(arm=arm,**{k:v for k,v in r.items() if not isinstance(v,(list,dict))}))
  tsv("formation.tsv",formations)
  tsv("regional.tsv",regional)
  tsv("individual_regions.tsv",individual)
  tsv("channels.tsv",channels)
  tsv("history.tsv",history)
  return formations,regional


def save(fig,name):
  fig.savefig(ROOT/name,dpi=160,facecolor="white")
  plt.close(fig)


def figure1():
  fig,axes = plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
  for arm in ARMS:
    run = ROOT/"runs"/arm
    history = read(run/"history.json")[1:]
    for ax,key in zip(axes[0],("loss_morph","loss_motion","loss_anchor")):
      ax.plot([r["update"] for r in history],[r[key] for r in history],"o-",color=COLORS[arm],label=arm,ms=3)
    with np.load(run/"test_128.npz") as raw:
      first = raw["first_exact"]
      t = np.arange(49)
      axes[1,0].plot(t,((first[:,None]>=0)&(first[:,None]<=t)).mean(0),color=COLORS[arm],label=arm)
    for ax,end in ((axes[1,1],512),(axes[1,2],4096)):
      if not (run/f"test_{end}.npz").exists():
        continue
      with np.load(run/f"test_{end}.npz") as raw:
        first,fail = raw["first_exact"],raw["first_failure"]
        early = (first>=0)&(first<=48)
        t = np.arange(48,end+1)
        alive = ((fail[:,None]<0)|(fail[:,None]>t))&early[:,None]
        ax.plot(t,alive.mean(0),color=COLORS[arm],label=f"{arm}: {alive[:,-1].sum()}/{len(first)}")
  for ax,title in zip(axes[0],("Morphologie-Loss","Bewegungs-Loss (ungewichtet)","Anchor-Loss (ungewichtet)")):
    ax.set_title(title)
    ax.set_xlabel("Neue Adam-Updates")
    ax.axvline(400,color="gray",ls=":",lw=1)
  axes[0,0].set_yscale("log")
  axes[0,0].legend(ncol=4,fontsize=9)
  for ax,title in zip(axes[1],("Formation bis t=48 · 64 Starts","Durchgehend exakt · dieselben 64 Starts","Durchgehend exakt · 128 neue Starts")):
    ax.set_title(title)
    ax.set_xlabel("Automatenschritt t")
    ax.set_ylabel("Anteil aller Starts")
  axes[1,0].set_ylim(0,1.03)
  for ax in axes[1,1:]:
    ax.set_ylim(.95,1.004)
    ax.legend(loc="lower left",fontsize=9)
  axes[1,2].text(.98,.05,"A: vorab nicht für Langzeittest gewählt",transform=axes[1,2].transAxes,ha="right",fontsize=8)
  for ax in axes.ravel():
    ax.grid(alpha=.2)
  fig.suptitle("Gepaarte Nachtrainingsarme · 800 Updates je Arm\nLosswerte: geloggter Einzelbatch je100 Updates; Tests: früh ausgewählte Checkpoints",fontsize=14)
  save(fig,"01_formation_preservation.png")


def figure2():
  fig,axes = plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
  panels = ((0,48,"angle_rms","Früh: Winkel-Schritt-RMS","rad/Schritt"),
    (256,512,"angle_rms","Spät: Winkel-Schritt-RMS","rad/Schritt"),
    (256,512,"mean_net_turns","Spät: signierte Netto-Umdrehungen","Umdrehungen / 256 Schritte"),
    (0,48,"anchor_abs_error","Früh: Abstand zur Startpolarität","rad"),
    (256,512,"anchor_abs_error","Spät: Abstand zur Startpolarität","rad"),
    (256,512,"temporal_angle_R","Spät: zeitliche Winkelkonzentration","R pro Zelle"))
  for ax,(start,end,key,title,unit) in zip(axes.ravel(),panels):
    for i,arm in enumerate(ARMS):
      r = read(ROOT/"runs"/arm/f"dynamics_{start}_{end}.json")
      x = np.arange(4)+(i-1.5)*.19
      y = [r["regions"][region][key] for region in REGIONS]
      ax.bar(x,y,width=.18,color=COLORS[arm],label=arm)
      # Four matched organisms, no invented training-replicate error bars.
      for j in range(4):
        ax.plot(x+(j-1.5)*.022,[r["individual"][j][region][key] for region in REGIONS],".",color="black",alpha=.4,ms=3)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(REGIONS)
    ax.set_title(title)
    ax.set_ylabel(unit)
    ax.grid(axis="y",alpha=.2)
  axes[0,0].legend(ncol=4,fontsize=9)
  fig.suptitle("Regionale Polaritätsdynamik · vier gepaarte Starts, einer je φ\nPunkte: einzelne Organismen; alle Messungen an den ausgewählten Checkpoints",fontsize=14)
  save(fig,"02_regional_polarity.png")


def figure3():
  fig,axes = plt.subplots(4,4,figsize=(15,13),constrained_layout=True)
  region_colors = ("#aa3377","#ee7733","#0077bb","#228833")
  for row,arm in enumerate(ARMS):
    run = ROOT/"runs"/arm
    r = read(run/"dynamics_256_512.json")
    with np.load(run/"dynamics_256_512.npz") as raw:
      angle_rms = raw["angle_rms"][0]
      h_rms = raw["h_rms"][0]
      regions = raw["regions"]
      channels = raw["channel_rms"].mean(0)
    with np.load(run/"example_256_512.npz") as raw:
      theta = raw["theta"][-1]
    fields = (theta,angle_rms,np.maximum(h_rms,1e-9))
    norms = (dict(vmin=0,vmax=2*np.pi,cmap="twilight"),dict(vmin=0,vmax=.2,cmap="magma"),dict(norm=LogNorm(1e-9,.1),cmap="viridis"))
    goal = np.roll((regions==0).reshape(24,24),(12,12),(0,1))
    for col,(field,kw) in enumerate(zip(fields,norms)):
      ax = axes[row,col]
      im = ax.imshow(np.roll(field.reshape(24,24),(12,12),(0,1)),**kw)
      ax.contour(goal.astype(float),levels=[.5],colors="white",linewidths=.6)
      ax.set_xticks([])
      ax.set_yticks([])
      bar = fig.colorbar(im,ax=ax,shrink=.75)
      if col==0:
        bar.set_ticks((0,np.pi,2*np.pi))
        bar.set_ticklabels(("0","π","2π"))
    axes[row,0].set_ylabel(f"{arm} · Figur exakt {r['morphology_exact_through_window']}/4\nim Fenster 256…512",fontsize=10)
    for i,region in enumerate(REGIONS):
      axes[row,3].plot(np.arange(16),np.maximum(channels[regions==i].mean(0),1e-10),".-",color=region_colors[i],label=region,ms=3)
    axes[row,3].set_yscale("log")
    axes[row,3].set_ylim(1e-10,1)
    axes[row,3].set_xticks((0,4,8,12,15))
    axes[row,3].set_xlabel("h-Kanal")
    axes[row,3].grid(alpha=.2)
  for ax,title in zip(axes[0],("θ−φ bei t=512 [rad]","Winkel-RMS 256…512 [rad/Schritt]","h-RMS 256…512 · 16D","Alle16 Kanäle · vier Starts")):
    ax.set_title(title,fontsize=10)
  axes[0,3].legend(fontsize=8)
  fig.suptitle("Ausgewählte Checkpoints: Winkelkarten und verborgene Dynamik\nKarten: gleicher Zusatzstart (φ=0), Seed zentriert; Kontur: Ziel-F. h-Kartenboden10⁻⁹. Kanalplots: Mittel über vier Starts.",fontsize=13)
  save(fig,"03_hidden_dynamics_maps.png")


def report(formations,regional):
  audit = read(ROOT/"audit.json")
  phase4 = read(ROOT/"phase4_complete.json")
  totals = [r for r in formations if r["pose"]=="all"]
  lines = ["# Ergebnisse Task 13: ruhigere Polarität beim erhaltenen F", "",
    "Die Bewegungsstrafe dämpft die ferne Hintergrundrotation deutlich, beseitigt sie bei den geprüften Dosen und Budgets aber nicht. M erhält in 128/128 neuen Starts das vorgeschriebene F ab erster Bildung bis t=4096 exakt. Die ebenfalls nachtrainierte Kontrolle K erreicht 128/128. MA erreicht 127/128; der reine Hintergrundanker A beruhigt die späte ferne Rotation kaum und wurde nach dem dokumentierten Auswahlplan nicht bis4096 getestet.", "",
    "Dies sind vier gepaarte Fine-Tuning-Arme desselben erfolgreichen Ausgangsnetzes. Die Teststarts variieren Seedort, h-Rauschen und vorgegebene Polarität; sie sind keine unabhängigen Trainingsreplikate. Ein allgemeiner Vorteil beim Lernen von Grund auf ist damit nicht geprüft.", "", "## Budgets und frühe Auswahl", "",
    "Je Arm 400, anschließend einmalig insgesamt800 neue Adam-Updates (3200 insgesamt). Identische Daten, frischer identischer Adam zu Beginn, LR0,0001, Batch8. Die Auswahl erfolgt allein durch 32 feste frühe Validierungsstarts. Update0 wurde überall als Quellenkandidat geprüft und bei keinem Arm ausgewählt. Keine Dosisänderung: λm=λa=0,01. Gewichte und vollständige Zustände des 400er-Zwischenschritts sind erhalten.", ""]
  rows = []
  for arm in ARMS:
    run = ROOT/"runs"/arm
    b400,b800 = read(run/"budget_400"/"best.json"),read(run/"best.json")
    h = read(run/"history.json")
    rows.append([arm,b400["update"],b800["update"],b800["continuous32_48"],b800["mean_iou32_48"],h[-1]["train_seconds"],h[-1]["peak_gpu_mib"]])
  lines += [table(["Arm","Gewählt bei Budget400","Gewählt bei Budget800","Früh exakt /32","Früh Soft-IoU","Training s /800","Peak CUDA MiB"],rows),"",
    "`01_formation_preservation.png` zeigt die Verlaufswerte. Die Verluste stammen jeweils vom geloggten Trainingsbatch, keine geglätteten Populationserwartungen. Der bei MA auf Update800 sichtbare Morphologieverlustanstieg bleibt dokumentiert; der unabhängige Test verwendet gemäß dem vorab festgelegten Kriterium den früheren besten Checkpoint.","",
    "## Unabhängige Formation und Formerhaltung", "",
    "Durchgehend bedeutet null Fehlerpixel in jedem Schritt seit der **allerersten** exakten Formation bis zum Horizont. Eine spätere Erholung macht einen früheren Fehler nicht rückgängig. Der Nenner umfasst alle Starts. Alle Erfolge verlangen die durch φ vorgeschriebene Pose und Position.","",
    table(["Budget","Arm","bis t","Starts","Formation ≤48","Durchgehend","Exakt am Ende","Nach Bildung ausgefallen","Erholt","Endfehler max"],
      [[r[k] for k in ("budget","arm","horizon","samples","formed48","continuous_formed48","end_exact","formed_then_failed","recovered","end_max_errors")] for r in totals]),"",
    "Die 400er-Kandidaten wurden für alle Arme bis128 getestet, dann eingefroren archiviert. Die einmalige Fortsetzung war begründet, weil M und MA bereits die Stabilitätsschwelle bestanden und die ferne Rotation messbar sank; der Bewegungs-Loss zeigte noch einen positiven Trend. Der stärkere spätere Rückgang bei MA geht zugleich mit einzelnen Erhaltungsfehlern einher. Eine perfekte frühe Validierung allein reicht deshalb nicht.","",
    "### Vier vorgeschriebene Posen (endgültige Kandidaten)","",
    table(["Arm","bis t","0°","90°","180°","270°","Neue Kohorte?"],
      [[arm,end,*[f"{read(ROOT/'runs'/arm/f'test_{end}.json')['per_pose'][str(k*90)]['continuous_formed48']}/{read(ROOT/'runs'/arm/f'test_{end}.json')['per_pose'][str(k*90)]['samples']}" for k in range(4)],"ja,128 neue" if end==4096 else "64 gemeinsame"]
       for arm in ARMS for end in (128,512,4096) if (ROOT/"runs"/arm/f"test_{end}.json").exists()]),"",
    "Die zusätzliche unabhängige 512-Validierung erreichte für M, A und MA jeweils32/32. Der **vor** ihr und vor den Langzeittests fixierte Plan wählte danach die zwei stabilen regulierten Kandidaten mit geringster später ferner Winkel-RMS: M und MA. Alle drei regulierten Arme und ihre 512er-Testzahlen bleiben ausgewiesen. Für A entfielen der 4096er-Kohortentest und die lange Dynamik. Es gab keine weiteren Trainingsupdates, alternativen Dosen, Checkpointsuche anhand der Tests oder vollständige Task-7-Trajektorienanalyse.","",
    "### Einzelne Erhaltungsfehler",""]
  for arm in ARMS:
    for end in (512,4096):
      p = ROOT/"runs"/arm/f"test_{end}.npz"
      if not p.exists():
        continue
      with np.load(p) as raw:
        failures = np.flatnonzero(raw["first_failure"]>=0)
        if not len(failures):
          continue
        for i in failures:
          lines.append(f"- {arm}, t≤{end}, Organismus {i}, φ={raw['pose'][i]*90}°: erste exakte Form t={raw['first_exact'][i]}, erster Fehler t={raw['first_failure'][i]}, erste Erholung t={raw['first_recovery'][i]}, Endfehler {raw['errors'][i,-1]}. Maximal {raw['errors'][i,int(raw['first_exact'][i]):].max()} Fehlerpixel nach Bildung.")
  lines += ["", "## Regionale Winkel und verborgene Zustände", "",
    "Vier zusätzliche gepaarte Organismen, einer je φ. Regionen: Figur20, direkter Rand39, Abstand2–7:244, fern≥8:273 Zellen. Früh: Winkelinkremente1…48 und h0…48; spät256…512; lang1024…4096. Die folgende Tabelle enthält Mittelwerte der regionalen Statistiken über die vier Organismen. Rohdaten einschließlich individueller Abweichungen stehen in `individual_regions.tsv`. `regional.tsv` enthält zusätzlich alle 400er-Messungen.","",
    table(["Arm","Fenster","Figur exakt im Fenster /4","Region","θ-RMS rad/Schritt","Netto-Umdr.","Ankerabstand rad","h-RMS16D","h-Schritt-RMS"],
      [[r['arm'],f"{r['start']}…{r['end']}",r['exact_through_window'],r['region'],r['angle_rms'],r['mean_net_turns'],r['anchor_abs_error'],r['h_rms'],r['h_step']]
        for r in regional if r['budget']==800]),"",
    "Frühe Fenster enthalten erwartungsgemäß die Bildung der Figur; fehlende durchgehende Exaktheit in 0…48 ist dort kein Erhaltungsfehler. Späte/alte Diagnostikfenster müssen anhand der daneben ausgewiesenen Exaktheit beurteilt werden. Winkelmuster innerhalb des F werden ausschließlich beschrieben, niemals an einem Sollwinkel bewertet.","",
    "### Ferner Hintergrund im gemeinsamen Fenster256…512",""]
  late = {a:read(ROOT/"runs"/a/"dynamics_256_512.json")["regions"]["Fern"] for a in ARMS}
  long_k = read(ROOT/"runs"/"K"/"dynamics_1024_4096.json")["regions"]["Fern"]
  long_m = read(ROOT/"runs"/"M"/"dynamics_1024_4096.json")["regions"]["Fern"]
  lines += [f"M senkt die ferne Winkel-RMS im Fenster256…512 um {100*(1-late['M']['angle_rms']/late['K']['angle_rms']):.1f}%. Im langen Fenster1024…4096 bleibt die Reduktion bei {100*(1-long_m['angle_rms']/long_k['angle_rms']):.1f}%: {long_k['angle_rms']:.5f}→{long_m['angle_rms']:.5f}rad/Schritt. Die mittleren Netto-Umdrehungen ändern sich dort von {long_k['mean_net_turns']:.2f} auf {long_m['mean_net_turns']:.2f}. Das ist eine langsamere fortlaufende Rotation, kein Stillstand.",""]
  lines += [table(["Arm","θ-RMS","Reduktion zu K","Rotierender Anteil","Zeitliches R","Räumliches R","Nachbar-PLV","Nachbar-cos","Ankerkosten"],
    [[a,late[a]['angle_rms'],f"{100*(1-late[a]['angle_rms']/late['K']['angle_rms']):.1f}%",late[a]['rotating_fraction'],late[a]['temporal_angle_R'],late[a]['angle_spatial_R'],late[a]['local_lock'],late[a]['neighbor_cos'],late[a]['anchor_cost']] for a in ARMS]),"",
    "Auch nach der Dämpfung rotieren die fernen Zellen im späten Fenster weiter. Der mittlere absolute Abstand zur Anfangspolarität bleibt ungefähr π/2 und die Ankerkosten ungefähr1: keine dauerhafte Rückkehr zu φ. Der reine Anker wirkt nur im beaufsichtigten frühen Fenster und setzt sich hier nicht als später Winkelanker durch. Die Bewegungsstrafe ist der wirksame Dämpfungsanteil dieses Vergleichs; MA liefert keinen Beleg, dass zusätzliches Anchoring die Rotation beseitigt.","",
    "Eine hohe zeitliche Nachbar-PLV bedeutet konstante relative Phasen, auch bei fortgesetzter gemeinsamer Rotation. Sie ist weder Stillstand noch zwingend gleiche Nachbarrichtung. Räumliches R und mittleres Nachbar-cos erlauben diese Unterscheidung. Die früher fast räumlich einheitliche Rotation kann nach Fine-Tuning stark unterschiedliche, aber zeitlich gebundene Phasen haben.","",
    "### Alle16 h-Komponenten und mögliche Kompensation", "",
    "`channels.tsv` enthält pro Organismus, Region und Kanal die zeitliche RMS und Schritt-RMS; die NPZ-Dateien die vollständigen Zellstatistiken, räumliche Gradienten, lokale PCA, Logit-Streuung und Sättigungen. `03_hidden_dynamics_maps.png` zeigt sämtliche16 Kanal-RMS im späten Fenster. Der ferne h-Hintergrund bleibt bei allen vier Armen praktisch zeitkonstant, während θ weiter rotiert. Es gibt dort keinen Hinweis auf eine Verlagerung der unterdrückten Winkelbewegung in erhöhte h-Dynamik. Die h-Dynamik in Figur und Rand ist hiervon getrennt zu beurteilen und ist keine einheitliche Funktion der θ-Bewegung.","",
    table(["Arm","Fenster","Region","h-RMS","RMSΔh","Räumlicher Gradient","PCA-PR aktiv","Logit-SD","Readout gesättigt","h gesättigt"],
      [[r['arm'],f"{r['start']}…{r['end']}",r['region'],r['h_rms'],r['h_step'],r['gradient'],r['cell_pr'],r['logit_sd'],r['saturation'],r['h_saturation']] for r in regional if r['budget']==800 and r['start']>0]),"",
    "Nahezu konstantes fernes h hat keine verlässlich schätzbare lokale PCA-Dimension; fehlende PR-Werte sind als solche belassen. Numerische Float32-Reste im Bereich etwa10⁻⁸ sind kein belastbarer dynamischer Effekt. Spektren/Korrelationen sind nur ergänzende deskriptive Messungen und werden für praktisch konstante Signale maskiert.","",
    "## Audit, Reproduktion und Aufwand", "",
    f"Alle Implementierungsprüfungen bestanden: Periodizität/Modulo, Normalisierung, Gradienten, F-Maskierung, vier gemeinsame Rotationen, bitgleicher K-Referenzschritt und bitgleiche Wiederaufnahme. MA-Smoke: {audit['smoke']['seconds_per_update']:.5f}s/Update, {audit['smoke']['peak_allocated_mib']:.1f}MiB CUDA-Peak. Details und Float32-Abweichungen stehen in `audit.json`; Gradientenmessungen in `calibration.json`.","",
    f"Training aller vier Arme zusammen: {sum(read(ROOT/'runs'/a/'history.json')[-1]['train_seconds'] for a in ARMS):.2f}s geloggte Update-Walltime, einschließlich Datenzug und Losslogging, ohne Validierung und Graph-Capture. Phase4: Kohortenauswertungen zusammen {phase4['evaluated_cohorts_seconds']:.2f}s; wiederaufgenommener Analyseprozess {phase4['elapsed_seconds']:.2f}s. Die ergänzten Dynamikberichte enthalten jeweils ihre eigene Walltime. Die vorherigen 128er-/400er-Analysen besitzen keine separat instrumentierte Gesamtdauer; dafür wird keine Kernelzeit erfunden. Alle GPU-Jobs liefen seriell auf der zugewiesenen physischen GPU1.","",
    "Die erste Phase4-Ausführung beendete alle Kohortentests und stoppte anschließend vor der Dynamikanalyse wegen einer lokalen Variablen namens `time`, die das importierte Modul überschattete. Nach Umbenennung wurden die bereits gespeicherten, hashgeprüften Testergebnisse wiederverwendet. Auswahlplan und Langzeit-Auswahl wurden nicht nachträglich geändert; ursprünglicher Fehlerlog `phase4_attempt1.log`, Fortsetzungslog `phase4.log`. Dies beeinflusste weder Training noch Kohortenergebnisse.","",
    "`verify.py` prüft Quellhash, byteidentische Architektur/Ziele/Protokoll, gleiche Anfangs- und Optimizerzustände, alle800 tatsächlichen Updates je Arm, gepaarte Generatorzustände und Testeingaben, Auswahlkriterium, archivierte Prüfsummen, strenge Erfolgsmetriken und die exakte128→512-Fortsetzung. Die Datei `verification.json` dokumentiert den Lauf; `manifest.sha256` sichert die gelieferten Dateien.","",
    "## Schlussfolgerung und Grenzen", "",
    "Die zentrale Frage ist teilweise positiv beantwortet: Mit der Bewegungsstrafe lässt sich die Hintergrundrotation in diesem bereits erfolgreichen Modell deutlich dämpfen und zugleich seine vierfach vorgegebene F-Morphogenese bis4096 in sämtlichen128 geprüften Starts erhalten. Eine Beseitigung der fortlaufenden Rotation oder eine langfristige Bindung der Außenwinkel an φ wurde nicht erreicht. MA zeigt zudem einen seltenen Erhaltungsfehler; A ist kein Nachweis einer beruhigten Lösung.","",
    "Geprüft wurden ein Ausgangsnetz, eine gemeinsame Dosis und höchstens800 neue Updates je Arm. Die Messungen belegen beobachtete Zuverlässigkeit auf den angegebenen Starts und Horizonten, keine mathematische Stabilitätsgarantie oder allgemeine Replikationsrate. Weitere Dosen, Trainingsfenster jenseits48 oder unabhängige Neutrainings wären separate Experimente und wurden hier nicht durchgeführt.","",
    "![Formation und Erhaltung](01_formation_preservation.png)","",
    "![Regionale Polaritätsdynamik](02_regional_polarity.png)","",
    "![Verborgene Dynamik und Winkelkarten](03_hidden_dynamics_maps.png)",""]
  correction = read(ROOT/"diagnostic_correction.json")
  timing = read(ROOT/"timing.json")
  lines += ["## Ergänzende Diagnosekorrektur und vollständige Zeitbilanz","",
    "Bei der abschließenden Konsistenzprüfung fiel auf, dass die zusätzliche Vier-Pose-Diagnose ihren Tensor außerhalb des CUDA-Graphs neu zuwies. Dadurch blieben diese **diagnostischen** Fehlerzahlen innerhalb eines Rolloutabschnitts stehen. Der primäre vorgeschriebene Fehlerpixel-/Soft-IoU-Stream und die frühe Checkpointvalidierung verwenden andere Tensoren und waren davon nicht betroffen. `Observer` hält nun einen festen Speicherpuffer und aktualisiert ihn per `copy_`.","",
    f"Alle {len(correction['cohorts'])} betroffenen Kohortenauswertungen wurden wiederholt. Für **jedes** gespeicherte Array außer der korrigierten Vier-Pose-Diagnose wurde bitgleiche Identität mit der Originalauswertung geprüft: Fehlerpixel, Soft-IoU, Ereignisse, Anfangs- und Endzustände, Posen und Beispielframes. Alle Formation-/Erhaltungszahlen und sämtliche Auswahlentscheidungen blieben unverändert. Die Originaldateien stehen jeweils in `diagnostic_originals/`; das 400er-Archiv hat einen transparent ergänzten Prüfsummenindex einschließlich des ursprünglichen Index. Details und vorher/nachher SHA-256: `diagnostic_correction.json`. Zusatzaufwand: {correction['elapsed_seconds']:.2f}s Prozess-Walltime einschließlich Prüfung und Ausgabe. Der Diagnosefehler wurde auch in die isolierte Auswertungsimplementierung korrigiert; ältere Aufgabenordner bleiben unverändert.","",
    table(["Stufe","Prozess-Walltime s (ca.)"],[[r['stage'],r['wall_seconds']] for r in timing['stages']]),"",
    "Diese historischen Stufenzeiten wurden auf dem Server aus Erstellzeit des jeweiligen Logs bis zur abgeschlossenen Ergebnisdatei rekonstruiert (Startauflösung1s). Sie enthalten Graph-Setup, Validierung und Ausgabe; sie sind keine CUDA-Profiler-Kernelzeiten. Phase4-Kohorten, anschließende Analyse und Diagnosewiederholung sind separat instrumentiert und oben angegeben. In Summe liegt der GPU-Prozessaufwand einschließlich der Diagnosekorrektur in der Größenordnung weniger Minuten. SSH-/Transfer- und Berichtszeit gehören nicht zur Rechenzeit.",""]
  text = "\n".join(lines)
  for a,b in (("bis4096","bis t=4096"),("insgesamt800","insgesamt 800"),("je100","je 100"),("Alle16","Alle 16"),("alle16","alle 16"),("Fenster256","Fenster 256"),("Fenster1024","Fenster 1024")):
    text = text.replace(a,b)
  (ROOT/"ERGEBNISSE.md").write_text(text,encoding="utf-8")


if __name__=="__main__":
  formations,regional = datasets()
  figure1()
  figure2()
  figure3()
  report(formations,regional)
  print("Tables, three figures and ERGEBNISSE.md written.")
