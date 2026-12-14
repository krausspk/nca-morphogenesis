# -*- coding: utf-8 -*-
"""Survival analysis and descriptive hidden dynamics from stored data only."""
import csv
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare import ROOT,write

def table(name,rows):
  with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');out.writeheader();out.writerows(rows)

def km(times,events):
  output=[dict(age=0,at_risk=len(times),events=0,censored=0,survival=1.,lower95=1.,upper95=1.)]
  S=1.;greenwood=0.
  for age in np.unique(times):
    risk=int((times>=age).sum());d=int(((times==age)&events).sum());c=int(((times==age)&~events).sum())
    S*=1-d/risk
    if d and risk>d:
      greenwood+=d/(risk*(risk-d))
    low=high=S
    if 0<S<1:
      se=math.sqrt(greenwood)/abs(math.log(S));ll=math.log(-math.log(S))
      low=math.exp(-math.exp(ll+1.95996398454*se));high=math.exp(-math.exp(ll-1.95996398454*se))
    output.append(dict(age=int(age),at_risk=risk,events=d,censored=c,survival=S,lower95=low,upper95=high))
  return output

def main():
  run=json.loads((ROOT/'run.json').read_text());assert run['complete']
  plan=json.loads((ROOT/'plan.json').read_text());life=json.loads((ROOT/'lifetimes_raw.json').read_text())
  traces=sorted((ROOT/'traces').glob('part_*.npz'));parts=[np.load(p) for p in traces]
  t=np.concatenate([p['t'] for p in parts]);errors=np.concatenate([p['errors'] for p in parts]);margins=np.concatenate([p['min_margin'] for p in parts]);locations=np.concatenate([p['min_location'] for p in parts])
  assert np.array_equal(t,np.arange(run['last_time']+1)) and errors.shape==(len(t),64)
  rows=[];sites=np.zeros((24,24),int);fp=np.zeros_like(sites);fn=np.zeros_like(sites)
  eventchecks=json.loads((ROOT/'event_checks.json').read_text()) if (ROOT/'event_checks.json').exists() else []
  for rec in life:
    i=rec['organism'];event=rec['first_error'];conf=rec['confirmation'];row=dict(rec)
    row.update(confirmation_window_length=16,censored=bool(rec['formed'] and not rec['event']),first_error_FP=0,first_error_FN=0,
      first_error_sites='',followup_available=0,repair_time=-1,persistent_during_available_followup=False,spread_during_available_followup=False)
    if rec['event']:
      e=np.load(ROOT/'events'/f'event_{i:02d}.npz');sites+=e['wrong'];fp+=e['false_positive'];fn+=e['false_negative']
      coords=np.argwhere(e['wrong']);row['first_error_sites']=';'.join(f'u={int((c+12)%24-12)},v={int((-r+12)%24-12)}' for r,c in coords)
      row['first_error_FP']=int(e['false_positive'].sum());row['first_error_FN']=int(e['false_negative'].sum())
      available=min(64,run['last_time']-event);after=errors[event+1:event+available+1,i];repaired=np.flatnonzero(after==0)
      row['followup_available']=available;row['repair_time']=int(event+1+repaired[0]) if len(repaired) else -1
      row['persistent_during_available_followup']=bool(available and (after>0).all())
      row['spread_during_available_followup']=bool(available and (after>errors[event,i]).any())
    rows.append(row)
  table('lifetimes.tsv',rows)
  formed=[r for r in rows if r['formed']];times=np.array([r['lifetime_or_censor'] for r in formed]);events=np.array([r['event'] for r in formed],bool)
  survival=km(times,events);table('kaplan_meier.tsv',survival)
  horizons=json.loads((ROOT/'horizons.json').read_text());table('horizon_summary.tsv',horizons)
  hidden=np.load(ROOT/'hidden_summaries.npz');ht=hidden['t'];step=hidden['step_RMS'];drift=hidden['drift_RMS'];means=hidden['region_mean16D']
  # NPZ retains full samples; a compact ensemble table avoids hundreds of thousands of redundant labels.
  ensemble=[]
  for j,time in enumerate(ht):
    row=dict(t=int(time))
    for a,name in enumerate(['all','black','white']):
      for metric,values in [('step',step),('drift',drift)]:
        row[f'{metric}_RMS_{name}_mean']=float(np.nanmean(values[j,:,a])) if np.isfinite(values[j,:,a]).any() else ''
        row[f'{metric}_RMS_{name}_SD']=float(np.nanstd(values[j,:,a],ddof=1)) if np.isfinite(values[j,:,a]).any() else ''
    ensemble.append(row)
  table('hidden_ensemble.tsv',ensemble)
  first=np.load(ROOT/'checkpoints'/'state_0000064.npz');last=np.load(ROOT/'checkpoints'/f"state_{run['last_time']:07d}.npz")
  h0=first['h'].astype('float64');h1=last['h'].astype('float64');target=first['target']
  spatial=np.sqrt(((h1-h0)**2).mean(-1));signed0=first['logits']*(target*2-1);signed1=last['logits']*(target*2-1)
  np.savez_compressed(ROOT/'spatial_summary.npz',drift_RMS_from64=spatial,target=target,signed_margin64=signed0,signed_margin_final=signed1,first_error_count=sites,first_error_FP=fp,first_error_FN=fn)
  sparse_margin_rows=[]
  for time in [64,256,1024,4096,16384,65536,run['last_time']]:
    path=ROOT/'checkpoints'/f'state_{time:07d}.npz'
    if path.exists():
      snap=np.load(path);margin=snap['logits']*(target*2-1)
      for i in range(64):
        sparse_margin_rows.append(dict(t=time,organism=i,min_margin=float(margin[i].min()),argmin=int(margin[i].argmin()),
          drift_from64_RMS=float(np.sqrt(((snap['h'][i].astype('float64')-h0[i])**2).mean()))))
  table('sparse_hidden_checks.tsv',sparse_margin_rows)
  median=next((r['age'] for r in survival if r['survival']<=.5),None)
  common=int(times.min()) if len(times) else None
  noevents=int(events.sum())==0
  summary=dict(organisms=64,formed=len(formed),formation_failures=64-len(formed),events=int(events.sum()),censored=int((~events).sum()),
    last_time=run['last_time'],formation_start_range=[min(r['formation_start'] for r in formed),max(r['formation_start'] for r in formed)],
    confirmation_range=[min(r['confirmation'] for r in formed),max(r['confirmation'] for r in formed)],
    observed_lifetime_range=[int(times.min()),int(times.max())],median_survival=median,common_followup_age=common,
    zero_event_common_age_one_sided95_lower=float(.05**(1/len(formed))) if noevents and formed else None,
    postconfirmation_min_margin=float(min(margins[r['confirmation']:,r['organism']].min() for r in formed)),
    final_min_margin_range=[float(margins[-1].min()),float(margins[-1].max())],
    hidden_final_step_RMS_mean=step[-1].mean(0).tolist(),hidden_final_step_RMS_range=[[float(step[-1,:,j].min()),float(step[-1,:,j].max())] for j in range(3)],
    hidden_final_drift_RMS_mean=np.nanmean(drift[-1],axis=0).tolist(),
    hidden_from64_final_spatial_RMS_mean=float(spatial.mean()),hidden_from64_final_whole_RMS_per_organism=[float(np.sqrt(((h1[i]-h0[i])**2).mean())) for i in range(64)],
    hidden_from64_final_whole_RMS_range=[float(np.sqrt(((h1-h0)**2).mean((1,2,3))).min()),float(np.sqrt(((h1-h0)**2).mean((1,2,3))).max())],
    first_error_precision_sensitive_count=sum(not c['float64_update_same_error_mask'] for c in eventchecks),
    conditional_hidden_analysis_applicable=int(events.sum())>=8,
    conditional_explanation='At least8 failures required; without events there is no first-error alignment, precursor comparison or aging-risk estimate',
    epistemic_status='observation for event counts and hidden norms; no asymptotic stability or aging mechanism established')
  write('summary.json',summary)
  if summary['conditional_hidden_analysis_applicable']:
    raise RuntimeError('Enough failures: conditional window retrieval and pooled PCA must be completed before reporting')
  figures(rows,survival,horizons,t,margins,ht,step,drift,target,spatial,signed0,signed1,sites,run)
  print(json.dumps(summary,indent=2))

def save(fig,name):
  fig.savefig(ROOT/name,dpi=165,bbox_inches='tight');plt.close(fig)

def figures(rows,survival,horizons,t,margins,ht,step,drift,target,spatial,signed0,signed1,sites,run):
  plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
  fig,axes=plt.subplots(1,3,figsize=(15,4.5))
  x=[r['age'] for r in survival];y=[r['survival'] for r in survival]
  axes[0].step(x,y,where='post',color='#2676a6');axes[0].plot(x[1:],y[1:],'+',color='black');axes[0].set_ylim(0,1.05)
  axes[0].set(xlabel='Alter seit Bestätigung (Updates)',ylabel='Kaplan–Meier: Überleben',title='Alle sichtbaren Fehler zählen; + rechtszensiert')
  for r in rows:
    if r['formed']:
      axes[1].plot([r['formation_start'],r['confirmation']],[r['organism']]*2,color='#2676a6',lw=2)
      axes[2].plot(r['lifetime_or_censor'],r['organism'],'x' if r['event'] else '>',color='red' if r['event'] else '#2676a6',ms=4)
  axes[1].set(xlabel='Globaler Schritt t',ylabel='Organismus-ID',title='16 vollständige korrekte Masken in Folge')
  axes[2].set(xlabel='Lebenszeit / Zensierungsalter',ylabel='Organismus-ID',title='> rechtszensiert; × Ausfall')
  axes[2].ticklabel_format(axis='x',style='plain',useOffset=False)
  ages=sorted({r['lifetime_or_censor'] for r in rows if r['formed']})
  if len(ages)<=5:
    axes[2].set_xticks(ages);axes[2].set_xticklabels([str(age) for age in ages])
  fig.suptitle(f"64 unabhängige Initialisierungen · Beobachtung bis t={run['last_time']:,}".replace(',','.'))
  fig.tight_layout();save(fig,'01_survival_and_formation.png')
  centered=lambda x:np.roll(x,(12,12),(0,1))
  extent=(-12.5,11.5,-11.5,12.5)
  fig,axes=plt.subplots(1,2,figsize=(11,4.5));axes[0].imshow(centered(target),cmap='Greys',vmin=0,vmax=1,extent=extent)
  axes[0].set_title('Vollständige F-Zielmaske\nSchwarze und weiße Pixel werden geprüft')
  axes[1].imshow(centered(sites),cmap='Reds',vmin=0,vmax=max(1,sites.max()),extent=extent)
  axes[1].set_title('Häufigkeit der ersten Fehlerpositionen')
  if not sites.any():
    axes[1].text(0,0,'Keine ersten Fehler beobachtet\nKeine Fehlerorte oder FP/FN-Verteilung\nschätzbar',ha='center',va='center',bbox=dict(facecolor='white',alpha=.9))
  for ax in axes:
    ax.set(xlabel='u (rechts)',ylabel='v (oben)')
  fig.tight_layout();save(fig,'02_first_error_map.png')
  fig,axes=plt.subplots(2,2,figsize=(13,9));colors=['#444444','#287db3','#b78832'];labels=['alle576 Zellen','20 schwarze Zielzellen','556 weiße Zielzellen']
  for a in range(3):
    for ax,values in [(axes[0,0],drift),(axes[0,1],step)]:
      good=np.isfinite(values[:,:,a]).any(1);data=values[good,:,a]
      mean=np.nanmean(data,axis=1);sd=np.nanstd(data,axis=1,ddof=1)
      ax.plot(ht[good],np.maximum(mean,1e-12),color=colors[a],label=labels[a]);ax.fill_between(ht[good],np.maximum(mean-sd,1e-12),np.maximum(mean+sd,1e-12),color=colors[a],alpha=.12)
      ax.set_yscale('log');ax.set_xscale('symlog',linthresh=100)
  axes[0,0].set_title('Drift ab individueller Bestätigung: Mittel ± SD');axes[0,0].set_ylabel('Komponenten-RMS')
  axes[0,1].set_title('Zeitliche Aktivität pro Update: Mittel ± SD');axes[0,1].legend(fontsize=8)
  selected=np.unique(np.r_[np.arange(min(257,len(t))),np.arange(260,len(t),100),len(t)-1])
  for i in range(64):
    axes[1,0].plot(t[selected],margins[selected,i],lw=.5,alpha=.25,color='#2676a6')
    axes[1,1].plot(ht,np.maximum(step[:,i,0],1e-12),lw=.6,alpha=.25,color='#2676a6')
  axes[1,0].axhline(0,color='red',ls=':');axes[1,0].set_title('Kleinster korrekter Logit-Abstand: alle64 Individuen');axes[1,0].set_ylabel('Minimum über alle576 Pixel')
  axes[1,1].set_title('Aktivität: alle64 individuellen Verläufe');axes[1,1].set_yscale('log')
  for ax in axes.flat:
    ax.set_xscale('symlog',linthresh=100);ax.set_xlim(0,run['last_time']);ax.set_xlabel('Kalenderzeit t seit Initialisierung');ax.grid(alpha=.15)
  fig.suptitle('Deskriptive verborgene Dynamik; keine nach Ausfallzeit ausgerichtete Alterungsanalyse\nGemeinsame Kalenderzeit; Driftreferenz je Organismus seine Bestätigung. Loggrafischer Boden 10⁻¹².',fontsize=12)
  fig.tight_layout(rect=(0,0,1,.93));save(fig,'03_hidden_dynamics_and_margins.png')
  fig,axes=plt.subplots(1,3,figsize=(15,4.8))
  margin_min=min(signed0.mean(0).min(),signed1.mean(0).min());margin_max=max(signed0.mean(0).max(),signed1.mean(0).max())
  for ax,data,title in zip(axes,[spatial.mean(0),signed0.mean(0),signed1.mean(0)],['16D-Drift vom frühen t=64 zum Ende\nmittleres Komponenten-RMS','Korrekte vorzeichenbezogene Logit-Marge\nMittel bei t=64','Korrekte vorzeichenbezogene Logit-Marge\nMittel am Beobachtungsende']):
    im=ax.imshow(centered(data),cmap='viridis',extent=extent,vmin=margin_min if ax!=axes[0] else None,vmax=margin_max if ax!=axes[0] else None)
    fig.colorbar(im,ax=ax,fraction=.045);ax.contour(np.arange(-12,12),np.arange(12,-12,-1),centered(target),levels=[.5],colors='white',linewidths=.6);ax.set_title(title,fontsize=10)
    ax.set(xlabel='u (rechts)',ylabel='v (oben)')
  fig.suptitle('Räumliche Übersicht über64 Organismen · weiße Kontur: schwarze Zielzellen, korrekt weißer Hintergrund eingeschlossen')
  fig.tight_layout();save(fig,'04_spatial_hidden_drift.png')

if __name__=='__main__':
  main()
