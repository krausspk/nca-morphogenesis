"""Pure analysis of the one preregistered local experiment; no simulation."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parent

def write_json(name,value):
  (ROOT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def table(name,rows):
  with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t')
    writer.writeheader();writer.writerows(rows)

def main():
  plan=json.loads((ROOT/'plan.json').read_text());raw=np.load(ROOT/'local_trajectories.npz')
  h=raw['h'].astype('float64');logits=raw['logits'].astype('float64');control=h[:,:,0]
  delta=h[:,:,1:]-control[:,:,None];dist=np.linalg.norm(delta,axis=-1)
  ratio=dist/dist[...,0,None];sync=(ratio[...,49:]<.01).all(-1)
  drift=np.linalg.norm(h-raw['initial_centers'][:,:,None,None],axis=-1)
  step=np.linalg.norm(np.diff(control,axis=2),axis=-1)
  dl=logits[:,:,1:]-logits[:,:,0,None];binary=logits>0
  same=binary[:,:,1:,-1]==binary[:,:,0,None,-1]
  remaining=same&(ratio[...,-1]>=.01)
  nonmonotone=(np.diff(ratio,axis=-1)>1e-5).any(-1)
  jac=raw['Jacobians'].astype('float64');rho=np.max(abs(np.linalg.eigvals(jac)),axis=-1)
  sigma=np.linalg.svd(jac,compute_uv=False)[...,0]
  residual=np.linalg.norm(raw['Jacobian_fn_values']-control[:,:,[0,64]],axis=-1)
  kink=np.min(abs(raw['Jacobian_hidden_preactivations']),axis=-1)<=1e-6
  near=step[:,:,48:].max(-1)<1e-5
  rows=[];aggregates=[];time_rows=[];controls=[];jacrows=[]
  for j,pos in enumerate(plan['positions']):
    for i,oid in enumerate(raw['organism_ids']):
      controls.append(dict(organism=int(oid),site=pos['name'],black_target=pos['black_target'],
        drift64=drift[i,j,0,-1],tail_step_mean=step[i,j,48:].mean(),tail_step_max=step[i,j,48:].max(),
        tail_step_min=step[i,j,48:].min(),near_stationary=bool(near[i,j]),
        residual64=residual[i,j,1],control_logit64=logits[i,j,0,-1],control_binary64=bool(binary[i,j,0,-1]),
        control_target_correct64=bool(binary[i,j,0,-1]==pos['black_target'])))
      for t,tau in enumerate((0,64)):
        jacrows.append(dict(organism=int(oid),site=pos['name'],tau=tau,rho=rho[i,j,t],sigma_max=sigma[i,j,t],
          rho_lt1_sigma_gt1=bool(rho[i,j,t]<1 and sigma[i,j,t]>1),residual=residual[i,j,t],relu_kink=bool(kink[i,j,t])))
    for k,cond in enumerate(plan['conditions'][1:]):
      r=ratio[:,j,k];s=sync[:,j,k];rr=remaining[:,j,k]
      for i,oid in enumerate(raw['organism_ids']):
        rows.append(dict(organism=int(oid),site=pos['name'],black_target=pos['black_target'],condition=cond['name'],
          actual_d0=dist[i,j,k,0],R64=r[i,-1],Rmin=r[i].min(),Rmax=r[i].max(),tau_max=int(r[i].argmax()),
          strong_sync=bool(s[i]),nonmonotone=bool(nonmonotone[i,j,k]),d64=dist[i,j,k,-1],
          control_drift64=drift[i,j,0,-1],pulse_drift64=drift[i,j,k+1,-1],delta_logit0=dl[i,j,k,0],delta_logit64=dl[i,j,k,-1],
          control_binary64=bool(binary[i,j,0,-1]),pulse_binary64=bool(binary[i,j,k+1,-1]),
          pulse_target_correct64=bool(binary[i,j,k+1,-1]==pos['black_target']),same_binary64=bool(same[i,j,k]),
          same_binary_R64_ge_001=bool(rr[i]),same_binary_any_h_difference=bool(same[i,j,k] and dist[i,j,k,-1]>0)))
      aggregates.append(dict(site=pos['name'],black_target=pos['black_target'],condition=cond['name'],n=8,
        R64_mean=r[:,-1].mean(),R64_SD=r[:,-1].std(ddof=1),R64_median=np.median(r[:,-1]),
        R64_min=r[:,-1].min(),R64_max=r[:,-1].max(),Rmin_mean=r.min(-1).mean(),Rmax_mean=r.max(-1).mean(),
        Rmax_overall=r.max(),strong_sync_count=int(s.sum()),nonmonotone_count=int(nonmonotone[:,j,k].sum()),
        same_binary_count=int(same[:,j,k].sum()),same_binary_R64_ge_001_count=int(rr.sum()),
        pulse_target_correct_count=int((binary[:,j,k+1,-1]==pos['black_target']).sum())))
      for tau in range(65):
        time_rows.append(dict(site=pos['name'],condition=cond['name'],tau=tau,n=8,R_mean=r[:,tau].mean(),
          R_SD=r[:,tau].std(ddof=1),R_min=r[:,tau].min(),R_max=r[:,tau].max(),
          d_pair_mean=dist[:,j,k,tau].mean(),control_drift_mean=drift[:,j,0,tau].mean(),
          pulse_drift_mean=drift[:,j,k+1,tau].mean(),delta_logit_mean=dl[:,j,k,tau].mean(),
          delta_logit_SD=dl[:,j,k,tau].std(ddof=1)))
  table('organism_results.tsv',rows);table('aggregate_results.tsv',aggregates);table('time_summary.tsv',time_rows)
  table('control_results.tsv',controls);table('jacobian_results.tsv',jacrows)
  np.savez_compressed(ROOT/'metrics.npz',d_pair=dist,R=ratio,strong_sync=sync,drift=drift,control_step=step,
    delta_logit=dl,binary=binary,rho=rho,sigma_max=sigma,residual=residual,near_stationary=near,
    same_binary64=same,same_binary_R64_ge_001=remaining,nonmonotone=nonmonotone)
  summary=dict(pulse_count=1152,strong_sync_total=int(sync.sum()),same_binary64_total=int(same.sum()),
    same_binary_R64_ge_001_total=int(remaining.sum()),same_binary_any_h_difference_total=int((same&(dist[...,-1]>0)).sum()),
    nonmonotone_total=int(nonmonotone.sum()),R64_range=[float(ratio[...,-1].min()),float(ratio[...,-1].max())],
    Rmax=float(ratio.max()),near_stationary_controls=int(near.sum()),control_count=96,
    control_target_correct64=int(sum(r['control_target_correct64'] for r in controls)),
    pulse_target_correct64=int(sum(r['pulse_target_correct64'] for r in rows)),
    tail_step_mean_range=[float(step[:,:,48:].mean(-1).min()),float(step[:,:,48:].mean(-1).max())],
    rho64_range=[float(rho[:,:,1].min()),float(rho[:,:,1].max())],
    sigma64_range=[float(sigma[:,:,1].min()),float(sigma[:,:,1].max())],
    rho64_lt1_count=int((rho[:,:,1]<1).sum()),rho64_lt1_sigma_gt1=int(((rho[:,:,1]<1)&(sigma[:,:,1]>1)).sum()),
    relu_kink_count=int(kink.sum()),sites=[])
  for j,p in enumerate(plan['positions']):
    summary['sites'].append(dict(site=p['name'],black_target=p['black_target'],
      sync_counts=sync[:,j].sum(0).tolist(),R64_mean=ratio[:,j,:,-1].mean(0).tolist(),
      same_binary_remaining_counts=remaining[:,j].sum(0).tolist(),
      control_drift64_mean=float(drift[:,j,0,-1].mean()),tail_step_mean=float(step[:,j,48:].mean()),
      tail_step_max=float(step[:,j,48:].max()),near_stationary_count=int(near[:,j].sum()),
      rho64_mean=float(rho[:,j,1].mean()),sigma64_mean=float(sigma[:,j,1].mean()),
      control_target_correct_count=int((binary[:,j,0,-1]==p['black_target']).sum())))
  write_json('summary.json',summary)
  figures(plan,ratio,sync,drift,step,rho,sigma,remaining)
  print(json.dumps(summary,indent=2))

def save(fig,name):
  fig.savefig(ROOT/name,dpi=170,bbox_inches='tight');plt.close(fig)

def figures(plan,ratio,sync,drift,step,rho,sigma,remaining):
  plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
  fig,ax=plt.subplots(figsize=(8,5))
  for row in range(3):
    for col in range(3):
      center=row==col==1;direct=(row==1)^(col==1)
      ax.add_patch(Rectangle((col,2-row),.98,.98,facecolor='#eda64b' if center else '#b4d6ea' if direct else '#dddddd'))
      label='Zentrum\nh(τ) frei' if center else { (0,1):'N: v+1\nrow−1',(2,1):'S: v−1\nrow+1',(1,0):'W: u−1',(1,2):'E: u+1'}.get((row,col),'Diagonal\nnicht verwendet')
      ax.text(col+.49,2-row+.49,label,ha='center',va='center')
  ax.set(xlim=(0,3),ylim=(0,3),aspect='equal');ax.axis('off')
  ax.set_title('Lokaler Test: acht Nachbarn konstant bei t=48\nNur vier kardinale Nachbarn wirken direkt; θ = 0')
  fig.text(.5,.01,'Kontrolle und einmal gepulstes Zentrum entwickeln sich frei: τ = 0 … 64',ha='center')
  save(fig,'01_local_schema.png')
  fig,axes=plt.subplots(3,4,figsize=(16,11),sharex=True,sharey=True)
  colors={'P':'#2876ad','O2':'#d46b27','OR':'#228452'}
  for j,(ax,pos) in enumerate(zip(axes.flat,plan['positions'])):
    for k,cond in enumerate(plan['conditions'][1:]):
      if cond['epsilon']!=.4:
        continue
      mean=ratio[:,j,k].mean(0);sd=ratio[:,j,k].std(0,ddof=1);color=colors[cond['family']]
      ax.plot(np.maximum(mean,1e-8),color=color,ls='-' if cond['sign']==1 else '--',lw=1.4,label=cond['family']+(' +' if cond['sign']==1 else ' −'))
      ax.fill_between(np.arange(65),np.maximum(mean-sd,1e-8),np.maximum(mean+sd,1e-8),color=color,alpha=.09)
    ax.axhline(.01,color='gray',ls=':',lw=1);ax.axvspan(49,64,color='gray',alpha=.06)
    ax.set_title(f"{pos['name']} ({pos['u']:+d},{pos['v']:+d}) · "+('schwarz' if pos['black_target'] else 'weiß'))
    ax.set_yscale('log');ax.set_xlim(0,64);ax.grid(alpha=.18)
  axes[0,0].legend(ncol=2,fontsize=8);fig.supxlabel('Lokale Zeit τ');fig.supylabel('R(τ) = Abstand zur Kontrolle / Anfangsabstand')
  fig.suptitle('Alle zwölf Orte · feste Dosis ε = 0,40 · Mittel ± Stichproben-SD über acht Organismen\n± getrennt; gestrichelt: negativer Puls. Nur zur Darstellung: Werte/Bänder mindestens 10⁻⁸.',fontsize=14)
  fig.tight_layout(rect=(.02,.02,1,.93));save(fig,'02_paired_curves.png')
  labels=[c['family']+' '+str(c['epsilon'])+(' +' if c['sign']==1 else ' −') for c in plan['conditions'][1:]]
  sites=[p['name']+(' ●' if p['black_target'] else ' ○') for p in plan['positions']]
  fig,axes=plt.subplots(1,2,figsize=(17,7))
  means=ratio[...,-1].mean(0);counts=sync.sum(0)
  im=axes[0].imshow(np.log10(np.maximum(means,1e-8)),cmap='viridis',aspect='auto');fig.colorbar(im,ax=axes[0],label='log₁₀ Mittel R(64)')
  im=axes[1].imshow(counts,cmap='Blues',vmin=0,vmax=8,aspect='auto');fig.colorbar(im,ax=axes[1],label='Anzahl / 8')
  for ax,values,fmt in zip(axes,(means,counts),('.2g','d')):
    ax.set_xticks(range(12));ax.set_xticklabels(labels,rotation=60,ha='right');ax.set_yticks(range(12));ax.set_yticklabels(sites)
    ax.axhline(5.5,color='black',lw=1)
    for j in range(12):
      for k in range(12):
        ax.text(k,j,format(values[j,k],fmt),ha='center',va='center',fontsize=7,color='black',bbox=dict(facecolor='white',alpha=.6,edgecolor='none',pad=.4))
  axes[0].set_title('Restabstand R(64), Mittel über acht Organismen')
  axes[1].set_title('Starke Synchronisation: alle R(49…64) < 0,01')
  fig.suptitle('Jeder Ort × Richtung × Dosis × Vorzeichen separat · ● schwarz, ○ weiß (beide Teil des F-Musters)')
  fig.tight_layout();save(fig,'03_condition_matrix.png')
  fig,axes=plt.subplots(2,2,figsize=(15,10));x=np.arange(12)
  for i in range(8):
    axes[0,0].plot(x,drift[i,:,0,-1],'.',color='#2876ad',alpha=.55)
    axes[0,1].plot(x,np.maximum(step[i,:,48:].mean(-1),1e-9),'.',color='#d46b27',alpha=.55)
    axes[1,0].plot(x-.12,rho[i,:,1],'.',color='#2876ad',alpha=.5)
    axes[1,0].plot(x+.12,sigma[i,:,1],'+',color='#d46b27',alpha=.5)
  axes[0,0].set_title('Kontrolle: Abstand zum ursprünglichen h*(48) bei τ=64')
  axes[0,1].set_title('Kontrolle: mittlere Schrittnorm τ=48…63\nNullwerte nur zur Darstellung bei 10⁻⁹')
  axes[0,1].set_yscale('log');axes[0,1].axhline(1e-5,color='gray',ls=':')
  axes[1,0].set_title('Jacobian bei τ=64: ρ blau · σmax orange')
  axes[1,0].axhline(1,color='gray',ls=':')
  im=axes[1,1].imshow(remaining.sum(0),cmap='Purples',vmin=0,vmax=8,aspect='auto');fig.colorbar(im,ax=axes[1,1],label='Anzahl / 8')
  axes[1,1].set_title('Gleicher binärer Readout, aber R(64) ≥ 0,01')
  axes[1,1].set_xticks(x);axes[1,1].set_xticklabels(labels,rotation=65,ha='right');axes[1,1].set_yticks(x);axes[1,1].set_yticklabels(sites)
  for ax in (axes[0,0],axes[0,1],axes[1,0]):
    ax.set_xticks(x);ax.set_xticklabels(sites);ax.grid(alpha=.2)
  fig.suptitle('Ergänzende Diagnostik · kleine Punktmarker: acht Organismen je Ort\nρ < 1 an einem driftenden Zustand ist kein Fixpunkt-Stabilitätsbeweis.',fontsize=14)
  fig.tight_layout(rect=(0,0,1,.94));save(fig,'04_drift_jacobian_readout.png')

if __name__=='__main__':
  main()
