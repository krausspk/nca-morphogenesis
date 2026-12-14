"""Stored-data analysis of three coupling modes; no new model updates."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch
from prepare import ROOT,write

def table(name,rows):
  with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');out.writeheader();out.writerows(rows)

def shells():
  rows,cols=np.indices((24,24));dr=np.minimum((rows-23)%24,(23-rows)%24);dc=np.minimum((cols-20)%24,(20-cols)%24)
  radius=np.maximum(dr,dc)
  return [radius==0,radius==1,(radius>=2)&(radius<=3),(radius>=4)&(radius<=6),radius>=7]

def main():
  plan=json.loads((ROOT/'plan.json').read_text());modes=plan['modes'];conds=plan['conditions'][1:]
  full=np.load(ROOT/'full_trajectories.npz');replay=np.load(ROOT/'replay_trajectories.npz');frozen=np.load(ROOT/'frozen_reference.npz')
  h=full['h'];logits=full['logits'];rh=replay['h'].copy();rl=replay['logits'].copy()
  rh[:,0]=replay['primary_control_h'];rl[:,0]=replay['primary_control_logits']
  central=np.stack([frozen['h'],rh,h[:,:,:,23,20]]).astype('float64')
  central_logits=np.stack([frozen['logits'],rl,logits[:,:,:,23,20]]).astype('float64')
  actual=full['actual_impulses'][:,1:].astype('float64');d0=np.linalg.norm(actual,axis=-1)
  dist=np.linalg.norm(central[:,:,1:]-central[:,:,0,None],axis=-1)
  R=dist/d0[None,:,:,None];R[0]=frozen['R'];dist[0]=frozen['d_pair']
  success=(R[...,49:]<.01).all(-1);assert np.array_equal(success[0],frozen['strong_sync'])
  ctrl=central[:,:,0];drift=np.linalg.norm(central-frozen['h'][:,0,0][None,:,None,None],axis=-1)
  ctrl_step=np.linalg.norm(np.diff(ctrl,axis=2),axis=-1)
  binary=central_logits>0;dl=central_logits[:,:,1:]-central_logits[:,:,0,None]
  same64=binary[:,:,1:,-1]==binary[:,:,0,None,-1]
  remaining=same64&(R[...,-1]>=.01);late=R[...,49:].mean(-1)
  nonmonotone=(np.diff(R,axis=-1)>1e-5).any(-1)
  delta=plan['log_ratio_delta'];ratios=np.stack([np.log10((R[2,...,-1]+delta)/(R[0,...,-1]+delta)),
    np.log10((R[2,...,-1]+delta)/(R[1,...,-1]+delta)),np.log10((R[1,...,-1]+delta)/(R[0,...,-1]+delta))],axis=-1)
  mask=logits>0;target=full['target_mask'];target_error=(mask!=target).sum(axis=(-2,-1))
  pair_error=(mask[:,1:]!=mask[:,0,None]).sum(axis=(-2,-1))
  sm=shells();counts=np.array([x.sum() for x in sm]);assert counts.sum()==576
  whole=np.empty((8,12,65));shell=np.empty((8,12,65,5));neighbors=np.empty((8,12,65,4))
  nr=[22,0,23,23];nc=[20,20,21,19]
  for i in range(8):
    control=h[i,0].astype('float64')
    for k in range(12):
      diff=h[i,k+1].astype('float64')-control
      whole[i,k]=np.sqrt((diff**2).sum(axis=(1,2,3)))
      for j,select in enumerate(sm):
        shell[i,k,:,j]=np.sqrt((diff[:,select]**2).sum(axis=(1,2)))
      for j,(row,col) in enumerate(zip(nr,nc)):
        neighbors[i,k,:,j]=np.linalg.norm(diff[:,row,col],axis=-1)
  shell_rms=shell/np.sqrt(16*counts);whole_rms=whole/np.sqrt(576*16)
  np.savez_compressed(ROOT/'metrics.npz',R=R,d_pair=dist,d0=d0,strong_sync=success,central_h=central,central_logits=central_logits,
    delta_logit=dl,binary=binary,drift=drift,control_step=ctrl_step,late_mean_R=late,nonmonotone=nonmonotone,
    same_binary64=same64,same_binary_R64_ge_001=remaining,paired_log_ratios=ratios,
    target_error=target_error,pair_error=pair_error,whole_grid_L2=whole,whole_grid_RMS=whole_rms,
    whole_grid_normalized_L2=whole/d0[:,:,None],shell_L2=shell,shell_RMS=shell_rms,shell_cell_counts=counts,
    direct_neighbor_L2=neighbors)
  individual=[];aggregate=[];times=[];controls=[];paired=[];organisms=[];gridrows=[];gridcontrols=[];shellrows=[]
  for a,mode in enumerate(modes):
    for i in range(8):
      controls.append(dict(mode=mode,organism=24+i,drift64=drift[a,i,0,-1],late_step_mean=ctrl_step[a,i,48:].mean(),
        late_step_max=ctrl_step[a,i,48:].max(),D_black_all_times=bool(binary[a,i,0].all())))
    for k,c in enumerate(conds):
      r=R[a,:,k]
      for i in range(8):
        individual.append(dict(mode=mode,organism=24+i,condition=c['name'],actual_d0=d0[i,k],R64=r[i,-1],
          late_mean_R=late[a,i,k],Rmin=r[i].min(),Rmax=r[i].max(),tau_max=int(r[i].argmax()),
          strong_sync=bool(success[a,i,k]),nonmonotone=bool(nonmonotone[a,i,k]),d64=dist[a,i,k,-1],
          control_drift64=drift[a,i,0,-1],pulse_drift64=drift[a,i,k+1,-1],delta_logit0=dl[a,i,k,0],delta_logit64=dl[a,i,k,-1],
          control_black64=bool(binary[a,i,0,-1]),pulse_black64=bool(binary[a,i,k+1,-1]),
          same_binary64=bool(same64[a,i,k]),same_binary_R64_ge_001=bool(remaining[a,i,k]),
          D_wrong_saved_times=int((~binary[a,i,k+1]).sum())))
      aggregate.append(dict(mode=mode,condition=c['name'],n=8,R64_mean=r[:,-1].mean(),R64_median=np.median(r[:,-1]),
        R64_SD=r[:,-1].std(ddof=1),R64_min=r[:,-1].min(),R64_max=r[:,-1].max(),
        late_mean_R_mean=late[a,:,k].mean(),strong_sync_count=int(success[a,:,k].sum()),
        same_binary_remaining_count=int(remaining[a,:,k].sum()),nonmonotone_count=int(nonmonotone[a,:,k].sum())))
      for tau in range(65):
        times.append(dict(mode=mode,condition=c['name'],tau=tau,n=8,R_mean=r[:,tau].mean(),R_SD=r[:,tau].std(ddof=1),
          R_min=r[:,tau].min(),R_max=r[:,tau].max(),d_mean=dist[a,:,k,tau].mean(),
          control_drift_mean=drift[a,:,0,tau].mean(),pulse_drift_mean=drift[a,:,k+1,tau].mean(),delta_logit_mean=dl[a,:,k,tau].mean()))
  for i in range(8):
    organisms.append(dict(organism=24+i,**{name:ratios[i,:,j].mean() for j,name in enumerate(['mean_log_FULL_FROZEN','mean_log_FULL_REPLAY','mean_log_REPLAY_FROZEN'])},
      FROZEN_success_count=int(success[0,i].sum()),REPLAY_success_count=int(success[1,i].sum()),FULL_success_count=int(success[2,i].sum())))
    gridcontrols.append(dict(organism=24+i,target_wrong_times=int((target_error[i,0]>0).sum()),max_error_pixels=int(target_error[i,0].max()),
      error_pixels64=int(target_error[i,0,-1]),full_exact_all_times=bool(not target_error[i,0].any())))
    for k,c in enumerate(conds):
      paired.append(dict(organism=24+i,condition=c['name'],R64_FROZEN=R[0,i,k,-1],R64_REPLAY=R[1,i,k,-1],R64_FULL=R[2,i,k,-1],
        delta_R64_FULL_FROZEN=R[2,i,k,-1]-R[0,i,k,-1],delta_R64_FULL_REPLAY=R[2,i,k,-1]-R[1,i,k,-1],
        log_FULL_FROZEN=ratios[i,k,0],log_FULL_REPLAY=ratios[i,k,1],log_REPLAY_FROZEN=ratios[i,k,2]))
      wrong=target_error[i,k+1]>0;pw=pair_error[i,k]>0
      gridrows.append(dict(organism=24+i,condition=c['name'],target_wrong_times=int(wrong.sum()),target_error_pixels_max=int(target_error[i,k+1].max()),
        target_error_pixels64=int(target_error[i,k+1,-1]),first_target_wrong_tau=int(np.flatnonzero(wrong)[0]) if wrong.any() else -1,
        last_target_wrong_tau=int(np.flatnonzero(wrong)[-1]) if wrong.any() else -1,pair_wrong_times=int(pw.sum()),
        pair_error_pixels_max=int(pair_error[i,k].max()),pair_error_pixels64=int(pair_error[i,k,-1]),
        whole_L2_64=whole[i,k,-1],whole_RMS_64=whole_rms[i,k,-1],whole_L2_max=whole[i,k].max(),
        whole_RMS_max=whole_rms[i,k].max()))
      for tau in range(65):
        shellrows.append(dict(organism=24+i,condition=c['name'],tau=tau,whole_L2=whole[i,k,tau],whole_RMS=whole_rms[i,k,tau],
          **{f'shell{j}_L2':shell[i,k,tau,j] for j in range(5)},**{f'shell{j}_RMS':shell_rms[i,k,tau,j] for j in range(5)},
          **{name+'_L2':neighbors[i,k,tau,j] for j,name in enumerate(['N','S','E','W'])},
          target_error_pixels=int(target_error[i,k+1,tau]),pair_error_pixels=int(pair_error[i,k,tau])))
  for name,rows in [('individual_results.tsv',individual),('aggregate_results.tsv',aggregate),('time_summary.tsv',times),
    ('control_results.tsv',controls),('paired_results.tsv',paired),('organism_summary.tsv',organisms),
    ('full_grid_results.tsv',gridrows),('full_control_results.tsv',gridcontrols),('full_spatial_time.tsv',shellrows)]:
    table(name,rows)
  summary=dict(modes=modes,n_organisms=8,conditions=12,sync_counts_by_mode_condition=success.sum(1).tolist(),
    sync_total_by_mode=success.sum(axis=(1,2)).tolist(),R64_mean_by_mode_condition=R[...,-1].mean(1).tolist(),
    R64_range_by_mode=[[float(r.min()),float(r.max())] for r in R[...,-1]],
    same_binary_remaining_by_mode=remaining.sum(axis=(1,2)).tolist(),D_wrong_saved_times_by_mode=(~binary).sum(axis=(1,2,3)).tolist(),
    full_pulse_target_any_error_count=int((target_error[:,1:]>0).any(-1).sum()),full_control_target_any_error_count=int((target_error[:,0]>0).any(-1).sum()),
    full_pulse_target_wrong64_count=int((target_error[:,1:,-1]>0).sum()),full_control_target_wrong64_count=int((target_error[:,0,-1]>0).sum()),
    full_pulse_target_error_pixels_max=int(target_error[:,1:].max()),full_pair_error_pixels_max=int(pair_error.max()),
    full_pair_any_error_count=int((pair_error>0).any(-1).sum()),full_target_error_saved_times_total=int((target_error[:,1:]>0).sum()),
    organism_mean_log_ratios=ratios.mean(1).tolist(),paired_FULL_smaller_FROZEN=int((R[2,...,-1]<R[0,...,-1]).sum()),
    paired_FULL_smaller_REPLAY=int((R[2,...,-1]<R[1,...,-1]).sum()),paired_REPLAY_smaller_FROZEN=int((R[1,...,-1]<R[0,...,-1]).sum()),
    control_drift64_mean=drift[:,:,0,-1].mean(1).tolist(),control_late_step_mean=ctrl_step[:,:,48:].mean(axis=(1,2)).tolist(),
    whole_L2_64_range=[float(whole[...,-1].min()),float(whole[...,-1].max())],whole_L2_max=float(whole.max()),
    direct_neighbor_L2_max=float(neighbors.max()),shell_cell_counts=counts.tolist())
  write('summary.json',summary);figures(plan,R,success,ratios,dist,neighbors,target_error,pair_error)
  print(json.dumps(summary,indent=2))

def save(fig,name):
  fig.savefig(ROOT/name,dpi=160,bbox_inches='tight');plt.close(fig)

def ticks(ax,axis,positions,labels,**kwargs):
  getattr(ax,'set_'+axis+'ticks')(positions);getattr(ax,'set_'+axis+'ticklabels')(labels,**kwargs)

def figures(plan,R,success,ratios,dist,neighbors,target_error,pair_error):
  plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
  colors=['#797979','#d38327','#2877b4'];names=['FROZEN','REPLAY','FULL'];conds=plan['conditions'][1:]
  fig,axes=plt.subplots(1,3,figsize=(14,4.4))
  for a,ax in enumerate(axes):
    for r in range(3):
      for c in range(3):
        center=r==c==1
        ax.add_patch(Rectangle((c,2-r),.95,.95,facecolor='#e8ab54' if center else ['#d0d0d0','#efdab9','#bed9ec'][a]))
        ax.text(c+.475,2-r+.475,'D frei' if center else ('konstant' if a==0 else 'Kontroll-\nzeitreihe' if a==1 else 'reagiert'),ha='center',va='center',fontsize=8)
    if a>0:
      ax.annotate('',xy=(1.1,1.5),xytext=(.8,1.5),arrowprops=dict(arrowstyle='->' if a==1 else '<->',color='black',lw=2))
    ax.set(xlim=(0,3),ylim=(0,3),aspect='equal');ax.axis('off');ax.set_title(names[a])
  fig.suptitle('Einmaliger identischer Puls an D · nur die Kopplung zur Umgebung unterscheidet sich')
  fig.text(.5,.01,'Frozen: Task29 übernommen  |  Replay: Umgebung ignoriert Puls  |  Full: gesamtes Gewebe aktualisiert',ha='center')
  save(fig,'01_coupling_modes.png')
  selected=[0,6,7,8,9,10,11]
  fig,axes=plt.subplots(2,4,figsize=(17,9),sharex=True,sharey=True)
  for ax,k in zip(axes.flat,selected):
    for a in range(3):
      for i in range(8):
        ax.plot(np.maximum(R[a,i,k],1e-8),color=colors[a],alpha=.2,lw=.7)
      ax.plot(np.maximum(R[a,:,k].mean(0),1e-8),color=colors[a],lw=2,label=names[a])
    ax.set_title(conds[k]['name'].replace('_',' '));ax.set_yscale('log');ax.set_xlim(0,64)
    ax.axhline(.01,color='black',ls=':',lw=1);ax.axvspan(49,64,color='gray',alpha=.07);ax.grid(alpha=.15)
  axes.flat[-1].axis('off');axes.flat[0].legend(fontsize=9)
  fig.suptitle('D: alle sechs vorzeichengetrennten Bedingungen ε=0,40 und vorab bestimmtes P+ bei ε=0,10\nDünn: acht Organismen; dick: Mittel. Nur grafischer Boden: 10⁻⁸.',fontsize=13)
  fig.supxlabel('Lokale Zeit τ nach global t=48');fig.supylabel('R(τ): Abstand zur zeitgleichen eigenen Kontrolle / tatsächliche Pulsnorm')
  fig.tight_layout(rect=(.02,.02,1,.92));save(fig,'02_D_curves.png')
  fig,axes=plt.subplots(1,3,figsize=(16,8),gridspec_kw={'width_ratios':[1,1,1.6]})
  vals=R[...,-1].mean(1).T;counts=success.sum(1).T;labels=[c['name'].replace('_',' ') for c in conds]
  im=axes[0].imshow(np.log10(np.maximum(vals,1e-8)),aspect='auto',cmap='viridis');fig.colorbar(im,ax=axes[0],label='log₁₀ Mittel R64',fraction=.04)
  im=axes[1].imshow(counts,aspect='auto',cmap='Blues',vmin=0,vmax=8);fig.colorbar(im,ax=axes[1],label='Anzahl / 8',fraction=.04)
  for ax,v,fmt in zip(axes[:2],[vals,counts],['.2g','d']):
    ticks(ax,'x',range(3),names,rotation=35,ha='right');ticks(ax,'y',range(12),labels)
    for k in range(12):
      for a in range(3):
        ax.text(a,k,format(v[k,a],fmt),ha='center',va='center',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.65,pad=1))
  axes[0].set_title('R(64), Mittel über acht');axes[1].set_title('Alle R49…64 < 0,01')
  offsets=np.linspace(-.12,.12,8)
  for j,(col,label) in enumerate([('#2877b4','Full/Frozen'),('#d38327','Full/Replay')]):
    for k in range(12):
      axes[2].scatter(ratios[:,k,j],k+offsets+(-.12 if j==0 else .12),s=18,color=col,alpha=.75,label=label if k==0 else None)
  axes[2].axvline(0,color='gray',ls=':');axes[2].invert_yaxis();ticks(axes[2],'y',range(12),labels)
  axes[2].set_xlabel('Gepaarter log₁₀-Endwertquotient (δ=10⁻⁸)\n< 0: Full kleiner');axes[2].set_title('Alle acht individuellen Kontraste je Bedingung');axes[2].legend()
  fig.suptitle('Alle zwölf Bedingungen separat · acht Ausgangsorganismen, keine unabhängige Stichprobe von 96')
  fig.tight_layout();save(fig,'03_condition_comparison.png')
  fig,axes=plt.subplots(3,4,figsize=(17,12),sharex=True,sharey=True)
  nc=['#ba4d4d','#b88c24','#55904d','#8c67aa']
  for k,ax in enumerate(axes.flat):
    ax.plot(np.maximum(dist[2,:,k].mean(0),1e-8),color='#2877b4',lw=2,label='D')
    for j,name in enumerate(['N','S','E','W']):
      for i in range(8):
        ax.plot(np.maximum(neighbors[i,k,:,j],1e-8),color=nc[j],alpha=.09,lw=.6)
      ax.plot(np.maximum(neighbors[:,k,:,j].mean(0),1e-8),color=nc[j],lw=1,label=name)
    err=target_error[:,k+1].max(0);pair=pair_error[:,k].max(0)
    ax.set_title(conds[k]['name'].replace('_',' ')+f' · Fehler max={int(err.max())}')
    ax.set_yscale('log');ax.set_xlim(0,64);ax.grid(alpha=.15)
    right=ax.twinx();right.fill_between(np.arange(65),0,err,color='red',alpha=.1)
    right.plot(pair,color='black',ls=':',lw=.7);right.set_ylim(0,max(1,int(target_error[:,1:].max()),int(pair_error.max()))*1.2)
    if k%4!=3:
      right.set_yticklabels([])
    else:
      right.set_ylabel('Fehlerpixel (max. über acht)')
  axes[0,0].legend(ncol=3,fontsize=7,loc='lower right')
  fig.suptitle('Full-Modus: 16D-Differenzen an D und den vier direkten Nachbarn, je gegen ungestörte Full-Kontrolle\nLinien: Mittel, dünn: Nachbar-Individuen; rotes Feld: Zielmaskenfehler, schwarz punktiert: Fehler gegen Kontrolle. Boden 10⁻⁸.',fontsize=12)
  fig.supxlabel('τ');fig.supylabel('16D-L2-Abstand pro Zelle');fig.tight_layout(rect=(.02,.02,1,.93))
  save(fig,'04_neighbors_and_visible_errors.png')

if __name__=='__main__':
  main()
