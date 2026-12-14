# -*- coding: utf-8 -*-
"""Matched-case recovery, precision, local spectra and visible masks."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from prepare import ROOT,write

def table(name,rows):
  with (ROOT/name).open('w',encoding='utf-8',newline='') as stream:
    out=csv.DictWriter(stream,fieldnames=list(rows[0]),delimiter='\t');out.writeheader();out.writerows(rows)

def load_data(label):
  return np.load(ROOT/(label+'.npz'))

def metrics(raw,impulse_norm):
  h=raw['h'].astype('float64');logits=raw['logits'].astype('float64');ids=raw['condition_ids'][1:]
  d=np.linalg.norm(h[:,:,1:]-h[:,:,0,None],axis=-1)
  R=d/impulse_norm[:,ids-1][None,:,:,None]
  whole=raw['whole_grid_pair_L2'];step=raw['central_step'];tail=slice(-32,None)
  masks=np.unpackbits(raw['packed_masks'],axis=-1).astype(bool).reshape(3,8,len(ids)+1,-1,24,24)
  target=np.load(ROOT/'initial_states.npz')['target'];errors=(masks!=target).sum(axis=(-2,-1))
  pair_errors=(masks[:,:,1:]!=masks[:,:,0,None]).sum(axis=(-2,-1))
  result=dict(R=R,d_pair=d,whole_L2=whole,whole_RMS=whole/96,central_step=step,whole_step=raw['whole_grid_step_RMS'],
    central_to_original=raw['central_to_original'],whole_to_original=raw['whole_grid_to_original_RMS'],
    delta_logit=logits[:,:,1:]-logits[:,:,0,None],target_errors=errors,pair_errors=pair_errors,
    condition_ids=raw['condition_ids'],tau=raw['tau'])
  return result

def main():
  plan=json.loads((ROOT/'plan.json').read_text());run=json.loads((ROOT/'run.json').read_text());assert run['complete']
  init=np.load(ROOT/'initial_states.npz');norm=np.linalg.norm(init['actual_impulses'][:,1:].astype('float64'),axis=-1)
  names=[c['name'] for c in plan['conditions']];rows=[];aggregates=[];precision=[];times=[];controlrows=[];paired=[]
  stages=[('primary_256','float32',256),('precision64_256','float64',256)]
  if run['extended_condition_ids']:
    stages += [('primary_1024','float32',1024),('precision64_1024','float64',1024)]
  calculated={}
  for label,dtype,end in stages:
    raw=load_data(label);m=metrics(raw,norm);calculated[label]=m
    np.savez_compressed(ROOT/(label+'_metrics.npz'),**m)
    tau=raw['tau'];ids=raw['condition_ids'];tail=slice(-32,None)
    d=m['d_pair'];R=m['R'];whole=m['whole_RMS']
    endpoint_residual=np.linalg.norm(raw['endpoint_next'].astype('float64')-raw['h'][:,:,:,-1].astype('float64'),axis=-1)
    endpoint_full_residual=np.sqrt(((raw['endpoint_full_next'].astype('float64')-raw['endpoint_full_h'].astype('float64'))**2).mean(axis=(-3,-2,-1)))
    for a,mode in enumerate(plan['modes']):
      for i in range(8):
        controlrows.append(dict(precision=dtype,horizon=end,mode=mode,organism=i,D_to_original=raw['central_to_original'][a,i,0,-1],
          D_endpoint_residual=endpoint_residual[a,i,0],tail_step_max=m['central_step'][a,i,0,tail].max(),
          whole_to_original_RMS=raw['whole_grid_to_original_RMS'][i,0,-1] if mode=='FULL' else '',
          target_error_max=int(m['target_errors'][a,i,0].max())))
      for local_k,k in enumerate(ids[1:]):
        r=R[a,:,local_k];distance=d[a,:,local_k];sync=(r[:,-64:]<.01).all(-1)
        near=(distance[:,tail]<=1e-5).all(-1);whole_near=(whole[a,:,local_k,tail]<=1e-6).all(-1)
        settled=(m['central_step'][a,:,local_k+1,tail]<=1e-6).all(-1)
        if mode=='FULL':
          settled &= (m['whole_step'][:,local_k+1,tail]<=1e-7).all(-1)
        for i in range(8):
          diff=np.diff(r[i]);osc=int(((diff[:-1]*diff[1:]<0)&(np.minimum(abs(diff[:-1]),abs(diff[1:]))>1e-5))[-63:].sum())
          initial_rate=-np.log(max(r[i,16],1e-12))/16 if end==256 else np.nan
          rows.append(dict(precision=dtype,horizon=end,mode=mode,organism=i,condition=names[k],condition_id=int(k),actual_impulse_norm=norm[i,k-1],
            R1=r[i,1] if end==256 else '',R16=r[i,16] if end==256 else '',initial_log_decay_rate=initial_rate if end==256 else '',
            R_end=r[i,-1],d_end=distance[i,-1],R_min=r[i].min(),R_max=r[i].max(),late_mean_R=r[i,-64:].mean(),
            strong_sync=bool(sync[i]),D_near_reference=bool(near[i]),whole_near_reference=bool(whole_near[i]),settled=bool(settled[i]),
            nonmonotone=bool((diff>1e-5).any()),late_distance_extrema=osc,D_tail_step_max=m['central_step'][a,i,local_k+1,tail].max(),
            endpoint_D_residual=endpoint_residual[a,i,local_k+1],D_to_original=raw['central_to_original'][a,i,local_k+1,-1],
            whole_L2_end=m['whole_L2'][a,i,local_k,-1],whole_RMS_end=whole[a,i,local_k,-1],
            FULL_endpoint_whole_RMS_residual=endpoint_full_residual[i,local_k+1] if mode=='FULL' else '',
            target_error_max=int(m['target_errors'][a,i,local_k+1].max()),target_wrong_times=int((m['target_errors'][a,i,local_k+1]>0).sum()),
            pair_error_max=int(m['pair_errors'][a,i,local_k].max()),delta_logit_end=m['delta_logit'][a,i,local_k,-1]))
        aggregates.append(dict(precision=dtype,horizon=end,mode=mode,condition=names[k],condition_id=int(k),n=8,
          R_end_mean=r[:,-1].mean(),R_end_median=np.median(r[:,-1]),R_end_SD=r[:,-1].std(ddof=1),R_end_min=r[:,-1].min(),R_end_max=r[:,-1].max(),
          d_end_mean=distance[:,-1].mean(),d_end_min=distance[:,-1].min(),d_end_max=distance[:,-1].max(),
          whole_RMS_end_mean=whole[a,:,local_k,-1].mean(),strong_sync_count=int(sync.sum()),D_near_count=int(near.sum()),
          whole_near_count=int(whole_near.sum()),settled_count=int(settled.sum()),target_error_max=int(m['target_errors'][a,:,local_k+1].max())))
        for j,time in enumerate(tau):
          times.append(dict(precision=dtype,horizon=end,mode=mode,condition=names[k],tau=int(time),n=8,R_mean=r[:,j].mean(),R_SD=r[:,j].std(ddof=1),
            d_mean=distance[:,j].mean(),whole_RMS_mean=whole[a,:,local_k,j].mean(),target_error_max=int(m['target_errors'][a,:,local_k+1,j].max())))
    for i in range(8):
      for local_k,k in enumerate(ids[1:]):
        paired.append(dict(precision=dtype,horizon=end,organism=i,condition=names[k],R_FROZEN=R[0,i,local_k,-1],R_REPLAY=R[1,i,local_k,-1],R_FULL=R[2,i,local_k,-1],
          FULL_minus_FROZEN=R[2,i,local_k,-1]-R[0,i,local_k,-1],FULL_minus_REPLAY=R[2,i,local_k,-1]-R[1,i,local_k,-1]))
  for label,dtype,end in stages:
    if dtype!='float32':
      continue
    m=calculated[label];d64=calculated[label.replace('primary','precision64')]
    for a,mode in enumerate(plan['modes']):
      for i in range(8):
        for j,k in enumerate(m['condition_ids'][1:]):
          precision.append(dict(horizon=end,mode=mode,organism=i,condition=names[k],R32=m['R'][a,i,j,-1],R64=d64['R'][a,i,j,-1],
            abs_R_difference=abs(m['R'][a,i,j,-1]-d64['R'][a,i,j,-1]),d32=m['d_pair'][a,i,j,-1],d64=d64['d_pair'][a,i,j,-1],
            strong_sync32=bool((m['R'][a,i,j,-64:]<.01).all()),strong_sync64=bool((d64['R'][a,i,j,-64:]<.01).all())))
  fixed=np.load(ROOT/'fixed_analysis.npz');records=json.loads((ROOT/'fixed_analysis.json').read_text());eigenrows=[]
  from prepare import SOURCE
  weights={k:v.numpy().astype('float64') for k,v in torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True).items()}
  for i,rec in enumerate(records):
    rec['tissue_RMS_cell_L2_32']=4*rec['tissue_step_RMS32'];rec['tissue_RMS_cell_L2_64']=4*rec['tissue_step_RMS64']
    rec['initial_sigma32']=float(np.linalg.svd(fixed['Jacobians32'][i].astype('float64'),compute_uv=False)[0])
    rec['root_sigma64']=float(np.linalg.svd(fixed['root_Jacobians64'][i],compute_uv=False)[0])
    rec['near_unit_initial']=bool(abs(rec['initial_rho64']-1)<1e-4);rec['near_unit_root']=bool(abs(rec['root_rho']-1)<1e-4)
    mins=[]
    for x in (fixed['reference_h'][i,23,20].astype('float64'),fixed['roots64'][i]):
      n,s,e,w=fixed['neighbors'][i].astype('float64');perception=np.r_[x,.25*((e+w)+(n+s))-x,.5*(e-w),.5*(n-s)]
      mins.append(float(abs(weights['update.0.weight']@perception+weights['update.0.bias']).min()))
    rec['reference_minabs_preactivation64']=mins[0];rec['root_minabs_preactivation64']=mins[1]
    rec['ReLU_kink_flag']=bool(min(mins)<1e-8)
  for i in range(8):
    for key in ['Jacobians32','Jacobians64','root_Jacobians64']:
      J=fixed[key][i].astype('float64');ev=np.linalg.eigvals(J)
      for j,value in enumerate(ev):
        eigenrows.append(dict(organism=i,point=key,eigenvalue=j,real=value.real,imag=value.imag,modulus=abs(value)))
  table('individual_results.tsv',rows);table('aggregate_results.tsv',aggregates);table('time_summary.tsv',times);table('control_results.tsv',controlrows)
  table('paired_results.tsv',paired);table('precision_comparison.tsv',precision);table('local_eigenvalues.tsv',eigenrows);table('fixed_point_results.tsv',records)
  reference_rows=[];source=load_data('primary_256');snap=source['full_snapshot_h'];delta=snap[1,:,0].astype('float64')-snap[0,:,0].astype('float64')
  for i,rec in enumerate(records):
    reference_rows.append(dict(organism=i,GPU32_D_residual=float(np.linalg.norm(delta[i,23,20])),
      GPU32_max_cell_L2=float(np.linalg.norm(delta[i],axis=-1).max()),GPU32_RMS_cell_L2=float(np.sqrt((delta[i]**2).sum(-1).mean())),
      GPU32_component_RMS=float(np.sqrt((delta[i]**2).mean())),CPU32_D_residual=rec['initial_D_residual32'],CPU64_D_residual=rec['initial_D_residual64'],
      CPU32_max_cell_L2=rec['tissue_max_cell_L2_32'],CPU64_max_cell_L2=rec['tissue_max_cell_L2_64'],
      CPU32_RMS_cell_L2=rec['tissue_RMS_cell_L2_32'],CPU64_RMS_cell_L2=rec['tissue_RMS_cell_L2_64'],
      min_correct_signed_margin=float((init['initial_logits'][i]*(init['target']*2-1)).min())))
  table('reference_precision.tsv',reference_rows)
  primary=calculated['primary_256'];p64=calculated['precision64_256'];rh64=np.array([r['initial_rho64'] for r in records])
  summary=dict(organisms=8,base_horizon=256,extended_condition_ids=run['extended_condition_ids'],
    initial_local_rho64_range=[float(rh64.min()),float(rh64.max())],local_rho64_gt1=int((rh64>1).sum()),
    local_roots_accepted=sum(r['root_accepted'] for r in records),root_rho64_range=[min(r['root_rho'] for r in records),max(r['root_rho'] for r in records)],
    initial_D_residual32_range=[min(r['initial_D_residual32'] for r in records),max(r['initial_D_residual32'] for r in records)],
    initial_D_residual64_range=[min(r['initial_D_residual64'] for r in records),max(r['initial_D_residual64'] for r in records)],
    base_R_end_mean_by_mode=primary['R'][...,-1].mean(axis=(1,2)).tolist(),base_R_end_range_by_mode=[[float(x.min()),float(x.max())] for x in primary['R'][...,-1]],
    base_sync_count_by_mode=(primary['R'][...,-64:]<.01).all(-1).sum((1,2)).tolist(),
    base_sync_count64_by_mode=(p64['R'][...,-64:]<.01).all(-1).sum((1,2)).tolist(),
    base_visible_error_max_by_mode=primary['target_errors'].max(axis=(1,2,3)).tolist(),
    base_full_whole_RMS_end_range=[float(primary['whole_RMS'][2,...,-1].min()),float(primary['whole_RMS'][2,...,-1].max())],
    base_FROZEN_REPLAY_central_max_abs=float(np.max(abs(load_data('primary_256')['h'][0]-load_data('primary_256')['h'][1]))),
    base_FROZEN_REPLAY_central_max_abs64=float(np.max(abs(load_data('precision64_256')['h'][0]-load_data('precision64_256')['h'][1]))),
    initial_min_signed_margin=float((init['initial_logits']*(init['target']*2-1)).min()),
    root_distance_range=[min(r['root_distance'] for r in records),max(r['root_distance'] for r in records)],
    root_residual_range=[min(r['root_residual'] for r in records),max(r['root_residual'] for r in records)],
    ReLU_kink_points=sum(r['ReLU_kink_flag'] for r in records),near_unit_points=sum(r['near_unit_initial'] for r in records),
    stages=[dict(precision=dtype,horizon=end,mode=mode,n=sum(r['precision']==dtype and r['horizon']==end and r['mode']==mode for r in rows),
      sync=sum(r['strong_sync'] for r in rows if r['precision']==dtype and r['horizon']==end and r['mode']==mode),
      near_D=sum(r['D_near_reference'] for r in rows if r['precision']==dtype and r['horizon']==end and r['mode']==mode),
      joint_D_and_whole_near=sum(r['D_near_reference'] and r['whole_near_reference'] for r in rows if r['precision']==dtype and r['horizon']==end and r['mode']==mode),
      settled=sum(r['settled'] for r in rows if r['precision']==dtype and r['horizon']==end and r['mode']==mode),
      nonmonotone=sum(r['nonmonotone'] for r in rows if r['precision']==dtype and r['horizon']==end and r['mode']==mode),
      visible_error_max=max(r['target_error_max'] for r in rows if r['precision']==dtype and r['horizon']==end and r['mode']==mode))
      for label,dtype,end in stages for mode in plan['modes']],
    base_FP_residual_equivalence='Numerical reference, not proof; float64 and refined local roots reported separately')
  write('summary.json',summary)
  figures(plan,calculated,records)
  print(json.dumps(summary,indent=2))

def save(fig,name):
  fig.savefig(ROOT/name,dpi=160,bbox_inches='tight');plt.close(fig)

def figures(plan,calculated,records):
  plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
  colors=['#747474','#db8d28','#277bb0'];modes=plan['modes'];names=[c['name'] for c in plan['conditions']]
  base=calculated['primary_256'];extension=calculated.get('primary_1024')
  fig,axes=plt.subplots(3,4,figsize=(16,11),sharex=True,sharey=True)
  for j,ax in enumerate(axes.flat):
    for a in range(3):
      t=base['tau'];r=base['R'][a,:,j]
      if extension is not None and j+1 in extension['condition_ids']:
        idx=list(extension['condition_ids'][1:]).index(j+1);t=np.r_[t,extension['tau'][1:]];r=np.concatenate((r,extension['R'][a,:,idx,1:]),axis=-1)
      for i in range(8):
        ax.plot(t,np.maximum(r[i],1e-10),lw=.6,alpha=.15,color=colors[a])
      ax.plot(t,np.maximum(r.mean(0),1e-10),lw=2.5 if a==0 else 1.7,ls='--' if a==1 else '-',color=colors[a],label=modes[a])
    ax.set_title(names[j+1].replace('_',' '));ax.set_yscale('log');ax.set_xscale('symlog',linthresh=16);ax.axhline(.01,color='black',ls=':',lw=.7);ax.grid(alpha=.15)
  axes[0,0].legend(fontsize=8);fig.supxlabel('τ nach Puls bei global t=10.000');fig.supylabel('R_D(τ), Abstand zur zeitgleichen eigenen Kontrolle / tatsächliche Pulsnorm')
  fig.suptitle('Alle zwölf Bedingungen · acht individuelle Linien und Mittelwert pro Modus\nFROZEN/REPLAY hier deckungsgleich; ausgewählte Verlängerungen bis 1.024. Grafischer Boden 10⁻¹⁰.',fontsize=12)
  fig.tight_layout(rect=(.02,.02,1,.94));save(fig,'01_recovery_curves.png')
  fig,axes=plt.subplots(1,3,figsize=(16,7));labels=[n.replace('_',' ') for n in names[1:]]
  vals=base['R'][...,-1].mean(1).T;count=(base['R'][...,-64:]<.01).all(-1).sum(1).T
  for ax,value,title in zip(axes[:2],[vals,count],['Mittleres R_D(256)','Anzahl /8: alle R_D(193…256)<0,01']):
    image=ax.imshow(np.log10(np.maximum(value,1e-10)) if ax==axes[0] else value,aspect='auto',cmap='viridis' if ax==axes[0] else 'Blues',vmin=None if ax==axes[0] else 0,vmax=None if ax==axes[0] else 8)
    fig.colorbar(image,ax=ax,fraction=.04);ax.set_xticks(range(3));ax.set_xticklabels(modes,rotation=30);ax.set_yticks(range(12));ax.set_yticklabels(labels);ax.set_title(title)
    for j in range(12):
      for a in range(3):
        ax.text(a,j,f'{value[j,a]:.2g}',ha='center',va='center',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.7,pad=1))
  for i in range(8):
    axes[2].plot(range(12),base['whole_RMS'][2,i,:,-1],'.',color='#277bb0',alpha=.6)
  axes[2].axhline(1e-6,color='gray',ls=':');axes[2].set_yscale('log');axes[2].set_xticks(range(12));axes[2].set_xticklabels(labels,rotation=75,ha='right');axes[2].set_title('Ganzgitter-RMS bei256\nAcht Individuen; FULL-Puls minus FULL-Kontrolle')
  fig.tight_layout();save(fig,'02_residuals_and_whole_tissue.png')
  fixed=np.load(ROOT/'fixed_analysis.npz');fig,axes=plt.subplots(1,3,figsize=(15,4.8))
  for i in range(8):
    for key,color,marker in [('Jacobians64','#277bb0','o'),('root_Jacobians64','#db8d28','x')]:
      ev=np.linalg.eigvals(fixed[key][i]);axes[0].scatter(ev.real,ev.imag,color=color,marker=marker,s=15,alpha=.5)
  angle=np.linspace(0,2*np.pi,300);axes[0].plot(np.cos(angle),np.sin(angle),color='gray',ls=':');axes[0].set(aspect='equal',xlabel='Realteil',ylabel='Imaginärteil',title='Lokale Eigenwerte: Referenz blau, Root orange')
  x=np.arange(8)
  axes[1].semilogy(x,[max(r['initial_D_residual32'],1e-16) for r in records],'o',label='CPU float32 Referenz')
  axes[1].semilogy(x,[max(r['initial_D_residual64'],1e-16) for r in records],'x',label='CPU float64 Referenz')
  axes[1].semilogy(x,[max(r['root_residual'],1e-16) for r in records],'+',label='float64 lokaler Root')
  axes[1].legend(fontsize=8);axes[1].set(xlabel='Task31-Organismus-ID',ylabel='||f_D(h)−h||₂',title='Kleines Residuum ist kein Stabilitätsbeweis')
  for a in range(3):
    axes[2].scatter(np.maximum(base['R'][a,...,-1].ravel(),1e-10),np.maximum(calculated['precision64_256']['R'][a,...,-1].ravel(),1e-10),s=8,alpha=.5,color=colors[a],label=modes[a])
  limits=[1e-6,1e-2];axes[2].plot(limits,limits,color='gray',ls=':',lw=.8)
  axes[2].set_xscale('log');axes[2].set_yscale('log');axes[2].set(xlabel='R_D(256) float32',ylabel='R_D(256) float64',title='Gleiche Startzustände und angewandte Pulse');axes[2].legend(fontsize=8)
  fig.tight_layout();save(fig,'03_spectra_roots_and_precision.png')
  fig,axes=plt.subplots(1,3,figsize=(15,4.5));raw=load_data('primary_256');maps=raw['full_pair_L2_maps'][:,:,-1].mean(axis=(0,1));target=np.load(ROOT/'initial_states.npz')['target']
  im=axes[0].imshow(np.roll(maps,(12,12),(0,1)),cmap='viridis');fig.colorbar(im,ax=axes[0],fraction=.045);axes[0].contour(np.roll(target,(12,12),(0,1)),levels=[.5],colors='white',linewidths=.6);axes[0].set_title('FULL: mittlere räumliche16D-Differenz bei256')
  for a in range(3):
    axes[1].plot(base['tau'],base['target_errors'][a,:,1:].max((0,1)),color=colors[a],label=modes[a])
  axes[1].set(xlabel='τ',ylabel='max. Fehlerpixel über 8×12 Pulse',title='Vollständiges 576-Pixel-F, einschließlich Weiß',ylim=(0,max(1,int(base['target_errors'].max()))));axes[1].legend(fontsize=8)
  axes[2].axis('off');axes[2].text(0,.85,'Gepaarte Größen',fontsize=13)
  axes[2].text(0,.65,'D-Abstand ≠ Ganzgitter-Abstand\nkleines Residuum ≠ stabiler Fixpunkt\nidentischer Readout ≠ identischer16D-Zustand\n\nFROZEN / REPLAY: Außenwerte vorgegeben\nFULL: Reaktion aller576 Zellen',va='top')
  fig.tight_layout();save(fig,'04_spatial_and_phenotypic_recovery.png')

if __name__=='__main__':
  main()
