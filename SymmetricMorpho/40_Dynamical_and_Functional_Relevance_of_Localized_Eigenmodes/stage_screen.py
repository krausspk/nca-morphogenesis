"""StageB2 paired single-cell pulse screen; float64, bounded batches, full masks."""
import time,csv,sys
import numpy as np
import torch
from common import *
FIELDS=['RMS','infinity','margin','slow_RMS']
def simulate(m,initial,F,target,D,horizon):
  n=len(initial);device=initial.device;theta=initial.new_zeros(n,24,24);h=initial.clone();stats=torch.empty((horizon+1,n,4),dtype=torch.float64,device=device);masks=torch.empty((horizon+1,n,576),dtype=torch.bool,device=device)
  with torch.inference_mode():
    for t in range(horizon+1):
      d=h-F;logit=m.logits(h);binary=logit>0;coeff=d.reshape(n,9216)@D.T
      stats[t]=torch.stack((d.square().mean((1,2,3)).sqrt(),d.abs().amax((1,2,3)),torch.where(target,logit,-logit).amin((1,2)),coeff.square().sum(1).sqrt()/96),dim=1);masks[t]=binary.reshape(n,576)
      if t<horizon:h,_=m.step(h,theta)
  return stats.cpu().numpy(),masks.cpu().numpy(),h

def summary(stats,masks,Ftarget,initial_t=0):
  errors=np.count_nonzero(masks!=Ftarget.reshape(1,1,576),axis=-1);fp=np.count_nonzero(masks&~Ftarget.reshape(1,1,576),axis=-1);fn=np.count_nonzero(~masks&Ftarget.reshape(1,1,576),axis=-1);rows=[]
  for i in range(stats.shape[1]):
    bad=np.flatnonzero(errors[:,i]>0);damaged=bool(len(bad));last=int(bad[-1]+initial_t) if damaged else -1;final_correct=bool(errors[-1,i]==0);good=(stats[:,i,0]<=1e-10)&(stats[:,i,1]<=1e-8);streak=np.convolve(good.astype(int),np.ones(32,dtype=int),mode='valid');ret=np.flatnonzero(streak==32);first=int(ret[0]+31+initial_t) if len(ret) else -1
    rows.append(dict(damaged=damaged,immediate_Hamming=int(errors[0,i]),max_Hamming=int(errors[:,i].max()),integrated_Hamming=int(errors[:,i].sum()),max_false_positive=int(fp[:,i].max()),max_false_negative=int(fn[:,i].max()),last_incorrect=last,phenotype_recovery_entry=last+1 if damaged and final_correct else -1,phenotype_censored=bool(damaged and not final_correct),final_correct=final_correct,first_micro_return=first,micro_return_at_end=bool(good[-32:].all()),RMS_initial=float(stats[0,i,0]),RMS_final=float(stats[-1,i,0]),infinity_final=float(stats[-1,i,1]),minimum_margin=float(stats[:,i,2].min()),slow_initial_RMS=float(stats[0,i,3]),slow_peak_RMS=float(stats[:,i,3].max()),slow_final_RMS=float(stats[-1,i,3]),slow_integrated_RMS=float(stats[:,i,3].sum())))
  return rows,errors

def main():
  assert not (ROOT/'screen_started.json').exists();pilot=json.loads((ROOT/'pilot.json').read_text());selected=pilot['selected']
  if selected is None:progress('screen','skipped',reason='No frozen priority screen meets compute budget');return
  audit=json.loads((ROOT/'projector_audit.json').read_text());assert audit['P11']['reliable'],'B2 slow amplitude requires audited projector'
  write('screen_started.json',dict(plan_sha256=sha(ROOT/'plan.json'),script_sha256=sha(ROOT/'stage_screen.py'),time=time.time(),selected=selected));progress('screen','running',completed=0,total=selected['trials']);start=time.time();W,F0,target0=arrays();device=pilot['device'];m=model_for(device);F=torch.from_numpy(F0).to(device);target=torch.from_numpy(target0).to(device);D=torch.from_numpy(np.load(ROOT/'projectors.npz')['P11_D']).to(device);directions=np.load(ROOT/'directions.npz')['unit_component_RMS'];distance=np.load(T36/'modes.npz')['distance_F'];records=[]
  for site in range(576):
    kind='black' if target0.ravel()[site] else ('adjacent_white' if distance.ravel()[site]==1 else 'other_white')
    for amp in selected['amplitudes']:
      for direction in range(selected['directions']):records.append(dict(trial=len(records),site=site,row=site//24,col=site%24,u=site%24 if site%24<12 else site%24-24,v=-(site//24 if site//24<12 else site//24-24),site_class=kind,amplitude=amp,direction=direction,horizon=1024))
  batch=pilot['best']['batch'];rows=[];extensions={};(ROOT/'screen_batches').mkdir(exist_ok=True);write('screen_records.json',records)
  for begin in range(0,len(records),batch):
    rr=records[begin:begin+batch];n=len(rr);initial=F.repeat(n,1,1,1)
    delta=np.stack([r['amplitude']*directions[r['direction']] for r in rr]);ridx=torch.arange(n,device=device);rpos=torch.tensor([r['row'] for r in rr],device=device);cpos=torch.tensor([r['col'] for r in rr],device=device);initial[ridx,rpos,cpos]+=torch.from_numpy(delta).to(device)
    before=time.time();stats,masks,final=simulate(m,initial,F,target,D,1024);summaries,errors=summary(stats,masks,target0)
    for j,(r,s) in enumerate(zip(rr,summaries)):
      expected=r['amplitude']/24;assert abs(stats[0,j,0]-expected)<1e-13
      row=dict(**r,**s);rows.append(row);key=r['site_class']+'_'+str(r['amplitude'])
      if r['amplitude'] in [min(selected['amplitudes']),max(selected['amplitudes'])] and not s['micro_return_at_end'] and key not in extensions:extensions[key]=dict(record=row,state=final[j].cpu().numpy())
    save(f'screen_batches/batch_{begin:05d}.npz',trial_ids=np.array([r['trial'] for r in rr]),stats=stats,errors=errors,packed_masks=np.packbits(masks,axis=-1))
    with (ROOT/'screen_trials.csv').open('w',newline='') as f:
      writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if extensions:save('extension_candidates.npz',trial_ids=np.array([v['record']['trial'] for v in extensions.values()]),states=np.stack([v['state'] for v in extensions.values()]))
    progress('screen','running',completed=begin+n,total=len(records),seconds=time.time()-start,last_batch_seconds=time.time()-before);print('screen',begin+n,'/',len(records),'seconds',time.time()-start,flush=True);safe()
    size=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());assert size<2*2**30,'Output budget reached'
    if time.time()-start>PLAN['B']['selection_by_runtime_only']['budget_seconds']*1.3 and begin+n<len(records):
      progress('screen','partial_budget_stop',completed=begin+n,total=len(records),seconds=time.time()-start);return
  # Continue only the first unresolved case from each fixed siteclass/amplitude stratum.
  ext_rows=[]
  if extensions:
    items=list(extensions.values())[:6];initial=torch.from_numpy(np.stack([v['state'] for v in items])).to(device);stats,masks,final=simulate(m,initial,F,target,D,3072);summaries,errors=summary(stats,masks,target0,1024)
    save('screen_extensions.npz',trial_ids=np.array([v['record']['trial'] for v in items]),stats=stats,packed_masks=np.packbits(masks,axis=-1),errors=errors,final_h=final.cpu().numpy())
    for v,s in zip(items,summaries):ext_rows.append(dict(trial=v['record']['trial'],site_class=v['record']['site_class'],amplitude=v['record']['amplitude'],horizon=4096,**s))
    with (ROOT/'screen_extensions.csv').open('w',newline='') as f:
      writer=csv.DictWriter(f,fieldnames=list(ext_rows[0]));writer.writeheader();writer.writerows(ext_rows)
  progress('screen','complete',completed=len(records),total=len(records),seconds=time.time()-start,extensions=len(ext_rows));print('StageB2 complete',flush=True)
if __name__=='__main__':main()
