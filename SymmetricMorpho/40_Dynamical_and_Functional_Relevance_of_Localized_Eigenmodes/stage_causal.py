"""Conditional one-shot spectral removal with paired norm/support/complement controls."""
import time,csv
import numpy as np
import torch
from scipy.sparse import load_npz
from common import *
from stage_screen import simulate,summary

def main():
  assert not (ROOT/'causal_status.json').exists();start=time.time();screen=json.loads((ROOT/'screen_status.json').read_text());audit=json.loads((ROOT/'projector_audit.json').read_text());
  if screen['status']!='complete' or not audit['P11']['reliable']:
    progress('causal','skipped',reason='screen incomplete or spectral projector unreliable');return
  if time.time()-PLAN['created_unix']>PLAN['resources']['total_compute_seconds']-400:
    progress('causal','skipped',reason='remaining total wall budget below400seconds');return
  progress('causal','running');pilot=json.loads((ROOT/'pilot.json').read_text());device=pilot['device'];m=model_for(device);W,F0,target0=arrays();F=torch.from_numpy(F0).to(device);target=torch.from_numpy(target0).to(device);p=np.load(ROOT/'projectors.npz');Q=p['P11_Q'];D0=p['P11_D'];D=torch.from_numpy(D0).to(device);dirs=np.load(ROOT/'directions.npz')['unit_component_RMS']
  with (ROOT/'screen_trials.csv').open() as f:rows=list(csv.DictReader(f))
  selected=[]
  for kind in ['black','adjacent_white','other_white']:
    for severity in [1,2]:
      eligible=[r for r in rows if r['site_class']==kind and r['damaged']=='True' and r['final_correct']=='True' and (int(r['max_Hamming'])==1 if severity==1 else int(r['max_Hamming'])>=2)]
      if eligible:selected.append(dict(trial=int(eligible[0]['trial']),site_class=kind,severity='one' if severity==1 else 'two_or_more'))
  cases=[];replay_checks=[];records=json.loads((ROOT/'screen_records.json').read_text());batch=pilot['best']['batch']
  if selected:
    grouped={}
    for item in selected:grouped.setdefault((item['trial']//batch)*batch,[]).append(item)
    for begin,items in grouped.items():
      rr=records[begin:begin+batch];n=len(rr);h=F.repeat(n,1,1,1);ids=torch.arange(n,device=device);rpos=torch.tensor([r['row'] for r in rr],device=device);cpos=torch.tensor([r['col'] for r in rr],device=device);delta=np.stack([r['amplitude']*dirs[r['direction']] for r in rr]);h[ids,rpos,cpos]+=torch.from_numpy(delta).to(device);theta=h.new_zeros(n,24,24);archive=np.load(ROOT/f'screen_batches/batch_{begin:05d}.npz')
      with torch.inference_mode():
        for t in range(513):
          if t in [0,512]:
            dist=(h-F).square().mean((1,2,3)).sqrt().cpu().numpy();error=(m.logits(h)>0).reshape(n,576).cpu().numpy()!=target0.reshape(1,576);assert np.array_equal(error.sum(1),archive['errors'][t]);assert np.allclose(dist,archive['stats'][t,:,0],atol=1e-15,rtol=1e-12);replay_checks.append(dict(batch=begin,t=t,max_RMS_difference=float(abs(dist-archive['stats'][t,:,0]).max())))
            for item in items:cases.append(dict(**item,stage='early' if t==0 else 'late',intervention_t=t,state=h[item['trial']-begin].cpu().numpy()))
          if t<512:h,_=m.step(h,theta)
  else:
    natural=np.load(ROOT/'natural_selected_states.npz');tt=natural['times']
    for organism in [0,1]:
      for t in [128,256,512]:cases.append(dict(trial=-1,organism=organism,site_class='natural_no_damage',severity='microscopic_only',stage='natural',intervention_t=int(t),state=natural['states'][list(tt).index(t),organism]))
    selected=[]
  if not cases:
    progress('causal','skipped',reason='no admissible cases');return
  J=load_npz(T35/'F0_jacobian.npz');base_next=G(m,F[None]).cpu().numpy()[0];pre_root=numpy_pre(F0,m)
  random=np.random.default_rng(400100).normal(size=(2,9216));random/=np.linalg.norm(random,axis=1)[:,None];initial=[];arm_rows=[];pre=[]
  for case_id,case in enumerate(cases):
    state=case['state'];x=(state-F0).reshape(9216);coeff=D0@x;px=Q@coeff;scale=np.linalg.norm(px)
    if scale<=1e-12:continue
    actual_next=G(m,torch.from_numpy(state[None].copy()).to(device)).cpu().numpy()[0];next_delta=(actual_next-base_next).reshape(-1);den=np.linalg.norm(next_delta)/96;linear_E=float(np.linalg.norm(next_delta-J@x)/96/den) if den>1e-13 else None;switches=int(np.count_nonzero((numpy_pre(state,m)>0)!=(pre_root>0)))
    before_logits=m.readout.weight.cpu().numpy().reshape(16)@state.reshape(-1,16).T+m.readout.bias.item();before_mask=before_logits>0;weights=np.linalg.norm(px.reshape(576,16),axis=1);pre.append(state)
    interventions=[('baseline',np.zeros(9216)),('sham',np.zeros(9216)),('remove_half',.5*px),('remove_full',px)]
    for i in range(2):
      v=random[i];interventions.append((f'random{i}',v*scale));support=v.reshape(576,16);support=support/np.linalg.norm(support,axis=1)[:,None]*weights[:,None];assert np.allclose(np.linalg.norm(support,axis=1),weights,atol=1e-15);interventions.append((f'support{i}',support.reshape(-1)));comp=v-Q@(D0@v);comp=comp/np.linalg.norm(comp)*scale;assert np.linalg.norm(D0@comp)<1e-7*scale;interventions.append((f'complement{i}',comp))
    for label,change in interventions:
      after=state-change.reshape(24,24,16);actual=(after-F0).reshape(-1);after_logits=m.readout.weight.cpu().numpy().reshape(16)@after.reshape(-1,16).T+m.readout.bias.item();after_mask=after_logits>0
      if label=='remove_full':assert np.linalg.norm(D0@actual)<=1e-10*max(1,scale)
      row={k:v for k,v in case.items() if k!='state'};row.update(case=case_id,arm=label,horizon=2048,linear_E_pre=linear_E,pre_ReLU_switches=switches,pre_RMS=float(np.linalg.norm(x)/96),slow_pre_RMS=float(np.linalg.norm(coeff)/96),slow_post_RMS=float(np.linalg.norm(D0@actual)/96),intervention_RMS=float(np.linalg.norm(change)/96),direct_mask_changes=int(np.count_nonzero(before_mask!=after_mask)),pre_Hamming=int(np.count_nonzero(before_mask!=target0.ravel())),post_Hamming=int(np.count_nonzero(after_mask!=target0.ravel())),direct_logit_RMS=float(np.sqrt(np.mean((after_logits-before_logits)**2))))
      arm_rows.append(row);initial.append(after)
  if not initial:
    progress('causal','skipped',reason='all selected slow coordinates below floor');return
  states=np.stack(initial);stats,masks,final=simulate(m,torch.from_numpy(states).to(device),F,target,D,2048);summaries,errors=summary(stats,masks,target0)
  for row,s in zip(arm_rows,summaries):row.update(s)
  for case in sorted(set(r['case'] for r in arm_rows)):
    a=next(i for i,r in enumerate(arm_rows) if r['case']==case and r['arm']=='baseline');b=next(i for i,r in enumerate(arm_rows) if r['case']==case and r['arm']=='sham');assert np.array_equal(stats[:,a],stats[:,b]) and np.array_equal(masks[:,a],masks[:,b])
  save('causal_trials.npz',initial_h=states,final_h=final.cpu().numpy(),stats=stats,errors=errors,packed_masks=np.packbits(masks,axis=-1));write('causal_records.json',arm_rows);write('causal_selection.json',dict(rule=PLAN['C'],selected=selected,replay_checks=replay_checks,matched_control_norm='all controls match full alpha1 removal norm; alpha.5 is dose comparison',fallback_to_microscopic_only=not bool(selected)))
  with (ROOT/'causal_trials.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in arm_rows))));w.writeheader();w.writerows(arm_rows)
  progress('causal','complete',seconds=time.time()-start,cases=len(set(r['case'] for r in arm_rows)),arms=len(arm_rows),horizon=2048);print('StageC complete',time.time()-start)
if __name__=='__main__':main()
