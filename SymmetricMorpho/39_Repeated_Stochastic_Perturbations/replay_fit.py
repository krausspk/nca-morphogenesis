"""Reconstruct selected original batches; balanced PCA fit and real snapshot fields."""
from common import *
from primary import one_step

def design(row,z):
  j=row['local_index'];ev=z['events'];ev=ev[ev[:,0]==j];end=row['horizon'];role=row['role']
  if role=='regenerative':
    episode=max([e for e in row['driven_episodes'] if not e['right_censored']],key=lambda e:(e['duration'],-e['start']))
    before=ev[ev[:,1]<=episode['start']-1];event=int(before[-1,1]);a=episode['start'];b=episode['return_time'];peak=a+int(np.argmax(z['integers'][a:b,j,0]))
    extra=[(peak,'ordinary'),(b,'ordinary')]
  elif role=='robust':
    gain=ev[:,4]-z['floats'][ev[:,1].astype(int),j,0];event=int(ev[np.argmax(gain),1]);extra=[(min(event+32,DRIVE),'ordinary'),(DRIVE,'ordinary')]
  else:
    event=int(ev[np.argmax(ev[:,5]),1]);extra=[(DRIVE,'ordinary')]
  snapshots=list(dict.fromkeys([(event,'ordinary'),(event,'pulse_plus'),(event+1,'ordinary')]+extra+[(end,'ordinary')]))
  ordinary=set(map(int,np.linspace(0,DRIVE,40,dtype=int)))|set(map(int,np.linspace(DRIVE,end,40,dtype=int)))
  pe=ev[np.unique(np.linspace(0,len(ev)-1,min(4,len(ev)),dtype=int)),1].astype(int).tolist()
  fit=set((t,'ordinary') for t in ordinary)|set((t,k) for t in pe for k in ['ordinary','pulse_plus'])
  frames=sorted(fit|set(snapshots),key=lambda k:(k[0],k[1]=='pulse_plus'))
  return dict(event=event,snapshots=[list(k) for k in snapshots],frames=[list(k) for k in frames],fit_flags=[k in fit for k in frames],fit_pulse_times=pe)

def fit_basis(H,weights):
  X=H.reshape(len(H),-1);weights=np.asarray(weights);weights=weights/weights.sum();mean=weights@X
  U,s,V=np.linalg.svd((X-mean)*np.sqrt(weights[:,None]),full_matrices=False)
  return mean,V[:2].T,(s*s/(s*s).sum())[:2]

def main():
  assert (ROOT/'primary_complete.json').exists() and not (ROOT/'pca_fit.npz').exists()
  plan=json.loads((ROOT/'plan.json').read_text());torch.set_num_threads(plan['CPU']['threads']);torch.use_deterministic_algorithms(True)
  rows={r['id']:r for r in json.loads((ROOT/'runs.json').read_text())};selection=json.loads((ROOT/'selection.json').read_text());records=json.loads((ROOT/'runs_plan.json').read_text());schedule={k:v for k,v in np.load(ROOT/'pulse_schedules.npz').items()};Wn,Fn,tn=roots();W=torch.from_numpy(Wn);F=torch.from_numpy(Fn);target=torch.from_numpy(tn);m=model_for();B=plan['CPU']['batch']
  chosen=[dict(**rows[e['id']],role=e['role']) for e in selection['examples']];designs={}
  for r in chosen:
    z=np.load(ROOT/f'batches/b{r["batch"]:03d}.npz');designs[r['id']]=design(r,z)
  write('replay_selection.json',dict(chosen=chosen,designs=designs,selection_sha256=sha(ROOT/'selection.json'),code_sha256=sha(ROOT/'replay_fit.py')))
  (ROOT/'selected').mkdir(exist_ok=True);checks=[]
  for b in sorted({r['batch'] for r in chosen}):
    batch=records[b*B:(b+1)*B];z={k:v for k,v in np.load(ROOT/f'batches/b{b:03d}.npz').items()};members=[r for r in chosen if r['batch']==b];end=max(r['horizon'] for r in members);h=F[None].repeat(len(batch),1,1,1)
    captured={r['id']:{} for r in members};errors={r['id']:0. for r in members};exact={r['id']:True for r in members}
    wanted={r['id']:set(map(tuple,designs[r['id']]['frames'])) for r in members}
    for t in range(end+1):
      if t%1024==0:
        assert time.time()-json.loads((ROOT/'PRIMARY_STARTED.json').read_text())['time']<14400
      for r in members:
        if (t,'ordinary') in wanted[r['id']]:
          captured[r['id']][t,'ordinary']=h[r['local_index']].numpy().copy()
      nxt,fl,ints,mask,event=one_step(m,h,t,batch,schedule,W,F,target)
      for r in members:
        j=r['local_index'];id=r['id']
        if t<=r['horizon']:
          error=float(abs(fl[j]-z['floats'][t,j]).max());errors[id]=max(errors[id],error);exact[id]&=np.array_equal(fl[j],z['floats'][t,j])
          assert error<=1e-12 and np.array_equal(ints[j],z['integers'][t,j]),(id,t,error)
        if (t,'pulse_plus') in wanted[id]:
          assert t<DRIVE and any(event[:,0]==j)
          captured[id][t,'pulse_plus']=h[j].numpy().copy()
        if t==r['horizon']:
          assert np.array_equal(h[j].numpy(),z['final'][j]),(id,'final field')
      h=nxt
    for r in members:
      id=r['id'];d=designs[id];frames=list(map(tuple,d['frames']));H=np.array([captured[id][k] for k in frames]);save(f'selected/{id}_fields.npz',h=H,time=np.array([k[0] for k in frames]),kind=np.array([k[1] for k in frames]),fit_flags=np.array(d['fit_flags']),snapshot_indices=np.array([frames.index(tuple(k)) for k in d['snapshots']]))
      checks.append(dict(id=id,all_scalars_bitwise=bool(exact[id]),max_scalar_error=errors[id],all_Hamming_exact=True,final_field_bitwise=True))
    write('selected_replay_progress.json',dict(completed=checks))
    print('selected batch',b,'validated',checks[-len(members):],flush=True)
  fields=[];weights=[];run_index=[]
  for k,r in enumerate(chosen):
    z=np.load(ROOT/f'selected/{r["id"]}_fields.npz');H=z['h'][z['fit_flags']];fields.extend(H);weights.extend([1/len(H)]*len(H));run_index.extend([k]*len(H))
  fields.extend([Fn,Wn]);weights.extend([1/88,1/88]);run_index.extend([-1,-2]);H=np.asarray(fields);weights=np.array(weights);run_index=np.array(run_index)
  mean,basis,explained=fit_basis(H,weights)
  local=np.array([k<0 and k!=-2 or k>=0 and chosen[k]['fixed']['outcome']=='F0' for k in run_index]);lmean,lbasis,lexplained=fit_basis(H[local],weights[local])
  save('pca_fit.npz',fit_h=H,weights=weights,run_index=run_index,mean=mean,basis=basis,explained=explained,local_mean=lmean,local_basis=lbasis,local_explained=lexplained,local_fit_mask=local,F0=Fn,W=Wn,reference_global=np.array([np.zeros(2),(Wn-Fn).reshape(-1)@basis]),reference_local=np.array([np.zeros(2),(Wn-Fn).reshape(-1)@lbasis]))
  write('pca_fit.json',dict(global_explained=explained.tolist(),local_explained=lexplained.tolist(),sample_count=len(H),per_run_total_weights={r['id']:float(weights[run_index==k].sum()) for k,r in enumerate(chosen)},reference_weight_each=1/88,fit_center='weightedmean',plot_center='subtractprojectedF0',no_channel_standardization=True,no_translation_alignment=True,local_fit='selectedfixedF0returnruns plusF0reference, Wexcluded',checks=checks,archive_sha256=sha(ROOT/'pca_fit.npz')))
  print('PCA fit global/local',explained,lexplained,flush=True)

if __name__=='__main__':
  main()
