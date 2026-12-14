"""Project every actual selected state and pulse on the single fixed PCA bases."""
from common import *
from primary import one_step

def main():
  assert (ROOT/'pca_fit.npz').exists() and not (ROOT/'project_complete.json').exists()
  plan=json.loads((ROOT/'plan.json').read_text());torch.set_num_threads(plan['CPU']['threads']);torch.use_deterministic_algorithms(True)
  select=json.loads((ROOT/'replay_selection.json').read_text());chosen=select['chosen'];records=json.loads((ROOT/'runs_plan.json').read_text());schedule={k:v for k,v in np.load(ROOT/'pulse_schedules.npz').items()};pca=np.load(ROOT/'pca_fit.npz');basis=pca['basis'];local=pca['local_basis'];Wn,Fn,tn=roots();W=torch.from_numpy(Wn);F=torch.from_numpy(Fn);target=torch.from_numpy(tn);m=model_for();B=plan['CPU']['batch'];checks=[]
  for b in sorted({r['batch'] for r in chosen}):
    batch=records[b*B:(b+1)*B];members=[r for r in chosen if r['batch']==b];z={k:v for k,v in np.load(ROOT/f'batches/b{b:03d}.npz').items()};h=F[None].repeat(len(batch),1,1,1);end=max(r['horizon'] for r in members)
    arrays={r['id']:dict(global_xy=np.zeros((r['horizon']+1,2)),local_xy=np.zeros((r['horizon']+1,2)),packed_masks=np.zeros((r['horizon']+1,72),np.uint8),pulse=[]) for r in members};error={r['id']:0. for r in members}
    for t in range(end+1):
      if t%1024==0:
        assert time.time()-json.loads((ROOT/'PRIMARY_STARTED.json').read_text())['time']<14400
      for r in members:
        if t<=r['horizon']:
          j=r['local_index'];d=(h[j].numpy()-Fn).reshape(-1);a=arrays[r['id']];a['global_xy'][t]=d@basis;a['local_xy'][t]=d@local
      nxt,fl,ints,mask,event=one_step(m,h,t,batch,schedule,W,F,target)
      for r in members:
        id=r['id'];j=r['local_index'];a=arrays[id]
        if t<=r['horizon']:
          discrepancy=float(abs(fl[j]-z['floats'][t,j]).max());error[id]=max(error[id],discrepancy);assert discrepancy<=1e-12 and np.array_equal(ints[j],z['integers'][t,j]);a['packed_masks'][t]=np.packbits(mask[j])
        rows=event[event[:,0]==j]
        if len(rows):
          d=(h[j].numpy()-Fn).reshape(-1);a['pulse'].append(np.r_[rows[0,1:],d@basis,d@local])
        if t==r['horizon']:
          assert np.array_equal(h[j].numpy(),z['final'][j])
      h=nxt
    for r in members:
      id=r['id'];j=r['local_index'];end=r['horizon'];a=arrays[id]
      save(f'selected/{id}_projection.npz',global_xy=a['global_xy'],local_xy=a['local_xy'],packed_masks=a['packed_masks'],pulse=np.array(a['pulse']).reshape(-1,11),floats=z['floats'][:end+1,j],integers=z['integers'][:end+1,j],pulse_columns=np.array(['t','site','norm','dF_plus','D_plus','site_logit_pre','site_logit_plus','globalPC1_plus','globalPC2_plus','localPC1_plus','localPC2_plus']))
      checks.append(dict(id=id,max_scalar_error=error[id],Hamming_every_state_exact=True,final_state_bitwise=True))
    write('projection_progress.json',dict(checks=checks))
    print('projected originalbatch',b,flush=True)
  write('project_complete.json',dict(completed=True,checks=checks,pca_sha256=sha(ROOT/'pca_fit.npz'),code_sha256=sha(ROOT/'replay_project.py'),resources=safe()))

if __name__=='__main__':
  main()
