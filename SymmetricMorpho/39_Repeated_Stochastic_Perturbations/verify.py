"""Independent readout/dynamics, pulse schedule, endpoints, PCA and linkage audit."""
import ast
from common import *
from analyze import window,episodes

def close(a,b,tol=2e-12):
  error=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));assert error<=tol,error
  return error

def main():
  plan=json.loads((ROOT/'plan.json').read_text());torch.set_num_threads(plan['CPU']['threads']);W,F,target=roots();m=model_for();weights={k:v.detach().numpy() for k,v in m.state_dict().items()};read=lambda h:(h@weights['readout.weight'][0]+weights['readout.bias'][0])>0
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED and sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  for name,value in plan['sources'].items():
    assert sha(PREV/name)==value
  previous_entries=0
  for name,value in plan['previous_manifests'].items():
    folder=PROJECT/name;manifest=folder/'manifest.sha256';assert sha(manifest)==value
    for line in manifest.read_text(encoding='utf-8-sig').splitlines():
      if not line.strip():
        continue
      digest,relative=line.split(None,1);relative=relative.lstrip('* ');assert sha(folder/relative)==digest,(name,relative);previous_entries+=1
  assert F.shape==W.shape==(24,24,16) and F.dtype==W.dtype==np.float64 and target.shape==(24,24) and target.sum()==20
  assert np.array_equal(read(F),target) and not read(W).any()
  root_errors={}
  for name,H in [('F0',F),('W',W)]:
    independent=numpy_G(H,weights);reference=G(m,torch.from_numpy(H[None])).numpy()[0];root_errors[name]=dict(independent_step_error=close(independent,reference),residual=float(np.sqrt(np.mean((independent-H)**2))))
    assert root_errors[name]['residual']<1e-12
  theta=torch.zeros((1,24,24),dtype=torch.float64);assert torch.equal(m.step(torch.from_numpy(F[None]),theta)[1],theta)
  assert plan['threshold']=='logit>0 black, equality0 white'
  schedule={k:v for k,v in np.load(ROOT/'pulse_schedules.npz').items()};provenance=json.loads((ROOT/'schedule_provenance.json').read_text())
  for p in provenance:
    r=p['replicate'];rng=np.random.default_rng(p['seed']);assert rng.bit_generator.state==p['initial_state']
    assert np.array_equal(rng.random(DRIVE),schedule['uniforms'][r]);assert np.array_equal(rng.integers(0,576,DRIVE,dtype=np.int16),schedule['sites'][r]);assert np.array_equal(rng.standard_normal((DRIVE,16)),schedule['gaussian'][r]);assert rng.bit_generator.state==p['final_state']
  assert sha(ROOT/'pulse_schedules.npz')==plan['schedules_sha256']
  rows=json.loads((ROOT/'runs.json').read_text());assert len(rows)==680 and sum(r['kind']=='primary' for r in rows)==672
  n_events=0;logit_error=0.;max_final_error=0.;numpy_step_error=0.;batches={};known=0
  for r in rows:
    b=r['batch'];j=r['local_index'];end=r['horizon']
    if b not in batches:
      batches={b:np.load(ROOT/f'batches/b{b:03d}.npz')};md=json.loads((ROOT/f'batches/b{b:03d}.json').read_text());assert sha(ROOT/f'batches/b{b:03d}.npz')==md['archive_sha256']
    z=batches[b];fl=z['floats'][:end+1,j];integers=z['integers'][:end+1,j];ev=z['events'];ev=ev[ev[:,0]==j];rep=r['replicate'];tt=np.flatnonzero(schedule['uniforms'][rep]<r['P']);assert np.array_equal(tt,ev[:,1]);assert np.array_equal(schedule['sites'][rep,tt],ev[:,2]);assert (ev[:,1]<DRIVE).all();delta=r['sigma']*schedule['gaussian'][rep,tt]
    close(np.linalg.norm(delta,axis=1),ev[:,3]) if len(ev) else None
    if len(ev):
      logit_error=max(logit_error,close(ev[:,7]-ev[:,6],delta@weights['readout.weight'][0]));assert (np.abs(ev[:,5]-integers[tt,0])<=1).all()
    n_events+=len(ev);assert fl[0,0]==0 and integers[0,0]==0 and np.isfinite(fl).all();assert np.array_equal(integers[:,0],integers[:,1]+integers[:,2]);assert end in [8192,14096]
    H=z['final'][j];mask=read(H);df=H-F;dw=H-W;nextH=numpy_G(H,weights);step=nextH-H
    final_values=[np.sqrt(np.mean(df*df)),abs(df).max(),np.sqrt(np.mean(dw*dw)),abs(dw).max(),np.sqrt(np.mean(step*step)),abs(step).max()]
    max_final_error=max(max_final_error,close(final_values,fl[-1]));assert np.array_equal(integers[-1],[np.sum(mask!=target),np.sum(mask&~target),np.sum(~mask&target)])
    for t,label in [(8192,r['fixed']),(end,r['final'])]:
      a=fl[t-31:t+1];out=label['outcome']
      if out in ['F0','W']:
        col=0 if out=='F0' else 2;assert ((a[:,col]<=1e-10)&(a[:,col+1]<=1e-8)).all();known+=1
      elif out=='other_stationary_candidate':
        assert ((a[:,4]<=1e-10)&(a[:,5]<=1e-8)).all()
      elif out=='translated_F0':
        assert np.array_equal(mask,np.roll(target,tuple(label['shift']),(0,1)));close(H,np.roll(F,tuple(label['shift']),(0,1)),1e-8)
      else:
        assert out=='unresolved'
    assert r['F0_recovery']==window((fl[DRIVE:,0]<=1e-10)&(fl[DRIVE:,1]<=1e-8));assert r['phenotype_recovery']==window(integers[DRIVE:,0]==0);assert r['driven_episodes']==episodes(integers[1:DRIVE+1,0],1)
    close(r['drive']['mean_dF'],fl[1:DRIVE+1,0].mean());close(r['drive']['fraction_exact'],(integers[1:DRIVE+1,0]==0).mean());close(r['drive_second_half']['mean_dF'],fl[2049:4097,0].mean())
  controls=[r for r in rows if r['kind']!='primary'];assert all(r['final']['outcome']=='F0' and r['drive']['max_D']==0 for r in controls)
  checks=[];selection=json.loads((ROOT/'replay_selection.json').read_text());pca=np.load(ROOT/'pca_fit.npz');X=pca['fit_h'].reshape(len(pca['fit_h']),-1);ww=pca['weights'];ww=ww/ww.sum();assert abs(ww.sum()-1)<1e-14
  for k,r in enumerate(selection['chosen']):
    fields=np.load(ROOT/f'selected/{r["id"]}_fields.npz');assert np.array_equal(pca['fit_h'][pca['run_index']==k],fields['h'][fields['fit_flags']]);close(pca['weights'][pca['run_index']==k].sum(),1.)
  assert np.array_equal(pca['fit_h'][-2],F) and np.array_equal(pca['fit_h'][-1],W) and not pca['local_fit_mask'][-1]
  for prefix in ['', 'local_']:
    close(pca['reference_'+('global' if not prefix else 'local')],np.array([np.zeros(2),(W-F).reshape(-1)@pca[prefix+'basis']]))
  for prefix,maskfit in [('',np.ones(len(X),bool)),('local_',pca['local_fit_mask'])]:
    basis=pca[prefix+'basis'];w=ww[maskfit];w=w/w.sum();xx=X[maskfit];mean=w@xx;close(mean,pca[prefix+'mean']);close(basis.T@basis,np.eye(2));var=np.sum((xx-mean)**2*w[:,None]);ev=np.sum(((xx-mean)@basis)**2*w[:,None],axis=0)/var;close(ev,pca[prefix+'explained'])
  for r in selection['chosen']:
    id=r['id'];s=np.load(ROOT/f'selected/{id}_fields.npz');p=np.load(ROOT/f'selected/{id}_projection.npz');dd=selection['designs'][id];event=dd['event'];idx={tuple(k):i for i,k in enumerate(dd['frames'])};before=s['h'][idx[event,'ordinary']];after=s['h'][idx[event,'pulse_plus']];site=int(schedule['sites'][r['replicate'],event]);expected=r['sigma']*schedule['gaussian'][r['replicate'],event];diff=after-before;where=np.flatnonzero(np.any(diff!=0,axis=-1));assert np.array_equal(where,[site]);close(diff.reshape(576,16)[site],expected)
    npstep=numpy_G(after,weights);close(npstep,s['h'][idx[event+1,'ordinary']]);numpy_step_error=max(numpy_step_error,float(abs(npstep-s['h'][idx[event+1,'ordinary']]).max()))
    for H,t,kind in zip(s['h'],s['time'],s['kind']):
      d=(H-F).reshape(-1);xy=d@pca['basis'];lxy=d@pca['local_basis']
      if kind=='ordinary':
        close(xy,p['global_xy'][t]);close(lxy,p['local_xy'][t]);assert np.array_equal(np.unpackbits(p['packed_masks'][t]).reshape(24,24).astype(bool),read(H));close(np.sqrt(np.mean((H-F)**2)),p['floats'][t,0])
      else:
        pulse=p['pulse'][p['pulse'][:,0]==t][0];close(xy,pulse[7:9]);close(lxy,pulse[9:11]);close(np.sqrt(np.mean((H-F)**2)),pulse[3]);assert np.sum(read(H)!=target)==pulse[4]
    checks.append(dict(id=id,pulse_locality=True,actual_next_state=True,all_archived_projection_frames=True))
  rec=json.loads((ROOT/'IO_CACHE_RECOVERY.json').read_text());original=ast.parse((ROOT/'primary_initial_io.py').read_text());current=ast.parse((ROOT/'primary.py').read_text());get=lambda tree:ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='one_step'));assert get(original)==get(current) and rec['one_step_source_unchanged']
  link=json.loads((ROOT/'figure_linkage.json').read_text());assert link['conditions_sha256']==sha(ROOT/'conditions.json') and link['pca_sha256']==sha(ROOT/'pca_fit.npz')
  for e in link['examples']:
    assert sha(ROOT/f'selected/{e["id"]}_fields.npz')==e['fields_sha256'] and sha(ROOT/f'selected/{e["id"]}_projection.npz')==e['projection_sha256']
  write('verification.json',dict(passed=True,previous_manifest_entries=previous_entries,checkpoint_sha256=EXPECTED,roots=root_errors,all_680_events_schedules_and_final_observables=True,event_count=n_events,max_pulse_logit_scaling_error=logit_error,max_final_observable_error=max_final_error,selected_numpy_next_state_error=numpy_step_error,frozen_theta=True,threshold='strict logit>0',no_recovery_pulses=True,common_random_schedule_bitwise_regenerated=True,all_recovery_labels_and_phase_summaries=True,selected_checks=checks,PCA_weighted_variance_and_projection=True,figure_linkage=True,io_cache_scientific_function_unchanged=True,controls_deterministic_not_independent_evidence=True,resources=safe()))
  print('Independent audit passed',n_events,'events;',previous_entries,'old entries unchanged',flush=True)

if __name__=='__main__':
  main()
