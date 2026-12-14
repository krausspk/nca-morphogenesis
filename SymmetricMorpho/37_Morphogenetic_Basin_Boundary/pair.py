"""Selected exact starts: independent original Torch and NumPy replays, same horizon."""
import json
import numpy as np
import torch
from common import *
from experiment import classify

def measure(h,nxt,previous,m,W,F,target):
  log=m.logits(h).numpy();mask=log>0;x=h.numpy();step=nxt.numpy()-x
  dw=x-W;df=x-F
  a=np.stack((np.sqrt(np.mean(dw*dw,axis=(1,2,3))),np.sqrt(np.mean(df*df,axis=(1,2,3))),abs(dw).max((1,2,3)),abs(df).max((1,2,3)),mask.sum((1,2)),(mask!=target).sum((1,2)),np.sqrt(np.mean(step*step,axis=(1,2,3))),(-log).min((1,2)),np.where(target,log,-log).min((1,2)),abs(log).min((1,2)),(mask!=previous).sum((1,2)),abs(step).max((1,2,3))),axis=1)
  return a,mask,log

def main():
  assert not (ROOT/'pair_complete.json').exists()
  selection=json.loads((ROOT/'selection.json').read_text());rows={r['id']:r for r in json.loads((ROOT/'all_runs.json').read_text())}
  m=model_for();w={k:v.numpy().copy() for k,v in m.state_dict().items()};W,F,target=roots()
  attempts=[]
  candidates=[selection['visual']]+[p for p in selection['fallback_pairs'] if p!=selection['visual']]
  for attempt,pair in enumerate(candidates):
    ids=[pair['left'],pair['right']];data=[np.load(ROOT/'trajectories'/f'{i}.npz') for i in ids]
    initial=np.stack([z['initial'] for z in data]);horizon=max(rows[i]['horizon'] for i in ids)
    short=min(rows[i]['horizon'] for i in ids)
    dif=np.flatnonzero((data[0]['packed_masks'][:short+1]!=data[1]['packed_masks'][:short+1]).any(axis=1))
    divergence=int(dif[0]) if len(dif) else None
    times={0,horizon}
    if divergence is not None:
      times.update([max(0,divergence-1),divergence,(divergence+horizon)//2])
    for t in np.linspace(0,horizon,7,dtype=int):
      if len(times)>=7:
        break
      times.add(int(t))
    times=sorted(times)
    checkpoints=sorted(set(times+[min(t,horizon) for t in [1,32,128,512,1024]]))
    h=torch.from_numpy(initial.copy());prev=(m.logits(h).numpy()>0)
    metrics=[];masks=[];snap=[];logs=[];check=[];rms=[]
    for t in range(horizon+1):
      nxt=G(m,h);a,mask,log=measure(h,nxt,prev,m,W,F,target)
      metrics.append(a);masks.append(np.packbits(mask.reshape(2,576),axis=1))
      d=h[1]-h[0];rms.append(float(d.square().mean().sqrt()))
      if t in times:
        snap.append(h.numpy().copy());logs.append(log)
      if t in checkpoints:
        check.append(h.numpy().copy())
      prev=mask;h=nxt
    metrics=np.asarray(metrics);masks=np.asarray(masks);check=np.asarray(check)
    reference_metrics=[];reference_masks=[];reference_checkpoint=[]
    x=initial.copy();prev=(x@w['readout.weight'].T+w['readout.bias'])[...,0]>0
    for t in range(horizon+1):
      nxt=numpy_G(x,w)
      a,mask,_=measure(torch.from_numpy(x),torch.from_numpy(nxt),prev,m,W,F,target)
      reference_metrics.append(a);reference_masks.append(np.packbits(mask.reshape(2,576),axis=1))
      if t in checkpoints:
        reference_checkpoint.append(x.copy())
      prev=mask;x=nxt
    reference_metrics=np.asarray(reference_metrics);reference_masks=np.asarray(reference_masks);reference_checkpoint=np.asarray(reference_checkpoint)
    expected=[rows[i]['outcome'] for i in ids]
    original_outcomes=[classify(metrics[:,j]) for j in range(2)];numpy_outcomes=[classify(reference_metrics[:,j]) for j in range(2)]
    compare=[]
    for j,z in enumerate(data):
      length=len(z['metrics'])
      difference=abs(metrics[:length,j]-z['metrics'])
      compare.append(dict(id=ids[j],metrics_max_abs=float(difference.max()),mask_exact=bool(np.array_equal(masks[:length,j],z['packed_masks'])),final_rms=float(np.sqrt(np.mean((check[-1,j]-z['final'])**2))) if length==horizon+1 else None))
    checkpoint_error=float(np.sqrt(np.mean((check-reference_checkpoint)**2,axis=(2,3,4))).max())
    numpy_scalar=float(abs(metrics-reference_metrics).max());numpy_mask=bool(np.array_equal(masks,reference_masks))
    passed=(expected==original_outcomes==numpy_outcomes and checkpoint_error<=1e-7 and numpy_scalar<=1e-6 and numpy_mask and all(r['metrics_max_abs']<=1e-6 and r['mask_exact'] for r in compare))
    rec=dict(attempt=attempt,pair=pair,ids=ids,horizon=horizon,expected=expected,original_outcomes=original_outcomes,numpy_outcomes=numpy_outcomes,source_comparison=compare,numpy_checkpoint_rms_max=checkpoint_error,numpy_scalar_max_abs=numpy_scalar,numpy_masks_exact=numpy_mask,passed=passed)
    attempts.append(rec);write('robustness_attempts.json',attempts)
    save(f'robustness_attempt_{attempt:02d}.npz',initial=initial,checkpoints=check,numpy_checkpoints=reference_checkpoint,checkpoint_times=np.array(checkpoints),metrics=metrics,numpy_metrics=reference_metrics,packed_masks=masks,numpy_packed_masks=reference_masks)
    print('independent_pair',attempt,'passed',passed,'checkpoint RMS',checkpoint_error,flush=True)
    if passed:
      sep=float(np.sqrt(np.mean((initial[1]-initial[0])**2)));scale=float(np.sqrt(np.mean((F-W)**2)))
      actual_div=np.flatnonzero((masks[:,0]!=masks[:,1]).any(axis=1));growth=np.flatnonzero(np.asarray(rms)>=max(10*sep,1e-8))
      log0=np.asarray(logs)[0];initial_pixels=int(np.unpackbits(masks[0,0]^masks[0,1]).sum())
      save('figure_data.npz',initial=initial,final=check[-1],alphas=np.array([rows[i]['alpha'] for i in ids]),W=W,F0=F,target=target,metrics=metrics,columns=np.array(COLS),packed_masks=masks,snapshot_times=np.array(times),snapshot_h=np.asarray(snap),snapshot_logits=np.asarray(logs),pair_rms=np.asarray(rms),initial_logit_difference=log0[1]-log0[0],scan_alphas=np.array([r['alpha'] for r in rows.values()]),scan_outcomes=np.array([r['outcome'] for r in rows.values()]),scan_horizons=np.array([r['horizon'] for r in rows.values()]))
      write('pair_complete.json',dict(completed=True,selected_ids=ids,alpha=[rows[i]['alpha'] for i in ids],outcomes=expected,horizon=horizon,snapshot_times=times,snapshot_selection_initial_divergence=divergence,first_mask_divergence=int(actual_div[0]) if len(actual_div) else None,first_micro_growth=int(growth[0]) if len(growth) else None,separation_rms=sep,delta_alpha=pair['width'],root_separation_rms=scale,predicted_separation_rms=pair['width']*scale,separation_abs_discrepancy=abs(sep-pair['width']*scale),initial_different_pixels=initial_pixels,initial_logit_difference_max=float(abs(log0[1]-log0[0]).max()),robustness_attempt=attempt,precision_sensitive_refined_pair=attempt>0,figure_data_sha256=sha(ROOT/'figure_data.npz')))
      break
  else:
    write('pair_complete.json',dict(completed=False,reason='No reproducible opposite pair under frozen comparison tolerances'))

if __name__=='__main__':
  main()
