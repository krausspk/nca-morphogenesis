"""Resource-aware CPU float64 benchmark and prospective paired protocol."""
import platform
import subprocess
from common import *

def main():
  assert not (ROOT/'plan.json').exists()
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED and sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  torch.use_deterministic_algorithms(True);W,F,target=roots();env=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,host=platform.node(),resources=safe())
  for k,cmd in [('mounts',['df','-h','/','/data/claus/private']),('inodes',['df','-i','/data/claus/private']),('RAM',['free','-h']),('GPU',['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv']),('load',['uptime'])]:
    env[k]=subprocess.check_output(cmd,text=True)
  benchmark=[]
  for threads in [1,2,4]:
    torch.set_num_threads(threads);m=model_for()
    for batch in [8,16,32]:
      h=torch.from_numpy(np.repeat(F[None],batch,axis=0));w=torch.from_numpy(W);f=torch.from_numpy(F);tar=torch.from_numpy(target)
      for _ in range(4):
        h=G(m,h)
      begin=time.monotonic()
      for _ in range(64):
        values,ints,mask=metrics(m,h,w,f,tar);nxt=G(m,h);d=nxt-h
        norms=d.square().mean((1,2,3)).sqrt();maximum=d.abs().amax((1,2,3));h=nxt
      seconds=(time.monotonic()-begin)/64
      benchmark.append(dict(threads=threads,batch=batch,seconds_per_batch_step=seconds,seconds_per_run_step=seconds/batch))
  best=min(benchmark,key=lambda r:r['seconds_per_run_step']);torch.set_num_threads(best['threads']);m=model_for();res={}
  for name,h in [('F0',F),('W',W)]:
    delta=G(m,torch.from_numpy(h[None])).numpy()[0]-h
    res[name]=dict(RMS=float(np.sqrt(np.mean(delta*delta))),infinity=float(abs(delta).max()));assert res[name]['RMS']<1e-12
  assert np.array_equal(m.logits(torch.from_numpy(F)).numpy()>0,target) and not (m.logits(torch.from_numpy(W))>0).any()
  env['benchmark']=benchmark;env['chosen_CPU']=best;env['root_residuals']=res;write('environment.json',env)
  records=[]
  for kind,P,sigma in [('unperturbed',0.,1.),('sigma0',1.,0.)]:
    for rep in range(4):
      records.append(dict(id=f'control_{kind}_{rep}',kind=kind,P=P,sigma=sigma,replicate=rep))
  for P in [.001,.003,.01,.03,.1,.3,1.]:
    for sigma in [.1,.3,.6,1.,2.,4.]:
      for rep in range(16):
        records.append(dict(id=f'r{len(records)-8:04d}',kind='primary',P=P,sigma=sigma,replicate=rep))
  schedule=dict(uniforms=[],sites=[],gaussian=[]);provenance=[]
  for rep in range(16):
    seed=390000+rep;rng=np.random.default_rng(seed);initial=rng.bit_generator.state
    u=rng.random(DRIVE);site=rng.integers(0,576,DRIVE,dtype=np.int16);xi=rng.standard_normal((DRIVE,16))
    schedule['uniforms'].append(u);schedule['sites'].append(site);schedule['gaussian'].append(xi)
    provenance.append(dict(replicate=rep,seed=seed,initial_state=initial,final_state=rng.bit_generator.state))
  save('pulse_schedules.npz',**{k:np.asarray(v) for k,v in schedule.items()})
  write('schedule_provenance.json',provenance);write('runs_plan.json',records)
  manifests={p.parent.name:sha(p) for p in PROJECT.glob('*/manifest.sha256') if p.parent.name.split('_')[0].isdigit() and 20<=int(p.parent.name.split('_')[0])<=38}
  sources={n:sha(PREV/n) for n in ['roots.npz','target.npz','verification.json','manifest.sha256']}
  estimated=best['seconds_per_run_step']*680*MAX_END
  assert estimated<10800,'Worst-case estimate must leave at least1hour for analysis within4hour budget'
  write('plan.json',dict(task=39,checkpoint_sha256=EXPECTED,sources=sources,previous_manifests=manifests,runs=680,primary=672,controls=8,dtype='float64 throughout',device='CPU; GPU1busy98percent, otherjobs respected',CPU=best,
    drive_updates=DRIVE,recovery_minimum=4096,recovery_maximum=10000,phase_boundary='H4096 is drive-off; pulse times0..4095 only; ordinaryH(t), pulseH(t)+, thenG ->H(t+1)',
    pairing='same independent16 replicate schedules over every P/sigma condition; U<P onceperglobalupdate, oneuniformcell andfresh16DGaussian per event; no theta/readout changes or clipping',
    schedules_sha256=sha(ROOT/'pulse_schedules.npz'),records_sha256=sha(ROOT/'runs_plan.json'),threshold='logit>0 black, equality0 white',
    return_RMS=1e-10,return_inf=1e-8,sustained=32,stationarity_RMS=1e-10,stationarity_inf=1e-8,
    extension='At recovery4096 extend only unresolved labels to10000; F0/W/translatedknown/otherstationary stopat4096. All driven4096 updates mandatory. Fixed-batch arithmetic retained; values afterindividualhorizons invalid.',
    records='every ordinaryactualstate dF,infF,dW,infW,D,FP,FN,outgoingactualstepRMS/inf; sparsepostpulse dF,D,pre/post logit/norm/site; finalfields+final32diagnostics. No densefieldtrajectoriesforallruns.',
    statistics='drivenH1..4096,secondhalfH2049..4096; quantiles.05,.5,.95,.99; episodes withinphase,censorboundary; recoveryentry/confirmation32, persistedthroughend; fixed4096 recovery endpoints separatefromextendedfinal',
    figure_selection=dict(robust='primary run with all ordinary ANDpostpulse D0, at least1pulse andF0fixedreturn; chooseconditionwithlargestmedian mean_dF amongeligible thennearestmedianrun,tieID',regenerative='completed ordinarydriven damageepisode andF0fixedreturn; medianmaxD amongeligible,tieID',nonreturn='finalnotF0; prioritizeW,translatedF0,otherstationary,unresolved; highestconditionnonreturnfraction thennearestconditionmedianmaxD,tieID',examples='illustrative, alternatives retained; no fabricatedmissingregime'),
    PCA='One weightedcommon rawfield basis; equalweight perselectedrun:40equallyspaceddriven+40recoveryfields andpre/postofupto4quantileevents; W/Frefeachweight1/88. Mean-centeringforfit, subtractprojectedF0 forplots; no channelstandardization/alignment. SeparatelocalF-returnbasis supplement; sampleweights/bases stored.',
    illustrative_replay='rerunoriginalfixedbatcheswithidenticalschedules, verifybitwise scalar/fieldcheckpoints; firstpasscompactfitfields/snapshots, secondpassprojecteveryactualstatefixedbasis, onlycoordinates/masks; no newreplicates',
    snapshot_rule='selectedevent: robustlargestinstantaneous dF increase; regenerative latestpulse precedinglongestcompleteddamageepisode; nonreturnlargestinstantaneous D. Storepre,pulse+,postupdate,episodepeak/repair andfinalactualstates withactualtimes.',
    uncertainty='Wilson95% forbinomialrun outcomes; mean/quantileuncertainty fromindependentreplicates, pairedbootstrap acrossconditions seed3999,10000 resamples; no timepointpseudo-replicates',
    resources=dict(worst_case_seconds_estimate=estimated,maximum_compute_seconds=14400,target_output_MiB=440,hard_output_MiB=512,RAM_estimate_GiB=3,data_reserve_GiB=5,inode_reserve=5000),optional='No extra refinement,20kdrives,singlepulsecohorts,Jacobian orMDS untilprimary complete; bydefaultskipthese tofocusondelivery',stop='NoTask40, no training, no manuscript edits'))
  print('Frozen680runs CPU',best,'worstcase seconds',round(estimated),flush=True)

if __name__=='__main__':
  main()
