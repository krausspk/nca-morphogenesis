"""Resource benchmark and prospective complete cohort manifest; no outcome selection."""
import platform
import subprocess
from common import *

def main():
  assert not (ROOT/'plan.json').exists()
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED and sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  env=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,host=platform.node(),resources=safe())
  for k,cmd in [('mounts',['df','-h','/','/data/claus/private']),('inodes',['df','-i','/data/claus/private']),('RAM',['free','-h']),('GPU',['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv'])]:
    env[k]=subprocess.check_output(cmd,text=True)
  timing={}
  for device in ['cpu']+(['cuda:0'] if torch.cuda.is_available() else []):
    m=model_for(torch.float32,device);h=torch.tensor(np.random.default_rng(380).standard_normal((64,24,24,16)),dtype=torch.float32,device=device)
    for _ in range(5):
      h=G(m,h)
    if device.startswith('cuda'):
      torch.cuda.synchronize()
    start=time.monotonic()
    for _ in range(100):
      h=G(m,h)
    if device.startswith('cuda'):
      torch.cuda.synchronize()
    timing[device]=(time.monotonic()-start)/100
  device=min(timing,key=timing.get)
  env['benchmark_seconds_per_64_step']=timing;env['chosen_device']=device;write('environment.json',env)
  records=[]
  def add(family,sigmas,n,base):
    for sigma in sigmas:
      for rep in range(n):
        seed=(380000+rep) if family=='clipped' else base+rep
        records.append(dict(id=f'r{len(records):04d}',family=family,sigma=sigma,replicate=rep,seed=seed,condition=f'{family}_s{sigma:g}',pair_key=f'{family if family!="clipped" else "gaussian"}:{rep}'))
  add('gaussian',[.05,.1,.2,.5,1,2,3,4],64,380000)
  for k,family in enumerate(['uniform','laplace','spatial1','spatial2','channel']):
    add(family,[.5,1,2],32,381000+k*1000)
  add('clipped',[2,4],16,380000)
  # Optional cohort is frozen and explicitly last; benchmark predicts ample budget.
  add('W_gaussian',[.5,1,2],32,387000)
  z=np.load(PREV/'roots.npz');W,F,target=roots()
  refs=json.loads((REF/'coarse.json').read_text());reference_ids=[r['id'] for r in refs if r['outcome'] not in ['W','F0']]
  sources={str(p.relative_to(PROJECT)):sha(p) for p in [SOURCE/'runs/R1/best.pt',PREV/'roots.npz',PREV/'target.npz',REF/'all_runs.json',REF/'coarse.json']+[REF/'trajectories'/f'{i}.npz' for i in reference_ids]}
  manifests={p.parent.name:sha(p) for p in PROJECT.glob('*/manifest.sha256') if p.parent.name.split('_')[0].isdigit() and 20<=int(p.parent.name.split('_')[0])<=37}
  write('runs_plan.json',records)
  write('plan.json',dict(task=38,checkpoint_sha256=EXPECTED,sources=sources,previous_manifests=manifests,roots_keys={k:list(z[k].shape) for k in z.files},Task37_reference_ids=reference_ids,
    device=device,threads=2,dtype_screen='float32',dtype_confirm='float64',stored_starts='Generated with NumPyfloat64 then rounded once tofloat32; these exact stored values are used by screen and promoted exactly forfloat64 fromt0; no new draw',
    pairing='Within each family common standardized field across sigma; primary64 independent replicate seeds; secondary families independent seeds; clipped first16 primary reps paired; W_gaussian separate cohort',
    generator='No coordinate-dependent operations, marker, organizer, seed insertion, rejection or temporal noise. Spatial circular Gaussian convolution normalized bysqrt(sum(kernel²)); channel0..3 equicorrelation.5 via commonGaussian percell. Theta fixed0.',
    records_sha256=sha(ROOT/'runs_plan.json'),runs=len(records),mandatory_runs=1024,optional_runs=96,order='as runs_plan.json; optionalW_gaussian last',batch_size=64,minimum_screen=1024,maximum_screen=4096,
    screen_stationary=[1e-6,1e-4],screen_known_provisional=[1e-5,1e-3],confirm_stationary=[1e-10,1e-8],confirm_known=[1e-10,1e-8],consecutive=32,
    confirmation_horizon=10000,confirmation_cap=48,confirmation_selection='Reserve8 baseline IDs r0000..r0007; reserve first4 unresolved IDs; then one representative per nonwhite canonicalmaskclass ranked by decreasing frequency then firstID (exactF class first); fill up to3 per nonwhiteclass fordiverse comparisons and all remaining exactF IDs, respecting48 cap; report unconfirmed; no extra perturbations',
    precision_audit='Atleast8 baseline and8 diverse nonwhite ifavailable; independent originalCPUfloat64 fromt0 vs GPUfloat32 screen constitutes precisionreplay. Independently derived NumPy one-step checks at saved starts/checkpoints/endpoints, not additional longreplays. Total extended trajectories atmost48.',
    microscopic_group_RMS_screen=1e-4,microscopic_group_RMS_confirm=1e-8,translation='canonical lexicographically minimal72 packedbytes over576 toroidal shifts; minimumrawtoroidalRMS viaFFT crosscorrelation followed by explicit directdifference; no rotational equivalence',
    F_like='all576 templateoverlaps; precision=intersection/blackcount, recall=intersection/20; exactmaskrequires576pixel equality; exactunion uses only fully contained templates, allunion equalsmask; placements mayoverlap, not independentobjects; fragmentthreshold precision>=.5 AND recall>=.5',
    snapshot_times=TIMES,history='scalar/masks at listed applicable times plus everyfinal32 (bothscreen andconfirm); restart every256 screen updates ondata mount; only selected confirmations storetime-sampled fullfields',
    figure_selection='atmost8 canonical endpointclasses byfrequency andfirstID, reserveW and exactF ifpresent; atmost3 runsperclass firstID; useconfirmedfields ifavailable; referencesseparate; trajectorytimes0,1,4,16,64,256,1024 plusactualend forMDS; atlastrajectorypanel0,4,16,64,256,1024,actualend, common1024horizon forshownscreens',
    MDS='joint rawcomponentRMS distances ofselectedstarts, logtimes andendpoints; metricSMACOF seeds3801,3802, max500iterations relativeimprovement1e-7; normalizedstress sqrt(sum(d-dhat)²/sum(d²)); reportSpearman; ifstress>.15 PCA3supplement, no fabricatedlandscape',
    uncertainty='Wilson95% per independentcondition; pairedGaussian sigma differences vsbaseline with pairedreplicate bootstrap10000 resamples seed3888; no independent sigma-sample assumption',
    resources=dict(max_compute_seconds=14400,estimated_screen_seconds=timing[device]*4096*18,estimated_total_seconds=timing[device]*4096*18+1200,estimated_peak_output_MiB=210,estimated_RAM_GiB=3,target_MiB=256,hard_MiB=512,data_reserve_GiB=5,inode_reserve=5000),stop='NoTask39, no training/spectra/rootrefinement/basinreconstruction, no manuscript changes'))
  print('Frozen',len(records),'starts; timing',timing,'device',device,flush=True)

if __name__=='__main__':
  main()
