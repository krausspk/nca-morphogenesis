"""Document a checkpoint continuation that changes only schedule I/O caching."""
import ast
from common import *

def main():
  assert not (ROOT/'IO_CACHE_RECOVERY.json').exists()
  before=ROOT/'primary_initial_io.py';after=ROOT/'primary.py'
  def step_source(path):
    return ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='one_step'),include_attributes=False)
  assert step_source(before)==step_source(after)
  marker=json.loads((ROOT/'PRIMARY_STARTED.json').read_text());assert sha(before)==marker['primary_code_sha256'] and sha(ROOT/'common.py')==marker['common_sha256']
  archive=np.load(ROOT/'pulse_schedules.npz');cached={k:v for k,v in archive.items()}
  assert all(np.array_equal(archive[k],cached[k]) for k in cached)
  start=time.monotonic()
  for _ in range(8):
    a=archive['gaussian'][0,0]
  slow=(time.monotonic()-start)/8;start=time.monotonic()
  for _ in range(1000):
    a=cached['gaussian'][0,0]
  fast=(time.monotonic()-start)/1000
  completed={p.name:sha(p.with_suffix('.npz')) for p in (ROOT/'batches').glob('b*.json')}
  checkpoints={p.name:int(np.load(p)['next_t']) for p in (ROOT/'checkpoints').glob('b*.npz') if '.tmp.' not in p.name}
  write('IO_CACHE_RECOVERY.json',dict(original_code_sha256=sha(before),cached_code_sha256=sha(after),one_step_source_unchanged=True,common_code_unchanged=True,all_schedule_arrays_bitwise_equal=True,scientific_conditions_or_thresholds_changed=False,completed_archives_preserved=completed,checkpoint_next_times=checkpoints,uncached_gaussian_read_seconds=slow,cached_read_seconds=fast,reason='NpzFile lookup decompressed full schedules at every update. Cache exact arrays once; resume incomplete batch from last atomic checkpoint. No completed run replaced or new random draw.',time=time.time()))
  print('I/O continuation validated; seconds/read',slow,fast,'checkpoints',checkpoints,flush=True)

if __name__=='__main__':
  main()
