"""Freeze the memory endpoint before computing any new source statistics."""
import json
import hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'25_Hidden_Morphogenetic_Fields'
def sha(p):
  return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
  (ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def main():
  assert not (ROOT/'plan.json').exists(),'Do not change a frozen analysis plan'
  manifest={line.split('  ',1)[1]:line.split('  ',1)[0] for line in (SOURCE/'manifest.sha256').read_text().splitlines()}
  names=['raw_full.npz','README.md','audit.json','organisms.json','pca_basis.npz','simulation.json']
  hashes={name:sha(SOURCE/name) for name in names}
  assert all(value==manifest[name] for name,value in hashes.items())
  write('plan.json',dict(source='Task25 only; already canonical seed-relative full32x49x24x24x16 fields',source_hashes=hashes,
    source_manifest_sha256=sha(SOURCE/'manifest.sha256'),organisms=list(range(32)),times=list(range(49)),map_times=[0,1,2,6,16,32,48],
    regions={'F':'20 target cells','seed':'one cell0,0; also part of local_background','local_background':'149 non-F cells in[-6,6]^2','full_grid':'576 cells supplementary'},
    residual='subtract mean over all32 organisms at each fixed position and time; population variance denominator32',
    pair_distances='all496 unordered organism pairs; mean Euclidean vs RMS distance separately',
    similarity_denominator='fixed RMS of pairwise distances among20 organism-mean F states at t48,190 spatial pairs',
    primary_memory=dict(region='F',time=48,statistic='sum(e0*et)/sqrt(sum(e0^2)*sum(et^2)) over all organisms,cells,channels',
      tails='two-sided absolute statistic',permutations=999,seed=280028,generator='NumPy default_rng PCG64',
      block='permute whole final organism fields; same permutation for all positions/channels; shared permutations across endpoints',
      finite_p='(1 + count(abs(null)>=abs(observed)))/(B+1)',
      effect_size='(observed-null_mean)/sample_SD(null)',
      numerical_policy='if either norm exactly0: undefined; no epsilon denominator; flag RMS<=10 conservative float32 per-channel ULP_RMS, but report absolute scales'),
    exploratory_memory_regions=['seed','local_background'],memory_times=[1,2,6,16,32,48],
    secondary_direction_stats=['organism field cosine','mean cell16D cosine per organism','pair difference-field cosine','mean cell16D pair-difference cosine'],
    pair_uncertainty='leave-one-organism-out jackknife of pair mean; not496 independent units',
    bootstrap=dict(endpoint='primary F48 only',replicates=1000,seed=280029,unit='paired whole organisms; recenter positions within each resample',interval=[2.5,97.5]),
    residual_PCA=dict(regions=['F','local_background'],time=48,main='all32 descriptive, position-wise center first, equal cells, population covariance',
      sign='largest absolute loading positive',near_degenerate_gap='1e-6 times largest eigenvalue',
      original_split_check='extra exploratory basis fitted to position-centered IDs0..23, applied without refit to IDs24..31 using fit means; not external validation'),
    fixed_example_ids=[0,1,2,3],fixed_pair=[0,1],pair_times=[0,2,6,16,32,48],
    input_exception_policy='audit exact full F at48; retain full cohort for development, analyze finished-F statistics only exact cases and explicitly report exceptions',
    no_new_NCA_rollouts=True,no_interventions=True,no_neural_probe=True,max_figures=4,stop_after_report=True))
if __name__=='__main__':
  main()
