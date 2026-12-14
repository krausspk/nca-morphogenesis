"""Task40 provenance, figure captions, reproduction guide, and integrity manifest."""
import ast
import json
import platform
from common import *

def main():
  v=json.loads((ROOT/'verification.json').read_text())
  assert v['status']=='passed' and v['screen_trials']==9216 and v['causal']['arms']==40
  assert all(json.loads((ROOT/(s+'_status.json')).read_text())['status']=='complete' for s in ['spectral','natural','linear_maps','screen','causal','small_signal'])
  scripts={p.name:sha(p) for p in ROOT.glob('*.py')}
  for p in ROOT.glob('*.py'):
    ast.parse(p.read_text(encoding='utf-8-sig'),filename=p.name)
  write('provenance.json',dict(task=40,plan_sha256=sha(ROOT/'plan.json'),sources=PLAN['sources'],previous_manifests=PLAN['previous_manifests'],scripts=scripts,experiment_host='research-gpu',experiment_python='/home/claus/projects/.venv-task35/bin/python',experiment_precision='float64',physical_GPU=1,experiment_root='/data/claus/private/SymmetricMorpho/'+ROOT.name,local_root=str(ROOT),postprocessing_host=platform.node(),postprocessing_versions=dict(numpy=np.__version__,torch=torch.__version__),old_sources_and_manuscript='unchanged',experimental_repeats=0,bookkeeping='natural_units.csv includes repeated identical archive evaluations; canonical natural_unit_contributions.csv deduplicates t/organism/unit; below-floor relative archive metrics are blanked in archive_metrics_resolvable.csv',extensions='screen_extensions.* describe the window1024..4096, not a second full0..4096 screen',verification_scope=v['scope']))
  (ROOT/'README.md').write_text('''# Task40 — completed scope

Start with ERGEBNISSE.md (German) and results.json. RESULTS_EN.txt is a paper-ready paragraph. The original task is Task40.md. No manuscript assets were changed.

## Contents and units

- plan.json: frozen scientific plan, seeds, tolerances, outcome-independent runtime selection.
- projector_audit.json, left_eigenpairs.npz, projectors.npz: matched left/right invariant subspaces and low-rank oblique factors P=Q D. No dense P; no new dense eigendecomposition.
- natural_series.npz: all scalar histories, t=0..1024, eight original seeded runs; natural_selected_states.npz holds predetermined sparse states only. Original checkpoints at9999/10000 were evaluated separately, without extending replay.
- natural_unit_contributions.csv: canonical unique t/run/unit contributions. Raw natural_units.csv retains identical repeated archive evaluations; these are not additional replicates. archive_metrics_resolvable.csv blanks roundoff-dominated ratios.
- linear_maps.npz, small_signal.csv: all576-site susceptibility maps and fixed small-signal checks. Continuous logit sensitivity is distinct from binary damage.
- screen_trials.csv: all9216 trials, ordered site/amplitude/direction; cell RMS amplitudes1,2; eight common directions. Global pulse RMS=a/24. No clipping.
- screen_batches/: full1025-time-point binary masks (big-endian np.packbits,576 cells) and scalar metrics (RMS, maximum component, minimum target-signed logit, slow-component RMS). Rows/columns are zero-based, flat site=24*row+column; organizer(0,0), u=column wrapped to[-12,11], v=minus wrapped row.
- screen_extensions.*: six fixed unresolved-stratum continuations over1024..4096; initial quantities and integrals refer to this continuation window. Original1024 denominators are unchanged. All six returned microscopically; none had visible damage. Four phenotype-censored primary trials remain unextended.
- causal_trials.npz: four matched states (two source trials, early/late),40 arms,2049 recorded time points, initial/final states, packed masks and scalar histories. Times are relative to intervention. causal_effects.csv preserves each case and censoring; missing time differences are not zero.
- figures/: editable figures.py plus supplemental_figures.py produce vector PDF/SVG and PNG300dpi. FIGURE_CAPTIONS.md explains samples, scales and censoring.
- verification.json, provenance.json, runtime_resource_report.json, manifest.sha256: independent audits, immutable source hashes, execution scope and integrity.

Recovery entry is one update after the last incorrect mask within the observed horizon; it is not an infinite-time guarantee. Microscopic return is first confirmation after32 consecutive updates with RMS<=1e-10 AND maximum component<=1e-8. No damage is a separate outcome, never regeneration. Integrated Hamming is a discrete sum including the initial observation. Final nonreturn is censored, not proven basin escape. Spatial correlations are descriptive and have no independent-cell p-values.

## Reproduction without repeating experiments

From the project environment, run analyze.py, figures.py, supplemental_figures.py, verify.py, report.py, finalize.py in that order. Only these derived-data scripts may be repeated. Source paths resolve against the parent project; the original model checkpoint and Tasks34–36 are required. model.py is the unchanged original local copy. Experiment environment was Python at /home/claus/projects/.venv-task35/bin/python, Torch2.5.1+cu118, NumPy2.5.4, SciPy1.16.3. Keep2 CPU/BLAS threads; original experiments used physical GPU1 and float64. The runtime-only pilot records the batch choice128 and omitted0.1/0.5 amplitudes.

Every experimental stage has a completed status checkpoint. Do not automatically restart prepare.py, left_worker.py, stage_*.py, pilot.py or continue_stages.py. No further training, suppression experiment, follow-up task or paper edit is authorized by this completed package. If a transfer is incomplete, retrieve missing files and compare manifest hashes; do not rerun simulations.
''',encoding='utf-8')
  (ROOT/'FIGURE_CAPTIONS.md').write_text('''# Figure captions

All maps use the same organizer-relative coordinates and white F contour. Blank map entries indicate unavailable conditional quantities; zero is retained where observed. All figures are unsmoothed real-data plots,180mm wide, PDF/SVG vector and PNG300dpi.

**A_Natural_Excitation.** Eight natural seeded developmental trajectories. Lines are medians with10th–90th percentile envelopes across these eight runs; they are descriptive spreads, not confidence intervals. (a) Full-grid Hamming error and green formation window27–28. (b) Full residual, oblique P11 component and complement RMS; squared components are not additive energies. (c) Bounded orthogonal overlap for11/45 eigenvalues. (d) Full-vector nonlinear residual E,1% threshold and orange347–371 onset window. (e) Median full-vector prediction errors for full J (solid) and J P11 (dashed) from each specified start. (f) All eight individual contributions of nine primary real units at512; conjugate pairs are joint real units.

**A_Spatial_Residuals.** Actual, P11 and P45 per-cell squared residual norms at32,128,512, averaged over eight runs. Common logarithmic scale, without interpreting projected squared norms as fractions.

**B_Linear_Susceptibility.** Normalized right QR leverage, left leverage, oblique excitation susceptibility, and full continuous-readout susceptibility at0,8,32. Separate colorbars reflect distinct quantities; s=1 is also in the data archive. Small-signal checks are supplemental.

**B_Nonlinear_Screen.** All576 sites and eight identical random directions per amplitude1/2. Damage fraction, median recovery time conditional on damaged AND recovered trials, finite1024 microscopic nonreturn fraction, mean final slow-component RMS. At a=1 there are no damaged trials and the recovery panel is undefined. At a=2 the conditional recovery map covers four sites/five trials and excludes four censored trials; it is not a general recovery-time predictor.

**B_Descriptive_Associations.** Descriptive spatial Spearman correlations; no cellwise significance tests. Blank entries are undefined due to constant damage or absent conditional recovery. The a=2 recovery row uses four sites only and is selection-conditioned.

**C_All_Matched_Cases_01.** All ten arms of each of four states from two deterministically selected source trials1487/1866, early0 and late512. Left: first20 updates of the full-grid Hamming history (all subsequent masks remain correct through2048); right: RMS to original F0, dashed horizontal microscopic RMS threshold (the return definition additionally requires the maximum component and32 updates). Baseline and sham coincide exactly. Direct mask changes are zero in every arm; binary histories coincide within each case. Curves retain separate labeled controls, including two random, two per-cell-norm and two complementary directions.

**C_Paired_Effects.** Each point is a matched case/arm difference relative to that same case's baseline. Early/late states are paired, not independent replicates. Hamming sums include direct effects, here zero. Return-time differences are shown only if BOTH returns were observed; censoring remains explicit in causal_effects.csv, rather than being assigned the horizon.

**S_Projector_Audit.** Conditioning, independently tested commutation, signed oblique cross term and vector reconstruction identity. Cross terms are necessary because oblique squared components are not additive fractions.

**S_Task36_Envelope_Comparison.** Original Task36 per-unit QR envelopes, averaged equally over nine primary real units, compared with joint-subspace QR leverage and oblique excitation; these are distinct maps. Corresponding descriptive correlations are retained in results.json and screen_associations.csv.

**S_Primary_Units.** All eight natural run histories for each of nine real primary units, with the same original time samples, no extra replicates. **S_Siteclasses_Directions.** Per-amplitude, per-class direction-block summaries;20 black,39 adjacent white,517 other white sites. No independence-based error bars. **S_Small_Signal.** Fixed cells and directions at1e-5 cell RMS, actual-minus-J continuous-logit prediction error at0,1,8,32, separately from finite binary damage.
''',encoding='utf-8')
  files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.name!='manifest.sha256' and '__pycache__' not in p.parts)
  (ROOT/'manifest.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in files),encoding='utf-8')
  print(f'Finalized {len(files)} files; all stages completed and audited.')

if __name__=='__main__':
  main()
