# Task40 — completed scope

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
