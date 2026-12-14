# Task38 — reproduction and data schema

Result and limitations: ERGEBNISSE.md. All prior tasks and MG1 LATEX files are unchanged. Server data path `/data/claus/private/SymmetricMorpho/38_Seedless_Morphogenesis_and_Attractor_Discovery`, project alias directory symlink. Python `/home/claus/projects/.venv-task35/bin/python`; environment.json records dependencies and benchmark. Screening GPU physical1 (CUDA_VISIBLE_DEVICES=1 ->cuda0), float32, deterministic original model; CPU confirmations two threads,float64.

Reproduce only in a NEW task output directory, never overwrite a completed experiment:
```
python prepare.py
python -u screen.py > screen.log 2>&1
python catalog.py > catalog.log
python -u confirm.py > confirm.log 2>&1
python refine_labels.py
python analyze.py
python figures.py
python verify.py > verification.log
python report.py
python verify.py --final > verification.log
python report.py
python manifest.py
python manifest.py --check
```
Use CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 and persistent tmux. Start guards bind frozen scientific plan/code. `screen.py --resume` and `confirm.py --resume` are explicit checkpoint continuations. Current restart checkpoint per unfinished batch is stored on data mount, removed after complete result archiving. Completed batches remain restart-safe. The finished task needs no continuation.

`runs_plan.json`: all1120 IDs, family,sigma,replicate,seed,pair key and condition. `plan.json` freezes parameters/thresholds/ordering, sources, cap and selection. `starts.npz/h`: (1120,24,24,16) actual float32 initial numbers used by screen and promoted exactly by confirmations. No location or marker array, no rejection; clipping only named controls. `initial_statistics.json`: actual per-run moments, extrema, outside-range fractions, channel/spatial correlations.

`screen/bNN.npz`: ids(N), final(N,24,24,16), horizon(N), times(15). metrics(15,N,6): black_count, outgoing step_RMS, W_RMS, mask_changes, outgoing step_inf, W_inf. packed_masks(15,N,72), bitorder big ->24x24. Times beyond actual horizon have NaN metrics/zero mask padding and MUST NOT be read as observations. tail_metrics(32,N,6) and tail_masks(32,N,72) are every update at the individual's final32 times. A batch may contain different actual horizons1024/4096. No full trajectory archive. Original fields evolve in absolute coordinates.

`confirmations.npz`: ids(48), times(15), initial/final(48,24,24,16), states(15,48,24,24,16), metrics(15,48,6), packed_masks(15,48,72); every listed time is observed, final10000. tail_states(32,48,24,24,16), tail_metrics, tail_masks retain final32 exact states/diagnostics. All fieldsfloat64. Outputs are independent original CPU replays, no noise during evolution. `runs_confirmed.json` classification at10000; `confirmed_catalog.json` adds microscopic groups and Task37 comparisons. Precision in runs_analysis.json compares masks/RMS at SAME screen horizon; final-vs-screen and float64 continuation changes are separate fields. Category comparison across horizons is explicitly confounded by duration.

Canonical mask: smallest72-byte packed representation over all576 shifts, no rotations/reflections. `morphology_catalog.json/.tsv` includes all109 screen mask classes, frequencies, prototype conditions, microscopic representatives, confirmation and Task37 coverage. Microgroups use minimum toroidal RMS fromFFT correlation followed by direct differences: screen1e-4, confirmation1e-8; groups are not stability claims. Exact F matching uses all576 full target masks and original translated roots. F-like descriptors retain overlap,precision,recall,contained template placements and exact union/extra/overlap diagnostics. `shape_label_revision.json` preserves descriptive-label clarification; no trajectories or exact-success thresholds changed.

`figure_data.npz` plus figure_selection.json, conditions.json, runs_analysis.json and morphology_catalog.json form the self-contained restyling subset. Contains original W/F0/target, all canonical masks, eight main atlas masks, selected initial/time fields/logits, raw joint MDS fields, full distance matrix,two embeddings,PCA3 and separate reference masks. All main figures can be revised with figures.py without checkpoint access or rerunning dynamics. Atlas is screenfloat32 and canonical-aligned; storyboards/MDS use actual confirmedfloat64 replays in absolute coordinates. Main storyboard uses shared0,4,16,64,256,1024,10000. All endpoint states are observed, never extrapolated. MDS uses unaligned component-RMS distances; both seeds/stresses and max500 iterations disclosed. PCA3 compares the same fields because2D stress is poor.

paper_figures contains two180mm layouts inPDF/SVG/360dpi PNG, four full atlas pages, separate reference atlas, joint MDS/Shepard and PCA3 supplement, English captions and provenance. Wilson intervals are per independentcondition; primarysigma bootstrap is paired. Screening and purposive confirmations never share an interchangeable frequency denominator. No claimed unbiased basin volume.

verification.json: independent seed/ensemble,source/root,translation/mask,precision and figure audit. Source array keys in source_array_keys.json; resources and timing in environment.json/resource_audit.json; visual QA and final manifest accompany delivery. Keep all technical events/labels and report incomplete confirmations honestly. Stop after Task38; noTask39, no training/spectra/basin or perturbation campaign.
