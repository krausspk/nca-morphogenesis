# Task37 — reproduction and file axes

Read `ERGEBNISSE.md` for the result and limitations. No manuscript files were edited. Server data directory: `/data/claus/private/SymmetricMorpho/37_Morphogenetic_Basin_Boundary`; project alias is a directory symlink. Environment: `/home/claus/projects/.venv-task35/bin/python`. Deterministic original Torch float64, two CPU threads. No GPU allocation needed; GPU/RAM/mount preflight recorded in `environment.json`.

Execution, in a NEW directory with the unchanged inputs (never overwrite completed experiments):
```
python prepare.py
python -u experiment.py > experiment.log 2>&1
python -u pair.py > pair.log 2>&1
python refine_storyboard.py  # presentation-only event snapshots; original dataset retained
python figures.py
python verify.py > verification.log
python report.py
python verify.py --final > verification.log
python report.py
python manifest.py
python manifest.py --check
```
Use OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 and persistent tmux sessions. `STARTED.json` freezes scientific code and plan hashes. Files in previous tasks are read-only dependencies.

`trajectories/ID.npz`: alpha scalar; initial/final(24,24,16); metrics(T+1,12), columns stored; packed_masks(T+1,72), unpackbits big order ->(T+1,24,24). tail_states(32,24,24,16) only for non-W/F0 outcomes, otherwise empty. Each record has its own actual horizon, no padding. Step metrics at t are the outgoing original G(H_t)−H_t, including final t. Thus final stationarity is explicitly checked. JSON per trajectory contains return sensitivity, final diagnostics and persistent-mask times. Persistent mask means correct through the observed horizon, not a guarantee for all future time.

`figure_data.npz` is a SELF-CONTAINED styling dataset: W,F0,target,exact selected initial/final arrays,alphas, metrics(T+1,2,12), packed_masks(T+1,2,72), snapshot_times(K), snapshot_h(K,2,24,24,16), snapshot_logits(K,2,24,24), pair_rms(T+1), initial_logit_difference(24,24), all sampled scan_alphas/outcomes/horizons. Figure generation requires no dynamics/checkpoint. Index j matches pair_complete.json; colors follow actual outcome. Original coordinates row,col,channel; u=col,v=−row; figure masks rolled by(12,12) only for display.

`robustness_attempt_NN.npz`: exact starts; original and independent NumPy scalar/mask traces; checkpoint states and times. No dense full-grid trajectory archive. All attempts retained, including any failed comparison. `selection.json` retains primary bracket separately and documents fallback if no adjacent W/F0 pair. `refinements.json` stores every bracket history. `stationary_candidates.tsv` includes every non-W/F0 result, with no stability claim.

`paper_figures/`: two distinct 180mm layouts, vector PDF/SVG, 360dpi PNG, English captions, array/code provenance; an informative supplemental montage shows every coarse intermediate result. `figures.py` can restyle from figure_data.npz alone for main figures; supplementary montage additionally reads coarse final masks. No interpolated/artificial potential landscape. `verification.json` is an independent audit. `manifest.sha256` covers every deliverable except itself and Python caches.

Resource and technical events: environment.json, summary.json, technical_events.json. Entire directory is copied into Dropbox and hashes checked on both copies. Stop after Task37.
