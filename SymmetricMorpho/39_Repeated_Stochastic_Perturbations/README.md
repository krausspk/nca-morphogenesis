# Task39 archive

Read ERGEBNISSE.md, summary.json and paper_figures/captions.md first. No training or manuscript changes.

## Reproduce / restyle

Use the original project siblings Task20 and Task35 for checkpoint/reference roots. Environment is recorded in environment.json. On the server: /home/claus/projects/.venv-task35/bin/python. Set OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1.

Preparation is immutable and must not be rerun over this archive. primary.py --resume validates the frozen plan and completed hashes and skips completed groups. Analyze existing outputs with analyze.py; replay_fit.py and replay_project.py intentionally refuse to overwrite their completed artifacts. Regeneration requires a separate work copy with existing derived markers removed deliberately. figures.py restyles only existing compact measured data. verify.py audits independent NumPy dynamics/readout and all data linkage. report.py rebuilds reports. manifest.py --check verifies the delivered archive.

## Data schema

- batches/bNNN.npz: ids; float64 floats[state,local_run,6] with named columns; int16 integers[state,local_run,3]; horizons; final fields; sparse events. Padding beyond each run's actual horizon is NaN/-1 and must be ignored. State time is the array index.
- Float columns: dF, infF, dW, infW, outgoing step_RMS, outgoing step_inf. Integer columns: D, FP, FN. Event columns: local_run,t,site,pulse_norm,dF_plus,D_plus,site_logit_pre,site_logit_plus.
- pulse_schedules.npz: uniforms[rep,t], sites[rep,t], gaussian[rep,t,channel]. Actual pulse vector equals run sigma × gaussian[rep,t]; event iff uniforms<P. Flattened site=row×24+col. No pulse t>=4096.
- runs.json / runs.tsv: run-level summaries. Recovery times relative to4096. episodes.json includes boundary censoring. conditions.json has n=16 denominators, paired bootstrap and Wilson intervals. Primary fixed and extended outcomes are separate.
- selected/ID_fields.npz: h, time, kind, fit_flags, snapshot_indices. kind is ordinary or pulse_plus, never an interpolated state.
- selected/ID_projection.npz: common global/local PCA coordinates for every ordinary state; packed binary masks (np.unpackbits gives576 pixels, reshape24×24); pulse table and original scalar histories.
- pca_fit.npz: actual fit fields, sample weights, run membership, means, global/local bases and explained fractions, F0/W references and truthful projected coordinates. Figure display subtracts projected F0 after a standard weighted mean-centered fit.
- selection.json, replay_selection.json, figure_linkage.json: deterministic criteria, alternatives, chosen snapshot times and exact input SHA256 values.
- PRIMARY_STARTED.json, IO_CACHE_RECOVERY.json, primary_initial_io.py/log: unchanged scientific code through documented schedule-cache correction.

Only task39 outputs were created. No automatic Task40.
