# Task41 — Dynamics of untrained cellular media

Read ERGEBNISSE.md for measured outcomes and scope, plan.json for the frozen protocol, and verification.json for independent checks. Figure S23 uses all 16 independent untrained weight initializations. The trained checkpoint and the archived initial R1 weights are each separate single-model references. No optimization, spectral analysis, PCA or basin mapping was performed.

## Data

weights/m00..m15.pt contain the 16 original-constructor initializations; m16 is trained F-R1 and m17 is the archived initial R1. models.json records seeds, kinds and hashes. initial_fields.npz retains four independent standardized float64 Gaussian fields and all four A–D starts. Fields and conditions are identical across models; only B receives the one-time +2 marker at (0,0) in channels 0..3.

raw/mNN.npz: metrics (4097,16,10), order condition A/B/C/D then field0..3; columns named in each archive. Every time0..4096 is recorded. pair_RMS (4097,4) compares B with A. snapshots (7,16,24,24,16) at0,4,16,64,256,1024,4096. tail_states (32,16,24,24,16) are actual t4065..4096; next_final is the single outgoing residual diagnostic G(H4096). first_exact_F and exact_F_samples use full fixed-coordinate masks. Endpoint pair distances use absolute coordinates; no translation minimization. figure_data.npz contains summary arrays and selected actual fields.

Spatial variance uses the per-channel spatial mean, then averages squared deviations across cells and channels. Neighbor correlations pool per-channel spatially centered covariances and divide by this variance; variance<=1e-24 is undefined. Neighbor MSEs remain defined. Model summary curves first average four fields, then show median and10–90% across16 weight seeds. These bands are empirical spread, not confidence intervals. The trained reference's four fields are plotted separately. R1-initial dotted curves show its field means. Own original readouts are illustrative only.

## Reproduction

Python indentation is two spaces. experiment.py --prepare constructs the original initializations and freezes plan.json. The original model.py is byte-identical to Task20. Run experiment.py only in a new directory with original inputs, never over the finished experiment. CUDA_VISIBLE_DEVICES=1 selects physical GPU1. Batched torch.func.vmap wraps the original step/logits and was checked against direct calls. There are no optimizer or gradient steps. Atomic checkpoints every256 updates support explicit --resume only; no automatic retry.

On Research-GPU, Python is /home/claus/projects/.venv-task35/bin/python; run directory is /data/claus/private/SymmetricMorpho/41_Dynamics_of_Untrained_Cellular_Media. The main run uses persistent tmux task41. analyze_verify.py audits and analyzes existing archives without new trajectories; its independent one-step computations are numerical checks. plot_figure.py restyles only verified arrays. report.py writes human-readable reports. manifest.sha256 excludes itself, temporary caches, and the large redundant restart checkpoint. No later task is started.
