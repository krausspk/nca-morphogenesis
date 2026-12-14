# Task 33 — Seedless Background Dynamics and Propagation of Seed Influence

## Scientific motivation

We want to understand what the trained F-NCA does **without any seed**, and how the introduction of one seed changes its subsequent dynamics. Previous tasks focused on successful formation and maintenance of the F. Here the primary object is the **causal difference** between two otherwise identical NCA trajectories (seed absent versus seed present).

Key questions:
1. Does an unseeded 24×24 field relax toward a homogeneous white state, develop spatial structure, remain dynamically active, or produce spontaneous black pixels?
2. How fast and in which directions does the seed's effect propagate through the 16D hidden state field?
3. When does the hidden influence become visible in the linear readout, and when does the resulting influence acquire the asymmetric F geometry?
4. Do the influence and background dynamics approach stationary states in the long run?

**Epistemic caution:** A finite-time decay, fixed-looking white background, or measured front is not by itself a mathematical attractor, spontaneous symmetry breaking, or a demonstration of information transfer in the Shannon sense.

## 1. Reference model — absolutely no retraining

Use the exact Task 20 F reference:
- `SteerableNCA('B')`, run R1, update 2500, `runs/R1/best.pt`.
- Model SHA-256 `09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`.
- 24×24 periodic square lattice, 16 hidden components per cell, four cardinal nearest neighbors, 64D perception including orientation-relative gradients, fixed orientation θ=0°, linear logit readout; all model weights and parameters unchanged.
- Follow original Task 20 initialization and update functions precisely. Initial 16D states = weak Gaussian background noise σ=0.05; in the seeded branch, add the standard +2 marker to the first four components at the designated seed cell. No seed marker in the seedless branch.
- No stochastic update masks; no hidden architectural modifications; no external imposed spatial signal.
- Reuse audited implementations from Tasks 20/31/32, retaining immutable source hashes and original target convention (20 black, 556 white; the seed cell itself is white in the eventual F).

## 2. Experimental design: matched paired branches

Use **64 independently initialized backgrounds**, with a prespecified reproducible random seed list, preferably distinct from prior analysis cohorts. For each realization:

1. Generate exactly one 24×24×16 background state `h0` using the original initial-state procedure, *before* introducing any seed marker.
2. Create two exact copies of this same `h0`:
   - `NO_SEED`: evolve without adding a marker anywhere.
   - `SEED`: add the original seed marker at one seed location and evolve with the same NCA.
3. Apply exactly the same frozen homogeneous orientation, update rule, numeric settings, and time index in both branches.
4. Make the seed location prespecified independently of outcomes. Optionally use the originally sampled Task 20 seed positions and then translate both branches into common seed-relative coordinates, verifying toroidal translation equivalence.
5. Record that the initial state difference is **only** the prescribed seed marker, and verify every other component is bit-identical at t=0.

No training, selection on outcomes, or replacement of failed runs. Treat the 64 paired realizations as the sample size; do not falsely treat individual cells or time points as independent replicates.

### Observation horizons

- Dense measurements of both branches for t=0..128, covering early propagation and formation; sample full internal fields at each step (compressed arrays) if feasible.
- Continue both branches to at least t=512 with intermediate time checkpoints (e.g., 160, 192, 256, 384, 512).
- Run the **unseeded** background branch to t=10,000 (or explicitly document a computationally justified shorter horizon); use logarithmically spaced snapshots beyond 512 to inspect late relaxation.
- Optional seeded long-time comparison at identical checkpoints if affordable; do not let the long-time arm crowd out dense early data.

Use float32 as original and conduct selected float64 reconstructions or independent numerical checks for tiny late residuals. Do not interpret sub-roundoff differences as physical processes. Preserve distinctions between component RMS, cellwise L2 norms, and readout-logit units.

## 3. Unseeded autonomous background dynamics

For each `NO_SEED` trajectory compute versus time:

- Spatial mean hidden vector `μ_a(t) = (1/576) Σ_i h_{i,a}(t)` for each of 16 components.
- Spatial component variance `V_h(t) = (1/(576·16)) Σ_{i,a} [h_{i,a}(t)-μ_a(t)]²`, with its per-channel decomposition; separate spatial homogenization from convergence of the mean.
- Mean and maximum **one-update** norm `||h_i(t+1)-h_i(t)||_2` (and whole-field RMS), plus whole-field drift from t=0 and successive late checkpoints.
- Counts of black cells (`logit>0`), minimum and distribution of correctly white logit margins, and any spontaneous black pixel events including their lifetimes/locations.
- Spatial covariance or nearest-neighbor hidden-state correlations as a descriptive structural measure; avoid claiming a correlation length if unavailable or poorly defined.
- Variation between realizations, including whether unseeded endpoints are identical, nearly identical, or different.

If the apparent endpoint is stationary, calculate one-step residuals in float64 and (only if justified) probe the local dynamics around candidate homogeneous fixed states. Do **not** state that an attractor or fixed point has been mathematically established solely from numerical plateaus.

Include representative **hidden-state maps and readout maps** at t=0, 1, 4, 8, 16, 32, 48, 128, 512, and a late unseeded checkpoint. For 16D fields, PCA summaries may be used for visualization but should not replace direct norm-based diagnostics. Avoid pooling PCA with seeded data in a way that would conflate background relaxation and seed response.

## 4. Causal seed-influence field

For each paired realization, cell i, time t:

`Δh_i(t) = h_i^SEED(t) − h_i^NO_SEED(t)`

`D_i(t) = ||Δh_i(t)||_2`  (total hidden effect)

`Δl_i(t) = w · Δh_i(t)` (change in linear logit; bias cancels)

Also record both actual logits and visible binary states, because a nonzero `Δl` need not cross the black/white threshold. Quantify:

- Maps of `D_i(t)`, signed `Δl_i(t)`, and `|Δl_i(t)|`, with consistent color limits for a fixed comparison subset.
- Number of cells with nontrivial hidden difference, number of cells with nontrivial logit difference, and number of **binary mismatches between paired branches**.
- Whole-field norms `Σ_i D_i²` or `sqrt(Σ_i D_i²)` (specify convention), versus time. Note this reflects both propagation and amplification and is not a conserved quantity.
- The fraction of seed-induced hidden difference orthogonal to the readout vector, preferably using `Δh_parallel = (w·Δh / ||w||²)w`; handle zero and numerical threshold cases explicitly.
- Optionally, a scalar alignment between `Δh` and the local reference `h^NO_SEED` for mechanistic context. Not essential.

Interpret `Δh` as a **finite causal intervention response** under paired initial conditions, not as an infinitesimal Green's function or transfer entropy.

## 5. Propagation, finite-speed causal cone, and anisotropy

The model couples only four cardinal nearest neighbors. For the seed at s=(r0,c0), define the **periodic Manhattan distance**:

`d_T(i,s) = min(|r_i-r0|,24-|r_i-r0|) + min(|c_i-c0|,24-|c_i-c0|)`.

The strict causal support from a single marker after t synchronous updates lies within `d_T <= t`. Verify that, outside this cone, `Δh` and `Δl` vanish to expected numerical precision (ideally exactly under deterministic matched arithmetic); explicitly report any exceptions and inspect implementation before interpreting them scientifically.

Create radial summaries with mean, median, and high quantile of `D_i(t)` across same-distance cells, as well as per-realization uncertainty, plotted as a heatmap `D(d,t)` (log-scaled only with well-defined floor). Pay attention that shell sizes vary and toroidal wraparound makes late-time radial interpretations ambiguous.

To estimate an **operational influence front**, prespecify several meaningful absolute and/or normalized thresholds (not a threshold selected after inspecting figures). For each cell/distance determine first threshold crossing and fraction of organisms with crossing. Distinguish:
- earliest causal arrival allowed by `d_T <= t`;
- first **measurable** effect above numeric precision;
- first **appreciable** effect above a substantive threshold;
- first visible binary change (may not occur at every cell).

Report effective arrival-time-versus-distance curves with their uncertainty and threshold dependence. Do not reduce the dynamics to a single front speed if spreading is nonmonotonic, multiwave, or only locally detectable.

**Anisotropy:** Compute directional summaries on the seed-relative lattice, for example along cardinal rays (+u, −u, +v, −v) and maps of the whole 2D field. Compare directional influence before the first visible activation (Task 24 found the first black pixel at seed-relative (0,+1), normally t≈2) and during later F development. Test whether asymmetry is already present in the earliest nonzero neighbor responses, versus emerging only later. Do not assume an initially isotropic field: the orientation-relative gradient operators may themselves impose a preferred direction.

Use the periodic domain for all calculations. To avoid confusion from torus folding, center illustrations at the seed and explicitly flag times and distances when opposite propagation pathways can meet. The nearest-neighbor causal cone statement still holds with periodic distance.

## 6. Comparisons and interpretation

Compare the seeded and unseeded outcomes at matched times, including:

- Does the seed create the F against a stable homogeneous background or reorganize an already active background?
- Does hidden influence propagate into cells that remain white in both branches?
- Does logit influence lag behind or accompany total 16D influence?
- How early does the influence depart from directional symmetry, and is this related to where the black target pixels later appear?
- Are hidden influence and visible activation spatially coincident or qualitatively different?
- Does the seed alter the *entire* tissue at late times, or are parts effectively unaffected?

Keep the distinction between the response to a seed **marker intervention**, the emergence of a specific F geometry, and the existence of an actual fixed point/attractor. Suggest a physical interpretation only where diagnostics support it.

## 7. Quality control and reproducibility

- Verify all 64 seed/background pairs and equal starting background noise; only the standard local marker differs at t=0.
- Confirm model checkpoint SHA, code provenance, orientations, toroidal indexing, seed-relative translation, all finite difference conventions and target-mask conventions.
- Use separate numeric tolerances for float32 and float64; verify exact/near-exact causal zero outside the light cone.
- Verify representative trajectories by independent rerun from archived seeds. Check equality of first few seeded steps with the original Task 20 implementation.
- Store time-indexed raw/summary arrays and scripts such that plots and tables reproduce without rerunning the whole experiment.
- Report missing data, incomplete runs, unexpected failures or numerical artifacts explicitly; do not exclude realizations retrospectively.
- Preserve original Tasks 20–32 and the original checkpoint unchanged.

## 8. Deliverables

Create the new folder:

`33_Seedless_Background_and_Seed_Propagation`

Include:
- `Task33.md` (this instruction), `ERGEBNISSE.md`, `README.md`, reproducible scripts/configuration/seeds, version/provenance and validation.
- Time plots for autonomous unseeded mean/variance/step residual/black counts and readout margins.
- Representative maps of unseeded internal dynamics and readout.
- Paired seed influence maps (`D`, signed `Δl`, binary mismatches) at selected early times.
- Radial `D(d,t)` plot, threshold-based arrival curves, and directional anisotropy comparison.
- Tables with cohort summaries, explicit units, and early/late state diagnostics.
- Clear `epistemic_status` labels separating **observation**, **inference**, and **speculation**.

Stop after completing Task 33. Do not automatically start further experiments or change the trained model.

## Main conceptual question

**What is the autonomous dynamical state of the NCA tissue without a seed, and by what spatiotemporal process does a single local seed perturbation organize a spatially extended, ultimately F-shaped state?**
