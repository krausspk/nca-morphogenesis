# Task 34 — Localized Morphogenetic Excitations and Background Competence

## 1. Scientific objectives

Investigate whether the mature F can be interpreted as a spatially localized stationary excitation of the homogeneous seedless background, and whether the relaxed background remains competent to generate the F upon a delayed local seed intervention.

Use the unchanged Task 20 F-R1 model (`20_Frozen_Robustness_From_Scratch/runs/R1/best.pt`, update 2500, SHA-256 `09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`). Use the existing 24×24 periodic lattice, homogeneous orientation 0°, original update semantics and readout. No retraining or parameter changes. Create `34_Localized_Excitations_and_Background_Competence`. Inspect Task 33 code, data and verification before implementing. Reuse existing results where possible; document provenance and any discrepancies.

## 2. Experiment A — Homogeneous background reference

Reuse all 64 paired Task 33 runs at t=10,000, or reconstruct them exactly if necessary. Define h* as the ensemble and spatial mean of the seedless terminal states. Also retain each paired seedless field as a reference to avoid conflating numerical differences with seed effects.

Report all 16 components of h*, its norm, readout logit, spatial and between-run dispersion, and one-step residual. In float64, refine a homogeneous root of the uniform update map initialized at h*. Report convergence, residual and displacement; if refinement fails, retain the numerical reference and explicitly label it. Do not infer global stability or uniqueness from these tests. Compare float32 stagnation with float64 residuals.

## 3. Experiment B — Spatial localization of the mature F

For every cell and each paired run at t=10,000, calculate delta_h_i = h_i^SEED - h_i^NO_SEED and D_i = ||delta_h_i||_2. Repeat with the common homogeneous reference h*. Analyze signed readout difference and the norm of the readout-orthogonal component separately (normalize the readout vector before projection). Use the full 16D field, not just the binary mask.

### Spatial measures

- Primary distance: minimum toroidal Manhattan distance from each cell to any of the 20 black target F cells. Distance zero includes the F cells themselves. Use the fixed target mask, not a thresholded perturbation field.
- Secondary distances: minimum periodic Euclidean distance to the target F and toroidal Manhattan distance from the original seed. Clearly distinguish these distances.
- Plot seed-aligned 24×24 maps of D, log10(D) with documented floor, signed readout difference, and readout-orthogonal norm. Overlay the F outline and mark the original seed. Report ensemble mean and between-run variability.
- Plot D versus distance, with shell sample counts, individual-cell scatter or quantiles, median and mean per shell, and uncertainty across independent runs. Cells within one run are not independent replicates. Use run-level bootstrap confidence intervals if informative; do not treat tiny numerical variation as independent physical variability.
- Quantify directional anisotropy using seed-aligned spatial maps and directional profiles, explicitly documenting geometry and periodic wraparound. Avoid implying radial symmetry from shell averages.
- Report fractions of total sum_i D_i^2 contained within successive distances from the F, and fractions of white cells above thresholds 10^-1, 10^-2, 10^-3 and 10^-6. Distinguish white cells adjacent to the F from remote white cells.

### Decay models

Test whether the shell-median D at positive distance is compatible with exponential decay A exp(-d/xi). Report xi in lattice spacings, fit range, residuals, goodness of fit and run-level variability. Exclude d=0 and values at or below a precision floor estimated from seedless controls; disclose all excluded shells. Compare against a power law A(1+d)^(-p) and exponential plus nonnegative offset on identical data and a consistent error scale. Report fit sensitivity to near-field exclusion, metric, mean versus median, and floor; do not force a decay length if there is no convincing decay regime. Require at least five usable distinct distances for a quantitative fit and acknowledge the limited spatial range and overlapping periodic tails on a 24×24 torus. Compare descriptive fit errors and parameter uncertainty rather than overinterpreting model selection from few correlated shells.

Repeat key maps/profiles for at least eight predetermined paired initializations in float64, preferably evolved to t=10,000 from identical initial arrays; document precision-dependent differences. If computational cost prevents this, use a documented subset and distinguish restarted late-state relaxation from full reconstruction. Analyze whether the mature excitation is stationary using one-step residuals and late checkpoints. This is not a proof of a localized attractor.

## 4. Experiment C — Delayed seeding of relaxed tissue

### Primary question

Can the standard seed trigger correct F formation in an already relaxed seedless tissue?

For each of 64 independent initial backgrounds (prefer Task 33 initial arrays), branch from an unseeded trajectory at ages T = 0, 1, 4, 16, 32, 64, 128, 256, 512, 10000. Use the same seed position and homogeneous orientation in each paired branch. At the intervention time, add +2 to each of the first four channels of the seed cell, exactly as in Task 33. Do not clip the state unless the original initialization/update explicitly requires it; document any out-of-training-range values. All other states remain unchanged. Define tau=0 immediately after intervention. The intervention is a single pulse, not a persistent input.

Controls:
- Standard seeding at T=0, reproducing Task 33.
- Matched unseeded continuation at every age (may be obtained from a shared unseeded trajectory).
- At T=512 and 10000, a second intervention replacing all 16 seed-cell components with the corresponding original seeded t=0 state, rather than adding the marker to the mature cell. This separates failure of the additive marker from failure of the mature tissue to respond to a more original-like organizer state. Neither manipulation should be claimed biologically equivalent.
- At the refined homogeneous float64 root (if available), test both seed protocols. Also test the exactly uniform empirical h* in both precisions. Use the same initial seed-cell vectors for paired comparisons; identical uniform additive trials are deterministic duplicates, not independent replicates.

Run every intervention for tau=1024, checking the entire 576-cell binary mask at every step, including all white cells and the original seed position. Extend all successful T=512 and 10000 branches and homogeneous-root successes to tau=10000 to verify longer persistence. If no success at late ages, extend a predetermined representative subset (first eight runs per late age and intervention type) to tau=10000 to check for delayed formation. Record actual horizons. Repeat core late-age protocols in float64 on at least eight predetermined initializations to assess numerical robustness.

### Outcomes

- Exact F success fraction by age and intervention; first correct mask, confirmation after 16 consecutive correct masks, uninterrupted persistence after confirmation, and final correctness. Non-forming runs are censored for formation times, not assigned a fictitious formation time.
- Hamming error, false-positive and false-negative counts, minimum correct readout margin, first black cell and its time, and representative mask trajectories.
- Relative to paired unseeded continuation, measure the spread of the seed-induced internal perturbation: early D maps at tau=1,2,4,8,16,32,64,128, and total squared perturbation norm over time. Compare early response with ordinary seeding, particularly whether a late seed decays locally, propagates without correct patterning, or generates a normal F.
- For successful late-seeded F, compare full mature 16D fields with the paired ordinary F endpoint using RMS component distance, cellwise norms and readout margins. Separate phenotypic equality from microscopic equality. Compare at matched post-seeding ages and assess residuals; do not infer distinct attractors solely from finite-time discrepancies.
- Report success fractions with uncertainty across independent initializations; use paired comparisons where meaningful. Clearly distinguish exact homogeneous controls from independent noisy trials.

## 5. Conditional follow-up — only if standard delayed seeding fails

For T=10000, perform a small exploratory dose-response test with additive marker amplitudes a = 0.5, 1, 2, 3, 4 per first-four channel on the first eight preselected backgrounds, for tau=1024. Include the standard a=2 result. Document state ranges and avoid interpreting very large off-distribution perturbations as ordinary biological signals. If both standard and replacement protocols fail, additionally test the late background with independent zero-mean Gaussian perturbations of sigma=0.01 and 0.05 added to all 16 channels immediately before the standard seed pulse; include matched no-seed noise controls. Use the same eight backgrounds and paired noise arrays, fixed reproducible RNG seeds. This tests whether weak renewed background fluctuations facilitate formation, not whether the tissue is universally incompetent. No training or large parameter sweep.

## 6. Interpretation and epistemic discipline

Distinguish:
- spatially decaying stationary perturbation versus a mathematically established localized solution;
- a numerically homogeneous background versus a globally unique stable fixed point;
- seed-induced formation in a relaxed background versus dependence on the original transient;
- failure of a particular seed protocol versus absolute loss of tissue competence;
- differences in microscopic endpoints versus distinct attractors.

If delayed seeding succeeds, the initially active relaxation transient is not necessary under the successful protocol. If it fails, this may reflect a different response regime of the relaxed tissue or incompatibility of the seed encoding with mature states. Do not claim an aging mechanism, critical transition, or phase transition without additional evidence. Seed removal after formation is not part of this task.

## 7. Deliverables and verification

Produce `README.md`, German `ERGEBNISSE.md`, `summary.json`, `verification.json`, machine-readable per-run and per-cell results (TSV/NPZ or equivalent), and figures with labeled axes and units (lattice spacings / update steps). Include reproducible scripts, configurations, random seeds, model hash, source provenance, precision, execution commands, and explicit completed/skipped conditions. Save representative 16D fields and masks for later reverse engineering, with sufficient precision to reproduce analysis. Avoid storing unnecessary dense trajectories for every branch.

Audit: reference model hash unchanged; expected shapes and 20 black target cells; exact T=0 replication or documented differences; correct periodic distances and seed-relative coordinates; matched interventions differ only as specified; zero intervention matches unseeded continuation; all full-mask checks and denominators correct; verify D projection decomposition; record nonfinite values and any execution failures. Do not overwrite earlier tasks. Python indentation: two spaces.

In ERGEBNISSE.md answer explicitly:
1. How close are remote white cells to the seedless background fixed point?
2. Does the spatial profile support a finite decay length, and with what limitations?
3. Can the standard seed form the F from the relaxed or exactly homogeneous background?
4. If not, do replacement, amplitude or renewed-noise controls restore formation?
5. Are the mature fields from ordinary and delayed seeding microscopically indistinguishable within numerical precision?

Separate observations, inferences, uncertainty and speculation. Mark any incomplete work rather than fabricating results.
