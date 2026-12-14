# Task 36 — Spatial Structure of Morphogenetic Eigenmodes

## Objective

Final exploratory reverse-engineering task before paper planning. Determine whether the mature F fixed point supports spatially localized slow relaxation modes distinct from the homogeneous background. Characterize their spatial extent, internal structure, readout coupling and linear dynamical interpretation. No retraining, architecture changes, basin exploration or automatic follow-up tasks.

## 1. Provenance and resources

Use unchanged Task20 F-R1, SteerableNCA('B'), update 2500, checkpoint SHA-256 `09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`. Use the Task35 W and F0 roots and verified Jacobians, fixed theta=0, 24×24 torus, 16 components per cell, 9216 dynamical dimensions. Read Task35 README, ERGEBNISSE.md, manifests and actual array keys before implementation. Preserve all previous files. Create `36_Spatial_Structure_of_Morphogenetic_Eigenmodes` with plan, code, results and verification. Python indentation: two spaces.

Use float64/complex128. Reuse saved eigenvectors if present and validated; otherwise recompute sparse leading eigenpairs with Arnoldi. Do not repeat the expensive dense full-spectrum calculation unless indispensable (it should not be necessary). Before computing, check actual filesystem mount, free space and inode availability; write large arrays/temporary archives to the data partition, not system partition, using the established private data path and symlinks where appropriate. Estimate peak storage, maintain a safety reserve, stop cleanly if insufficient. Avoid dense trajectory archives. Record environment and resource use. Freeze plan and tolerances before new tests.

## 2. Eigenpair selection and verification

Recover all 11 F eigenvalues with |lambda|>=0.98 (as found in Task35), and as a secondary set all reliably recovered eigenvalues above the W spectral radius 0.9552511607, if covered by the existing leading Arnoldi spectrum. Explicitly report whether the secondary set is complete; use the Task35 dense eigenvalue list to count expected members. Do not silently claim full coverage. Match to the dense reference spectrum, verify normalized eigenpair residuals (target <=1e-9), and handle complex conjugates as a single real two-dimensional invariant subspace for interpretation while retaining algebraic counts. Treat near-degenerate clusters using subspace diagnostics rather than arbitrary individual eigenvectors if necessary. Normalize right eigenvectors to global complex L2=1; choose reproducible phase (largest magnitude component real positive), with deterministic tie-breaking. Record eigenvalues, modulus, phase, decay time -1/log|lambda|, period 2pi/|arg lambda| when nonzero, and residual. No oscillation for positive real modes; negative real modes alternate sign.

## 3. Spatial maps and localization

For each selected right eigenvector v, reshape to 24×24×16 using Task35 indexing. Define cell energy e_i = sum_a |v_ia|², with sum_i e_i=1, amplitude sqrt(e_i). For complex modes this is a phase-invariant envelope, not an instantaneous real perturbation; optionally show two real quadratures and a small phase montage. For near-degenerate clusters additionally use an orthonormal basis of the corresponding invariant subspace and its normalized projector diagonal per cell (label as subspace map).

Generate consistently oriented seed-centered maps with F outline and seed indicated, fixed coordinate convention (u right, v up). Provide per-mode normalized color scales and comparable global scales, plus log maps with explicit floor. Use fixed target F mask, not a thresholded mode. Quantify:

- Energy fractions on 20 black cells, 39 immediately adjacent white cells, and remaining white cells; cumulative fractions within periodic Manhattan distances d=0,1,2,3,4,6,8 from the nearest black target cell. Use region-size baseline fractions (uniform mode) and enrichment ratios.
- Inverse participation ratio IPR=sum_i e_i² and effective participating cell count N_eff=1/IPR (range 1…576); optionally normalized participation N_eff/576. Report energy-weighted mean distance and distance containing 50%, 90%, 95% of energy. Show shell mean energy per cell separately from total shell energy.
- Compare localization with the stationary deviation F−W from Task34 (normalize its cell energies in the same way). Report descriptive spatial correlations and overlap, not causal implications.
- For W compare the dominant uniform Fourier mode and slowest nonuniform Fourier mode using complex envelopes; their per-cell energy is uniform. Do not mistake a standing-wave quadrature for spatial localization. A finite 24×24 torus cannot establish an infinite-system bound state or asymptotic decay law.

Provide a montage of all 11 slow modes (conjugate pair envelopes may share a panel with explicit labels), plus detailed panels for the three slowest distinct real modes/pairs. Include full eigenvalue spectrum from Task35 with selected modes marked, and a summary plot of N_eff and region fractions versus |lambda|. If a mode is extended or displaced from F, explicitly report this rather than forcing a localization narrative.

## 4. Internal structure and readout coupling

Use original linear readout w and unit vector u=w/||w||. At each cell compute r_i=u^T v_i (complex allowed), orthogonal vector q_i=v_i−u r_i. Verify sum |r_i|² + sum ||q_i||² =1. Plot maps of |r_i| and ||q_i||, with signed real readout map for real modes and phase/quadrature maps for complex modes. Report total readout-parallel energy fraction, orthogonal fraction, and logit perturbation w^T v_i. A nonzero logit change need not flip any binary pixel; compare to original local margins only as a linear sensitivity diagnostic, not a nonlinear failure threshold.

Compute per-channel energy fractions, and optionally dominant internal directions from the 16×16 Hermitian covariance sum_i v_i v_i^H (report eigenvalues and effective rank). For selected real modes inspect whether the local vectors are aligned or heterogeneous across black/adjacent/remote cells. No biological identity assigned to channels. For complex modes use phase-invariant measures or explicitly defined quadratures.

## 5. Minimal dynamical demonstration

Task35 already established local linear predictions and return to the same root. Do not repeat the full test battery. For up to three slowest distinct real modes/conjugate pairs, reuse Task35 trajectories if they match the chosen modes; otherwise initialize F0 plus a small perturbation in the corresponding real direction, normalized to global component RMS=1 before scaling. Use amplitudes 1e-7 and 1e-5 (or lower if needed for an unambiguous linear regime); for complex pairs use a real quadrature and propagate the full real two-dimensional dynamics. Compare actual perturbation to J^t deltaH0 and a paired unperturbed root trajectory for 512 updates, excluding numerical-floor dominated data from relative errors. Save only metrics and a few selected spatial snapshots. Plot decay, and if a complex mode is selected show oscillation/phase evolution. Record ReLU switches and exact mask changes. Do not infer that right eigenvectors are orthogonal or that independent modal amplitudes can be recovered by simple dot products; if projecting amplitudes use a validated dual basis or invariant-subspace fit. No functional necessity, memory capacity or regeneration claims from these local tests.

## 6. Deliverables and decision criteria

Produce `ERGEBNISSE.md` (German), `README.md`, `plan.json`, `summary.json`, `modes.tsv`, `spatial_profiles.tsv`, compact eigenvector/map arrays and figures with paper-quality labels, plus `verification.json` and manifest hashes. Include a concise paper-ready results paragraph in English with measured quantities and limitations. Report all tested modes, not only visually attractive ones. Explicitly distinguish observation, inference, speculation (`epistemic_status`).

Primary conclusion: quantify whether slow modes are spatially concentrated on or near the F relative to uniform spatial energy and whether their participation counts are small relative to 576. Secondary conclusion: whether their energy is mainly hidden or readout-parallel. If localization varies between modes, describe that heterogeneity. Eigenvalues above the homogeneous spectral radius establish slower linear relaxation on this finite grid, not by themselves localization, biological function, criticality, or a universal mechanism. Compare with Task34 stationary localization and Task35 complete spectra without conflating fixed-point differences and eigenvectors.

Independent audit: verify source hashes, root and eigenpair residuals, counts against dense spectrum, conjugate handling, normalization, projection identities, periodic distances and region counts, recomputed IPR and selected summary metrics, trajectory controls if run, complete deliverables and unchanged earlier tasks. Visually inspect figures. Document technical failures and recoveries. Stop after Task36; no automatic Task37. The next phase is paper conception, not further open-ended exploration.
