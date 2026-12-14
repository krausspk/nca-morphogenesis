# Task 31 — Spontaneous Lifetime and Hidden Aging

## Scientific motivation

Investigate whether the apparently stable F-shaped organism is asymptotically stable or instead follows a long-lived transient ending in spontaneous phenotypic failure. A useful hypothesis is a riverbed-like dynamics: attraction transverse to a slowly drifting direction, with possible eventual loss of stability. This is a hypothesis, **not** an established mechanism.

## 1. Unchanged reference model

- Source: `20_Frozen_Robustness_From_Scratch`
- Architecture: `SteerableNCA('B')`, frozen local orientation angles
- Run `R1`, checkpoint `runs/R1/best.pt`, selected update 2500
- Expected SHA-256: `09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`
- 24 × 24 periodic grid, 16D hidden state per cell, standard single-cell seed, homogeneous 0° orientation, random background initialization as in the reference protocol.

Verify the hash, exact initialization semantics, model settings and F target against existing code and records. Do **not** retrain, change weights, change update equations, or alter existing Tasks 20–30.

## 2. Unperturbed lifetime experiment

Run an initial cohort of **64 independent random initializations**, with archived reproducible random seeds. No perturbations or interventions after initialization.

Before counting survival, verify successful F formation **including the white background**. Operationally, define successful formation as the first time the full visible target remains completely correct for **16 consecutive steps**; record the start and end of this confirmation period. Include in the lifetime cohort only successfully formed organisms; document all formation failures separately (no survivorship ambiguity).

For each formed organism, record:

- Formation and confirmation times
- First spontaneous phenotypic error (any wrong black or white cell)
- Time from confirmation to first error (lifetime; be consistent about the time origin)
- First-error positions and false-positive/false-negative type
- Whether the error persists, is repaired, or spreads in a short follow-up window

Start with a maximum observation horizon of **10,000** update steps, extend to **100,000** if failures are absent or rare, and consider **1,000,000** if compute cost is reasonable. Do not store dense full 24×24×16 trajectories for every run. Save efficiently sampled summaries and targeted state snapshots. If there is no observed failure, report **right censoring**, not infinite lifetime. Document actual compute and stopping rules.

Check carefully whether the simulation is deterministic conditional on its initial random state, and verify that any unexpected error is real rather than a logging, indexing, precision, device or reference-target artifact.

## 3. Distribution of lifetimes

Report per-organism formation and event times, a Kaplan–Meier survival curve accounting for right censoring, fraction intact at each reached horizon, median survival **only if estimable**, distribution of first-error sites and types, and heterogeneity among seeds. Do not assume an exponential or other parametric lifetime distribution without supporting evidence.

## 4. Hidden 16D dynamics — conditional analysis

**Only if there are enough spontaneous failures for meaningful comparison**, align each failing trajectory by its formation and first-error times. Define short windows, fully inside the correct-phenotype interval, at:

1. **Early life:** shortly after confirmed formation.
2. **Midlife:** approximately halfway between confirmation and first error.
3. **Late life:** just before the first error, excluding the error itself.

Ensure comparable window lengths where feasible; report exclusions for lifetimes too short to support three nonoverlapping windows. Include intact, age-matched controls where available, and distinguish calendar-time effects from conditioning on eventual failure.

Analyze:

- **Hidden-state drift:** norm and spatial distribution of differences from early postformation states, plus directed drift versus stationary fluctuation.
- **Temporal activity:** per-step change norms, fluctuations and time dependence by position and by age.
- **Spatial organization:** whether hidden changes are localized near the future error site or distributed over the organism, including correctly white cells.
- **Readout margins:** signed distance of all logits from the black/white threshold; minimum correct signed margin over time, including its location. Identify gradual threshold approach versus abrupt failures.
- **Low-dimensional dynamics:** use a **common** PCA basis fitted to a clearly specified pooled reference set; compare early/middle/late trajectories and residual dimensionality. PCA by itself is not an attractor or potential reconstruction.

Show both individual trajectories and ensemble summaries, with uncertainty estimates or transparent descriptive statistics. Avoid misleading averages of nonaligned dynamics.

## 5. Interpretation and controls

Keep the following distinct:

- Spontaneous phenotypic failure
- Hidden drift with still-perfect F phenotype
- Age-dependent failure risk (statistical aging)
- Progressively weakening dynamical stability (a stronger mechanistic claim)
- A genuine asymptotic attractor (not provable from finite observation alone)

If failures occur, investigate their precursors rather than immediately claiming an intrinsic aging mechanism. If no failures occur, report observation limits and any measurable hidden dynamics without claiming infinite stability. No external damage, aging interventions, or stability penalties in this task.

## 6. Deliverables

Create a new numbered Task 31 directory following established project conventions. Preserve Tasks 20–30 unchanged.

Deliver `ERGEBNISSE.md`, complete model provenance/hash, random seeds, exact simulation settings, reproducible code, compact numerical data, lifetime/survival plots, first-error maps, and — if applicable — early/middle/late 16D analyses. Explain computational cost and any incomplete runs. For claims in `ERGEBNISSE.md`, clearly distinguish observation, inference and speculation using `epistemic_status`.

## Central question

**Is the stable F indefinitely stable, or is it a long-lived transient? If spontaneous failure occurs, can the 16D hidden dynamics reveal reproducible precursors of failure?**
