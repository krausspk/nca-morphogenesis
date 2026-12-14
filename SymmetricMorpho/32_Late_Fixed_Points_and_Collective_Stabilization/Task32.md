# Task 32 — Late-Time Fixed Points and Collective Stabilization

## Scientific motivation

Task 30 demonstrated that dynamic feedback of the surrounding tissue significantly improves recovery of cell D after local perturbations. Those experiments started at global time t=48, while the unperturbed organism was still undergoing substantial internal relaxation.

Task 31 subsequently showed that the complete F-shaped organism becomes almost stationary: internal state changes decay to approximately float32 numerical precision, and all 64 organisms maintain the correct phenotype through t=100,000.

We now want to determine whether cell D approaches a genuine stable fixed point, and whether its stability depends on the dynamic coupling to surrounding tissue.

Distinguish:
1. Local stability of D under fixed environmental conditions.
2. Stabilization of D by the dynamics of the coupled tissue.
3. Preservation of the visible phenotype despite persistent internal 16D differences.

## 1. Reference model

Use the unchanged Task 20 reference model:

- Architecture: `SteerableNCA('B')`
- Run: R1
- Checkpoint: `runs/R1/best.pt`
- Selected training update: 2500
- SHA-256: `09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`

Use homogeneous frozen orientations at 0° and the standard F target.

Cell D is the stem/middle-bar intersection:
- Seed-relative position: `(-4,+1)`
- Canonical grid position: `row=23, col=20`

No retraining and no changes to parameters, architecture, or original project data.

## 2. Preparation of late-time organisms

Preferably reuse existing full-tissue states from Task 31 rather than rerunning the entire simulation. Select eight predetermined independently initialized organisms from its 64-member cohort, avoiding selection based on recovery outcomes.

For each organism, obtain the entire 16D tissue state at global time `t=10,000` (or explain and document any necessary deterministic reconstruction).

Verify the full phenotype including all white pixels, and measure:
- Cell D one-step update norm.
- Maximal and RMS one-step update norms across the tissue.
- Minimum correctly signed readout margin.

Do not treat float32 numerical stagnation as mathematical proof of a fixed point. Where feasible, independently evaluate the mathematical one-step map in float64 without changing the model's defining update rule.

## 3. Repeat the Task 30 perturbation experiment

Use precisely the same perturbation directions, normalizations, amplitudes, and sign conventions as Task 30:

- Directions: `P`, `O2`, `OR`.
- Amplitudes: `0.10`, `0.40`.
- Signs: both positive and negative.

Compare three matched modes for each organism and perturbation:

### FROZEN
Perturb cell D, hold its neighbors fixed at their late-time reference states, and evolve only D.

### REPLAY
Perturb D while its neighbors follow the unperturbed reference trajectory, without responding to D. At late time REPLAY and FROZEN may be practically equivalent, but this must be measured, not assumed.

### FULL
Perturb D and freely evolve the entire tissue with its feedback loops intact. Run matched unperturbed controls.

Use identical starting states and numerically verified identical perturbations across all modes. Compare every perturbed trajectory to its time-matched, mode-specific control.

## 4. Recovery measurements

Observe at least `256` updates following the perturbation. Define

\[
R_D(\tau)=\frac{\|h_D^{\mathrm{pert}}(\tau)-h_D^{\mathrm{control}}(\tau)\|_2}{\|\delta h_D(0)\|_2}.
\]

Also record the absolute distance, since normalization may obscure numerical resolution.

Evaluate:
- Initial recovery rate.
- Long-time residual distance.
- Monotonicity and oscillations.
- Dependence on direction and amplitude.
- Return to numerical proximity of the reference state.
- Preservation of the complete visible F, including white cells.

Measure whole-tissue internal recovery as well: a small difference at D does not establish restoration of the entire microscopic state. Distinguish return to the *same* state from convergence toward another microscopic state sharing the phenotype.

If trajectories fail to settle within 256 steps, extend **predefined** selected cases to 1,024 steps and record the extension criteria. Do not introduce additional conditions after seeing the results.

## 5. Local fixed-point and stability analysis

For each late-time organism, compute D's one-step residual in its reference environment:

\[
r_D=\|f_D(h_D,H_{\mathrm{neighbors}})-h_D\|_2.
\]

Where feasible, calculate the local `16×16` Jacobian of the discrete-time D update map with neighbors held fixed and report its eigenvalues and spectral radius.

At an actual fixed point, eigenvalue magnitudes below one imply local linear asymptotic stability, while a magnitude above one implies instability. Near-unit eigenvalues require particular care, and a Jacobian at an approximate stationary point is not by itself a definitive stability proof.

Explicitly distinguish:
- Small update residual.
- Jacobian at an approximately stationary state.
- Numerically verified fixed point.
- Linear stability.
- Nonlinear return following finite perturbation.

Optionally refine a nearby fixed point numerically, but preserve the unmodified late-time state for all primary perturbation experiments. Check any precision-sensitive claims at float64.

## 6. Collective stabilization: competing interpretations

Compare FULL with FROZEN and REPLAY, interpreting microscopic and phenotypic recovery separately.

**A — Locally stable fixed point:** D recovers even with frozen neighbors; feedback may accelerate recovery but is not required for stability.

**B — Collective stabilization:** D is locally unstable or weakly stable under frozen neighbors, but reliably returns with full tissue feedback. This would be strong evidence for emergent collective stability.

**C — Multiple microscopic endpoints:** Perturbations settle at different internal stationary states while producing the same visible F.

**D — Phenotypic but not microscopic recovery:** The correct full F persists, while the hidden state fails to return to the matched reference.

Mixed or inconclusive results should be reported without forcing a category. A smaller finite-time distance does not alone establish asymptotic stability.

## 7. Controls and audit

- Preserve the original Task 31 dataset and Tasks 20–30.
- Prespecify the eight organisms without outcome-based selection.
- Reuse exactly the Task 30 perturbation definitions.
- Verify perturbation equality across coupling modes.
- Use matched mode-specific controls at identical times.
- Confirm correct full 576-cell phenotype after every update.
- Check rounding and numerical precision in apparent stationary states and tiny residuals.
- Archive seeds, provenance, code, relevant arrays, checksums and verifications.

## 8. Deliverables

Create a new project directory:

`32_Late_Fixed_Points_and_Collective_Stabilization`

Provide:
- `ERGEBNISSE.md`, clearly separating **observation**, **inference**, and **speculation** through `epistemic_status`.
- Reproducible configuration and provenance.
- Recovery curves for FROZEN / REPLAY / FULL.
- Tables of absolute and normalized late residuals.
- Local fixed-point residual and Jacobian eigenvalue analysis.
- Whole-tissue recovery and phenotype verification.
- Numerical precision checks and independent audit.
- Concise comparison with Tasks 29, 30 and 31.

Follow established project conventions and stop after this task. Do not automatically initiate follow-up experiments.

## Central research question

**Does the late-time F-shaped organism approach a dynamically stable microscopic fixed point, and is D's stability intrinsic to the local cell update or generated by feedback from the coupled tissue?**

A particularly informative outcome would be a D state that is unstable in isolation from dynamic neighbor response, yet stable when embedded in the complete organism.
