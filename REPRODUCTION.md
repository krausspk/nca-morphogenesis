# Reproduction levels and scientific provenance

## 1. Integrity, model and stored results (no new training)

`python reproduce.py verify` compares every delivered file with MANIFEST.json.
Original experimental manifests are historical artifacts; some mention excluded
caches, earlier tasks, Windows paths or external instruction PDFs. Use the top-level
manifest for completeness of THIS distribution.

`python reproduce.py smoke` uses the actual R1 model and roots, not a surrogate model.
The main checkpoint is `SymmetricMorpho/20_Frozen_Robustness_From_Scratch/runs/R1/best.pt`,
SHA-256 `09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc`.
The original state dimension is 16. The unused orientation output still exists among
the 5,282 parameters, but orientations stay fixed in variant B. The readout is not an
alive mask: all 576 cells update. The organizer is a one-time +2 in the first four
state components. Original code is authoritative for numerical conventions.

## 2. Paper figure map

| Paper output | Generator folder | Main experimental archives |
|---|---|---|
| Fig.1 | Figure_1 | 20,35,38; stored snapshots_DEF.npz and original schematics |
| Fig.2, S1--S5 | Figure_2 | 22,23,33,34,35 |
| Fig.3, S6--S8 | Figure_3 | 24,25,26,27 |
| Fig.4, S9--S10 | Figure_4 | 33,34 |
| Fig.5, S11--S14 | Figure_5 | 31,34,35 and residual PCA archives |
| Fig.6, S15--S16 | Figure_6 | 37 |
| Fig.7, S17--S19 | Figure_7 | 38 |
| Fig.8, S20--S22 | Figure_8 | 39 |
| S23 | Figure_S23_Untrained_Media | 41 |
| S24 | Figure_S24_Low_Dimensional_Media | 42,43,44,45 |

All generators are under `PAPER MG1/FIGURES`. Their original README files contain
the detailed conventions, exclusions, sampling limitations and previously performed
scientific checks. The table identifies entry points, not a claim that every earlier
task or unused result is presented in the paper.

The plotting runner copies the figure tree to `work/` and adds a relative-layout
symlink back to THIS package's experimental archives. This link is created at runtime;
the delivered package itself contains no symlinks into the authors' private storage.
The source adaptation in `--prepare` removes the missing local instruction-PDF
paths from Figures6--8's historical provenance lists. Those PDFs do not contribute
to any numerical array or figure. The runner supplies the package's experiment path
as the working directory and, for Figure6, the explicit `--project` option. No
organizer, rule, checkpoint, seed, tolerance, or measured result is changed.
Assembly/publish/audit_server helper programs remain as historical source
and should not be used as portable reproduction entry points.

Figure replay verifies scientific inputs and produces new graphics. Font rendering,
timestamps, PDF metadata and compression can differ across platforms; byte equality
of newly rendered PDFs is not a scientific acceptance criterion. Shape masks,
checkpoint bytes, numerical arrays and recorded outcome counts are the relevant
comparisons. The exact original publication graphics are retained separately.

## 3. Fresh training and fresh experiments

Do not invoke experiment launchers in the delivered completed task directories:
their guards intentionally prevent overwriting completed experiments. Use a separate
scratch clone of the necessary source files and original input checkpoints. Preserve
the same sibling task layout for cross-task references. Use explicit GPU assignment
only after checking the server's allocation and current occupancy.

Task20's README contains the full command sequence (`experiment.py audit`, `stage1`,
human review of stage_decisions.json, `stage2`, then one `test`), exact training seeds,
validation/test streams and checkpoint-selection rule. Do not select checkpoints on
the final test, silently retry, tune hyperparameters, or pool R1/R2 into independent
starts. Initial weights, intermediate states, selected weights, optimizer/RNG states
and validation history are retained. Historical Tasks1--13 are not needed to retrain
Task20 and are not shipped with their complete binary results.

For fresh analyses, follow each task's own README, plan.json and source entry points.
Tasks22--34 prepare/collect/analyze position probes, state fields, trajectories and
competence experiments. Task35 contains fixed-point refinement, analytic/AD/finite-
difference Jacobian checks, Fourier spectra for W, Arnoldi and complete dense spectra
for F, plus nonlinear return tests. Task36 contains spatial mode structure, Task37
interpolation/alternative equilibria, Task38 spontaneous-pattern screening and
confirmation, and Task39 forced perturbation plus unforced recovery. Task40 contains
additional localized-eigenmode causal investigations, including intermediate and
unresolved analyses; its inclusion does not add unsupported claims to the paper.

Task41 compares fresh random initializations with trained and archived-initial
references without optimization. Tasks42--44 contain independent 10,000-update
dimension-specific training scripts; Task45 is the explicit lower-rate continuation
of the same scalar R1, not a new independent model. Their README/plan and selected
weights/test arrays are included. Fresh CUDA training can differ numerically across
hardware and libraries; the archived selected weights remain the paper reference.

No expensive rerun, training, GPU allocation or automatic monitoring was launched
while assembling this reproduction package. The package checks and figure replay
are explicitly distinguished from those original experiments.

## 4. Manuscript compilation

`PAPER MG1/LATEX` includes two independent documents, `main.tex` and `suplemental.tex`
(the latter is intentionally spelled with one p), the bibliography, class, logo and
all figure PDFs. It preserves the supplied local manuscript snapshot; neither text
nor scientific graphics were edited for distribution. Local TeX is not installed on
the research server, so manuscript compilation is separate from the Python checks.

With a TeX installation, run sequentially in that folder:

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error suplemental.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error suplemental.tex
```

The first pass can warn about a missing supplemental AUX. Subsequent sequential
passes resolve the two-way xr references. Repeat the two final passes if LaTeX asks
for another run. On Overleaf, configure external-document compilation with its
documented latexmkrc workflow, or upload freshly generated AUX files. Do not compile
both documents in parallel against partially written AUX files.

## 5. Interpretation limits

Finite trajectories and numerical spectra are not interval proofs, unlimited lifetime
guarantees or global-basin certificates. A correct visible F does not imply return to
the original microscopic state. Unresolved finite observations do not establish
chaos or permanent non-return. The low-dimensional models were not subjected to all
16D spectral and homeostasis experiments. A small number of trained seeds does not
establish a universal minimum dimension or an architecture-independent mechanism.
