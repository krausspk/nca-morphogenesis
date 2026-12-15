# Morphogenesis as Attractor Dynamics in a Learned Cellular Medium

Reproduction snapshot prepared for the authors on 14 December 2026.
This package contains the paper's local source snapshot, the original experimental
code, selected and initial model weights, original numerical archives, figure inputs,
and figure-generation programs. It does not retrain models or run a parameter search
when installed or checked. No credentials, SSH keys, personal chat links, or literature
PDF collection are included.

## Start here

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python reproduce.py doctor
python reproduce.py verify
python reproduce.py smoke
python reproduce.py figures
```

The archive must be fully extracted before `verify` or raw-data analyses. If using
GitHub, download and extract the companion data archives **into the repository root**.
`verify` checks byte-level completeness against MANIFEST.json; it does not certify
scientific claims. `smoke` loads the original 16D R1 checkpoint, checks both archived
fixed-point residuals with the original CPU float64 rule, and performs eight fresh
updates. It is not a new robustness or training experiment.

The standard figure command redraws available figures from the archived plotting
arrays in an isolated `work/` directory. It never overwrites the delivered originals.
To recompute figure inputs from the experiment archives as well:

```bash
python reproduce.py figures --prepare --ids 2,3,4,5,6,7,8,S24
```

This mode also uses a working copy. Figure 1 uses the stored snapshot arrays; its
`capture_snapshots.py` can explicitly regenerate them with the original model.
S23 uses the archived Task41 summary arrays. The runner explicitly invokes the four
archived supplemental plotting functions for Figure 5 as well, so all eight main
figures and all 24 supplemental figures can be redrawn. See REPRODUCTION.md for
coverage and limits.

## Layout

- `PAPER MG1/LATEX/`: current manuscript and supplemental sources, BibTeX, class/logo,
  all 8 main and 24 supplemental figure PDFs, and the supplied manuscript PDFs.
- `PAPER MG1/FIGURES/`: figure programs and all their archived inputs/provenance.
- `SymmetricMorpho/20_*`: main independent 16D F training and selected R1/R2 weights.
- `SymmetricMorpho/22_*` through `41_*`: original analysis and perturbation experiments.
- `SymmetricMorpho/42_*` through `45_*`: 4D, 2D, 1D and continued 1D training/results.
- `SymmetricMorpho/1_*` through `19_*`: historical code/protocol dependencies; tasks
  1--13 include source and small reports only, not a complete historical data backup.
- `MANIFEST.json`: relative paths, sizes, and SHA-256 of every delivered payload file.
- `validation/`: checks performed on this exact package, not copied historical claims.
- `PUBLISHING.md` and `PUBLICATION_CHECKLIST.md`: original handoff instructions from 14 December 2026.

## Environment and resources

The original main experiments used PyTorch 2.5.1+cu118, fixed cellular orientations,
24x24 periodic grids and the Task20 original update rule. The current research
environment is recorded in `validation/environment.json` and `environment-server.txt`.
Pinned requirements describe the tested Linux CPU analysis environment; CUDA training
requires an appropriate CUDA-enabled PyTorch build. See requirements-gpu.txt.

Figure replay and basic checks run on CPU. Fresh training uses a GPU and must follow
the original stage gates; dense full-spectrum analyses require substantially more
memory and time than plotting. Do not equate exact numerical/bitwise reproducibility
across CPUs, BLAS versions, GPUs and floating-point precisions with reproducibility
of the reported scientific quantities.

Original experimental and figure-source files are preserved byte for byte. Historical
README/provenance files can contain the authors' original machine paths. The top-level
runner is the portable entry point; it applies the documented working-copy path
adaptation in REPRODUCTION.md without altering numerical rules or archived originals.

## Release and licenses

The [14 December 2026 release](https://github.com/krausspk/nca-morphogenesis/releases/tag/reproduction-20261214) contains the original code snapshot, four data archives and `SHA256SUMS`. The license decision of 15 December 2026 applies to this snapshot, including the release archives.

The authors’ software is licensed under MIT. Their data, model weights, figures, manuscript and supplement are licensed under CC BY 4.0. The [license and attribution notice](LICENSE) includes the separate credit for the Frontiers template and logo.
