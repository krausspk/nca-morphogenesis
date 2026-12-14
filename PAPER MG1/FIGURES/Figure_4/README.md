# Figure 4: state-dependent developmental competence

Main Figure 4 (a)--(d), with supplementary Figures S9 and S10. All plots are derived from existing Tasks 33/34 archives, with the unchanged Task20 F-R1 checkpoint. No simulation, training, fit or new intervention was performed. PDF/SVG are vector exports; PNG previews are 300 dpi. Sources and code are included here.

## Reproduce

Run `python prepare_data.py`, `python plot_figures.py`, `python verify_data.py`. Requires NumPy, Matplotlib and PyMuPDF. Scripts locate the adjacent SymmetricMorpho project. Raw scientific archives remain there; `provenance.json` binds all consumed files by SHA-256. `figure_data.npz` retains the plotted arrays, including individual horizons and missing values. `data/` holds relevant original tables and documentation. `assemble_documents.py` prepares manuscript review copies; it is intended for the pre-integration manuscript. Original main and supplemental sources/PDFs are backed up in `original_documents/`.

## Definitions and scientific limits

T = unseeded tissue age before intervention; tau = time since intervention, with tau0 immediately after the pulse. The standard pulse adds2 to organizer channels0--3. Both whole-grid binary masks in the main comparison derive from original realization0, at T0 and16; all black cells are retained, without phenotype editing or outcome selection. Orange denotes the intervention site, not a black phenotype.

Formation means an exact576-cell F at least once by tau1024. Wilson intervals are pointwise binomial score intervals over64 independently initialized backgrounds; the same backgrounds are used across tissue ages. Ages2 and3 were not tested; the categorical plot has no interpolation.

Maturation is the norm of each organism's spatial16D mean followed by an organism average, not the norm of an ensemble average or an average of cell norms. All523 archived times are used: every update0--512 and ten late checkpoints. Main panel d uses actual float64 paired energies, n4 early through128 and n8 late through1024. No early float64 observations beyond128 are invented. Supplement S10 preserves precision effects and extends the available late controls to10000. Reconstructions at different precisions are not independent replicates.

After each organism's recorded horizon, error=-1 and energy=NaN denote missing observations; padded binary masks never imply observed white tissue. Main/supplementary energy bands are10--90% quantiles; maturation shading is sampleSD. Deterministic homogeneous controls receive no binomial confidence interval. Tested interventions do not restore F formation, but this is not a proof that restoration is impossible in general. Finite numerical plateaus do not prove exact extinction or asymptotic stability.

`verification.json` records independent mask/Hamming comparisons, event/confirmation times, source hashes, energy and maturation calculations, Wilson intervals, and pure-vector PDF checks. `delivery_verification.json` checks final manuscript integration and unchanged previous assets. `qa/` contains rendered final figure pages.

Snapshot revision: T=16 is the earliest tested age with white endpoints in all64 backgrounds; T=4 has nonwhite endpoints. Ages5--15 were not tested. ID0 remains white throughout tau0--1024 at T=16.
