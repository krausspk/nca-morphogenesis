# Figure 3: emergent temporal order of differentiation

Vector main figure (a)--(d) and supplementary Figures S6--S8, prepared from Task 24 archives; Task 33 supplies an independent 64-start confirmation. No NCA simulation or probe training was performed.

## Reproduce

Run `python prepare_data.py`, `python plot_figures.py`, then `python verify_data.py`. Requires Python, NumPy, Matplotlib and PyMuPDF. Scripts locate the adjacent SymmetricMorpho source project automatically. `figure_data.npz` contains compact archived readouts and derived statistics; `data/` retains the relevant original tables. Raw data and the checkpoint remain in the source project. `provenance.json` records source hashes, cohort definitions, selection and missing events. `cell_ids.json` maps original target IDs to coordinates and the common display order.

Black means strictly positive readout logit. Packed masks use little bit order. Original target indices, rather than ascending flat-grid indices, define cell IDs. Quantiles are over independent organisms. The 0-degree and 10-degree cohorts are independent, not paired. Sustained activation is defined through t=128; absent events remain missing. Pair relations include ties and are descriptive, not independent statistical samples.

Panel (a) uses original organism indices 0, 1, 2, without outcome selection, at t=2,6,12,20,28. The entire 24x24 field, including all transient off-target black cells, is retained. All spatial panels use the same organizer-relative periodic cut. Main Figure 3 and S7 retain one common cell order, sorted by the zero-disorder first-activation median with original ID as tie-breaker.

`assemble_documents.py` prepares review copies from the manuscript. `original_documents/` preserves the manuscript and supplemental sources/PDFs before integration. `verification.json` records raw-data and pure-vector PDF checks; `delivery_verification.json` records final document checks. `qa/` contains rendered new figure pages.

The bibliography, pre-existing Figures 1--2, and S1--S5 are preserved. Main and supplemental documents are compiled independently with pdfLaTeX; the main bibliography uses BibTeX.
