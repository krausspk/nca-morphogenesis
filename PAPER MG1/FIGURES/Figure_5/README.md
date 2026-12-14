# Figure 5: morphogenetic fixed points and microscopic relaxation

Main Figure5 (a)--(g), plus supplementary Figures S11--S14. All data come from archived Tasks31,34,35 with the unchanged Task20 F-R1 checkpoint. No training, new NCA trajectory or perturbation experiment was run. The joint PCA is a new analysis of stored fields.

## Reproduce

Run `python prepare_data.py`, `python plot_figures.py`, `python verify_data.py`. Dependencies: NumPy, Matplotlib, PyMuPDF and PyTorch for reading the original checkpoint. All Python scripts use two-space indentation. Source project discovery works from this folder in PAPER MG1/FIGURES or the SymmetricMorpho staging folder. The original raw archives remain in the source project. `data/` retains relevant original reports/tables, including every Fourier mode. `provenance.json` records consumed source hashes, precision, time coverage and PCA policy. `figure_data.npz` contains the plotted arrays, PCA basis, scores and variance ratios.

## Scientific definitions and coverage

Every field has576 cells and16 components, fixed theta0. Cell/channel order is C-order: row,col,channel. A state matrix has576 rows by16 columns, in canonical organizer-relative row-major order. Only phenotype maps are visually shifted to center the torus. W and F matrices share a zero-centered diverging color scale. Component RMS is full-field L2/96; infinity is maximum absolute component.

Task34 has eight float64 trajectories stored only at t=0,1,2,4,8,16,32,64,128,256,512,1024,9999,10000. All14 times are used, including the two late samples. The true all-update permanent mask-formation time is not archived for all eight runs. Main panel b therefore shows actual points only and brackets the sampled-correct transition by16 and32; it does not invent a measured crossing at27. All stored masks from32 onward are correct. Zero RMS distances are downward triangles on the lower plot boundary, not substituted positive distances. Pairwise endpoint distances use all8 verified root candidates without translation alignment.

PCA fits all112 organism/time samples with equal weight per sample, hence equal weight per organism and equal weight per archived time (not per elapsed time interval). All9216 unscaled state features are centered jointly. Basis signs are fixed by their largest loading. Explained PC1/PC2 variance is97.585647%/1.688565%. All8 trajectories are retained even when overlapping. Point colors use measured masks; connecting segments guide the eye between samples and do not measure unobserved intermediate states. No phenotype-region ellipse or basin boundary is drawn.

Both root spectra contain all9216 complex eigenvalues. W comes from576 Fourier symbols of16x16; F comes from the complete dense LAPACK archive, independently consistent with Arnoldi. S11 rank lines connect independently modulus-sorted values, not tracked eigenvector branches. The relaxation times -1/log(rho) describe slowest eigenmodes, not fitted random-direction exponentials.

Main panel g includes all42 W and30 F perturbations; controls are excluded from counts. Solid lines are random directions, dashed lines eigenmode components/signs. Each test returns only after32 consecutive updates satisfy component RMS<=1e-10 AND maximum component<=1e-8. S13 averages only8 random directions per amplitude; different amplitudes reuse directions. Linear vector errors are conditional on resolvable nonlinear RMS>1e-13. Small root residuals, finite tests and numerical spectra are not rigorous interval certificates or global-attraction proofs.

S14 is a separate64-organism float32/CUDA cohort. All100001 error samples per organism were audited; displayed times use every update through128 plus stored hidden-summary times. No failures occurred after confirmation through100000. Hidden drift is measured from each individual confirmation state, not from the float64 F root. This finite observation does not establish infinite lifetime or hidden aging. Existing previous figure PDFs and bibliography are preserved. `original_documents/` backs up manuscript sources/PDFs before integration. `qa/` contains rendered final pages; verification reports document scientific and delivery checks.

## Seven-panel revision

Panels c,d,e retain the original PCA, complementary residual PCA and V(t) in the main figure. Previous d,e become f,g. Eight runs at14 checkpoints are used. Residual PCA and V are loaded without modification from Residual_PCA/residual_analysis.npz; no simulations were repeated. Residual PC1/PC2 explain10.9094%/10.4682%; the original two explain99.2742% combined. V uses K=8,N=576,D=16 without Bessel correction; the largest stored value at16 is80.8% above V0, not a continuously measured peak. Residual zero is the moving ensemble mean, not an absolute fixed point. The one-ULP-squared line is a late-state representation reference, not a certified floor. No time normalization or artificial offsets are applied.

The graphic is180mm wide and232mm tall for legibility. It receives a short numbered caption on its own page; the detailed continued caption follows on the next page. S13 references main Figure5(g). Previous figure graphics and all supplement graphics remain unchanged. The new results paragraph only expands the existing Figure5 reference. Current manuscript edits predating this revision are preserved. `before_seven_panels/` preserves the previous figure and document versions.

Run `python verify_revision.py` in addition to `verify_data.py` to check all seven panel labels, unchanged original-PCA projections, the independent pairwise identity for V, residual explained variance and the S13 cross-reference. It reads review documents when present, otherwise the actual LATEX sources.
