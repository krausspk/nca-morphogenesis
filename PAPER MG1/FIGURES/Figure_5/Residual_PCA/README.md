# Figure 5(c): complementary residual-PCA investigation

Eight archived float64 trajectories, each with14 checkpoints, are used. The supplied brief inadvertently calls these14 trajectories; the actual ensemble size is8 and the normalization is8*576*16. No new simulations, training, altered source data or manuscript changes were made.

## Findings and recommendation

Original PC1/PC2 explain97.5856% and1.6886% of total state variation. Time-specific inter-run deviations contribute only0.11277% of that total under the stated weighting. The two original axes capture just0.18025% of the individual residual variation. Nearly coincident projected starts therefore do not imply identical microscopic initial fields.

Residual PC1/PC2 explain10.9094% and10.4682%, together21.3776% of residual variance. The visibly separated curves are complementary; two residual PCs still omit most of this high-dimensional variation.

V rises from0.00219034 to0.00396041 at t16, a factor1.80812. This is the largest stored value, not a continuously resolved peak time. V decreases at every later stored checkpoint, reaching5.68918e-15 at1024 and5.71977e-32 at10000. The final component RMS sqrt(V)=2.39e-16 is at the float64 rounding scale. No exact zero occurs. Late differences are not interpreted as established physical individuality.

Recommendation: retain the original PCA in main Figure5(c), and use residual PCA together with V(t) as a complementary supplementary figure. Main PCA conveys shared morphogenesis and convergence; residual analysis reveals individuality about that shared course. These are separate drafts for this decision; the current Figure5 and paper are unchanged.

## Methods and weighting

Fields contain576 cells with16 components, in identical organizer-relative C-order alignment. Times:0,1,2,4,8,16,32,64,128,256,512,1024,9999,10000. Each of112 organism/time combinations receives equal weight, including both late samples. There is no weighting by elapsed duration, individual PCA, feature standardization, time-dependent residual normalization or artificial offset.

Residuals are deltaHk(t)=Hk(t)-mean_kHk(t). To avoid subtracting a large rounded centroid at very late times, a common reference run is subtracted before summing the eight offsets with math.fsum. This is the same centering algebraically. Direct centroid subtraction overestimates the tiny late spread; both results are retained in individuality.tsv. A single PCA is fitted to all112 globally feature-centered residual vectors. Basis signs are fixed using the largest loading. Original PCA reuses the unchanged Figure5 basis.

V(t)=sum_k||deltaHk(t)||^2/(8*576*16), without Bessel correction. The independent audit uses V=sum_{k<l}||Hk-Hl||^2/(8^2*576*16). The dashed V-plot reference is the mean squared one-ULP spacing of late stored fields, a representation-resolution scale rather than a certified error bound or universal noise floor. Dotted connections guide the eye; no missing values between1024 and9999 are filled. Residual coordinates are deviations from a moving mean, not direct root distances or basin boundaries.

## Deliverables and reproduction

Run `python analyze.py`, then `python verify.py`. Dependencies: Python, NumPy, Matplotlib, PyMuPDF. No GPU is needed. Each script uses two-space indentation and finds the adjacent SymmetricMorpho source project automatically.

Three separate drafts have PDF/SVG/PNG versions (pure-vector PDFs, 300dpi PNGs): Original_PCA, Residual_PCA, Individuality_V. Original coordinates match Figure5(c), while colors identify the eight runs here. Open circles mark t0, diamonds t16, squares t10000. The black plus in the residual plot is zero by construction, not a fixed point.

residual_analysis.npz contains residuals, centroids, the common basis, projections, variance fractions and V. individuality.tsv holds all14 measured rows. results.json records definitions, findings and source hashes. captions.tex provides English caption drafts. verification.json records the independent scientific/vector-PDF checks. unchanged_assets.json binds unchanged paper assets. qa/ holds Poppler-rendered previews.
