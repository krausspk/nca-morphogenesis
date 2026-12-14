# Figure2 and related supplementary figures

All panels derive from original archived measurements. There are no new NCA rollouts, training runs, decoder fits or decay fits in this figure-production workflow.

## Figure mapping

- Fig_2: paired organizer response (Task33), immediate anisotropy, exact causal bound, and refined F0/W fixed-point comparison (Task35). Root localization agrees with Task34. Figure panels follow the established (a),(b),... convention.
- Supplementary Fig_S1: pooled-time position probes and controls (Task22).
- Supplementary Fig_S2: time-specific, background-trained and cross-time position probes (Task23).
- Supplementary Fig_S3: all time-specific MLP spatial error maps and prespecified representative decoding arrows (Task23).
- Supplementary Fig_S4: detailed radial, directional, precision and descriptive-fit comparisons (Task34).
- Supplementary Fig_S5: between-initialization variability of the organizer response (Task33,64 independent pairs).

## Reproduce / restyle

Run prepare_data.py only to rebuild the compact archive from the unchanged sibling SymmetricMorpho experiment folders. plot_figures.py uses only figure_data.npz and the copied tables/JSON in data/; it can restyle all six figures without original model states or simulation. It exports PDF/SVG and360dpi PNG at180mm width. Heatmap cells are vector polygons to avoid raster/soft-mask rendering artifacts in LaTeX PDF inclusion. All numerical values and original zero values remain intact.

assemble_documents.py prepares review copies of main.tex and suplemental.tex in latex_preview/. It reads current manuscript files, does not write directly into LATEX, and intentionally refuses to add Fig2 twice. Final documents are copied into LATEX after visual review. captions.json archives the English captions.

verify_data.py checks original source hashes, direct norms, causal support using independent graph shortest paths, root readout and squared-distance localization, all1200 decoder aggregate rows, threshold-front reconstruction, compact-archive CRC and pure-vector figure exports. provenance.json lists every input path/hash and measurement convention; verification.json records the audit. The original experiment archives are never overwritten.

## Interpretation and coordinates

Cellwise norms are Euclidean over16 channels. The main (a,c) example is the originally prespecified pair0; (b) summarizes64 independent paired initial fields. (d) uses exact stored float64 F[0] and W from Task35. Early propagation fields are original float32 data. The main log color scale is10^-5 to32; exact zeros are white, small positive values use the lower color. Finite-amplitude intervention responses and the architectural causal bound are different objects; no universal propagation speed is fitted.

Image coordinates are organizer-relative: u points right, v points up. A fixed periodic cut places the organizer at the image center, with the same coordinate convention for every panel; no state-dependent spatial alignment is used. Position decoding is evaluated only on the13×13 window with u,v=-6,...,6, never implicitly the entire24×24 grid. Probe test organisms, not cells or time points, are the units for error-bar variability. Spatial decodability is not proof of causal use by the NCA.

The375 white cells with norm≥10^-3 and95.8% of squared distance near the F are compatible: extent above a threshold and concentration of squared magnitude quantify different properties. The mature Task34 finite-time comparisons in S4 are distinguished from the refined Task35 roots in main Fig2(d).
