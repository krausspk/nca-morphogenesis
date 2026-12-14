# Figure6 — Alternative morphologies

Figure6 has three panels: full-state W/F interpolation, the101 individual measured coarse-scan outcomes, and all nine additional coarse-scan binary masks plus W/F. Blue/orange/purple identify W/F/additional stationary candidates. Atlas alpha ranges are discrete sampled sets in start:step:stop notation, never inferred continuous basin intervals. All fields retain the same24x24 coordinates, centering and scale.

Fig_S15 adds all115 microscopic endpoint distances, final32 outgoing-step stationarity residuals, the13-mask expanded atlas, and the M7 same-mask/different-state example at alpha0.50/0.57. The two additional refined-only masks contain five and six black cells. M7's endpoint component RMS difference is0.0133990473. W/F-returning endpoints are grouped by their verified root classification; early-stop numerical deviations do not constitute additional roots.

Fig_S16 shows the two sampled final refinement brackets, their four actual mask histories and RMS relaxation curves, and the existing independent Torch/NumPy replay of the selected W/F-returning pair. It does not imply a direct W/F boundary; their initial RMS separation is0.245048, not a tiny perturbation. Independent replay did not test all additional candidates.

Files are180mm wide vector PDFs/SVGs and360dpi PNGs. Panel markers follow the paper's(a),(b),(c) convention. Captions are in captions.json and captions.tex. all_endpoints.csv, coarse_points.csv, refined_points.csv, atlas.json and figure_data.npz retain the exact plotted data, actual horizons and grouping membership. The task brief's sketch is not used as empirical data.

## Reproduction

Run `python plot_figures.py` in this folder to regenerate the three figures from the supplied data. No model evaluation is needed. To reconstruct the figure-data archive, run `python prepare_data.py --project "C:/Dropbox/RECENT/RESEARCH/Neural Cellular Automata/SymmetricMorpho"`; this only reads the immutable Task37 trajectories and Task35 roots, with the original checkpoint used to check the affine readout. It does not evolve the NCA or retrain it. Python scripts use two-space indentation.

assemble_documents.py created review copies by inserting new figure blocks immediately before end document; every previous manuscript byte, including the user-edited Figure5 caption, was preserved. The already reviewed and compiled files are then copied to LATEX. Do not automatically rerun document assembly after integration, since it is guarded against duplicate figures. verify_data.py checks archive linkage before integration; verification.json records the passed audit. delivery_verification.json records the final file and source checks after integration.

No additional simulations, training, local-stability calculations or global basin claims were added. Additional candidates satisfy the archived final32-update stationarity test after10000 updates; their local stability remains untested. Exact binary identity is not microscopic identity. Existing Frontiers class warnings were retained; there are no new oversized floats or unresolved references.
