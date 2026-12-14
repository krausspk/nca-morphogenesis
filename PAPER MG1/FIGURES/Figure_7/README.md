# Figure 7 — Spontaneous morphogenesis without an organizer

Figure 7 contains four panels: three actual float64 mask histories, screening frequencies versus initial Gaussian noise, a frequency/diversity selection from the canonical mask catalog, and actual outgoing-step activity of the same three replays. The original prescribed polarity is retained. No spontaneous breaking of full rotational symmetry is claimed.

S17 is a four-page complete atlas of all 109 screening mask classes, with class IDs, frequencies and separately labeled W/F root references. S18 contains all 28 conditions and the actual initialization statistics of all 1120 starts. S19 includes every one of the 48 purposively selected float64 replays, final-window criteria and separate same-time/end-time mask comparisons. MDS and PCA are deliberately excluded.

## Source and scientific scope

All data come from unchanged Task 38 archives. There are no new simulations, model updates, random starts, training or stability calculations. Screening was float32 on GPU, at 1024 or 4096 updates; replays were float64 on CPU through 10000 updates. Both numerical setup and duration can differ. The three same-time mask disagreements do not isolate precision causality; the 36 screen-end versus 10000 disagreements also change the horizon.

The 48 replays are selected examples, not an unbiased frequency sample. Their outcomes are 8 W, 7 stationary nonwhite and 33 unresolved; every unresolved case has late mask changes. Neither persistent activity nor binary mask classes establish limit cycles, chaos or stable attractors. Screening frequencies across different initialization distributions are not pooled basin-volume estimates.

The activity archive contains 15 actual outgoing-step samples, at t=0,1,2,4,8,16,32,64,128,256,512,1024,2048,4096,10000. Activity is plotted as points only. No intermediate trajectory values are invented or interpolated. Filled downward triangles mark exact zero; open downward triangles mark positive values below the stated display floor. Final stationarity uses every outgoing step in the final 32-update window, requiring both RMS and maximum-component criteria.

Panel (a) preserves absolute coordinates without per-image alignment. Catalog images use their original translation-canonical masks, with one common display roll of (12,12); rotations and reflections remain distinct. Every field retains the full 24×24 geometry. C000 is shown larger for emphasis, but is not cropped or stretched. The other nine classes retain their exact full fields.

## Reproduction and data

Run `python plot_figures.py` here to regenerate the deliverables from figure_data.npz and the accompanying JSON files. The plotting code uses two-space indentation. Exports are 180 mm wide vector PDFs/SVGs and PNGs at 360 dpi. For the four-page S17 PDF, corresponding SVG/PNG pages are named Fig_S17_page_01 through Fig_S17_page_04.

prepare_data.py reconstructs only the plotting archive from existing files when invoked from the SymmetricMorpho project root. It never evaluates the NCA update. all_runs.csv retains all run IDs, seeds, conditions, replicate and pairing keys; initial_statistics.json gives every stored initial-field statistic. all_conditions.csv and all_confirmations.csv provide every displayed count and endpoint metric. catalog_membership.csv retains all class memberships; figure_selection.json documents the deterministic main-figure selections. Paired comparisons are copied from Task 38 without new inference.

assemble_documents.py prepared review copies by inserting only Figure 7 and S17–S19 immediately before each end-document marker. Previous manuscript bytes, including user-edited captions, were preserved. Do not automatically rerun document assembly after integration: it is guarded against duplicate figures. Existing Figure 6 has an 18.95483 pt float-size warning in the incoming manuscript; that warning was preserved, with no new oversized float or undefined references.

verification.json records source hashes, all endpoint/mask/count/activity checks and export checks before installation. delivery_verification.json and manifest.sha256 verify the installed package and manuscript PDFs. No automatic follow-up task is started.
