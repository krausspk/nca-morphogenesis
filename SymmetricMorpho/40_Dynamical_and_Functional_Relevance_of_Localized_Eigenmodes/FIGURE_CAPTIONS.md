# Figure captions

All maps use the same organizer-relative coordinates and white F contour. Blank map entries indicate unavailable conditional quantities; zero is retained where observed. All figures are unsmoothed real-data plots,180mm wide, PDF/SVG vector and PNG300dpi.

**A_Natural_Excitation.** Eight natural seeded developmental trajectories. Lines are medians with10th–90th percentile envelopes across these eight runs; they are descriptive spreads, not confidence intervals. (a) Full-grid Hamming error and green formation window27–28. (b) Full residual, oblique P11 component and complement RMS; squared components are not additive energies. (c) Bounded orthogonal overlap for11/45 eigenvalues. (d) Full-vector nonlinear residual E,1% threshold and orange347–371 onset window. (e) Median full-vector prediction errors for full J (solid) and J P11 (dashed) from each specified start. (f) All eight individual contributions of nine primary real units at512; conjugate pairs are joint real units.

**A_Spatial_Residuals.** Actual, P11 and P45 per-cell squared residual norms at32,128,512, averaged over eight runs. Common logarithmic scale, without interpreting projected squared norms as fractions.

**B_Linear_Susceptibility.** Normalized right QR leverage, left leverage, oblique excitation susceptibility, and full continuous-readout susceptibility at0,8,32. Separate colorbars reflect distinct quantities; s=1 is also in the data archive. Small-signal checks are supplemental.

**B_Nonlinear_Screen.** All576 sites and eight identical random directions per amplitude1/2. Damage fraction, median recovery time conditional on damaged AND recovered trials, finite1024 microscopic nonreturn fraction, mean final slow-component RMS. At a=1 there are no damaged trials and the recovery panel is undefined. At a=2 the conditional recovery map covers four sites/five trials and excludes four censored trials; it is not a general recovery-time predictor.

**B_Descriptive_Associations.** Descriptive spatial Spearman correlations; no cellwise significance tests. Blank entries are undefined due to constant damage or absent conditional recovery. The a=2 recovery row uses four sites only and is selection-conditioned.

**C_All_Matched_Cases_01.** All ten arms of each of four states from two deterministically selected source trials1487/1866, early0 and late512. Left: first20 updates of the full-grid Hamming history (all subsequent masks remain correct through2048); right: RMS to original F0, dashed horizontal microscopic RMS threshold (the return definition additionally requires the maximum component and32 updates). Baseline and sham coincide exactly. Direct mask changes are zero in every arm; binary histories coincide within each case. Curves retain separate labeled controls, including two random, two per-cell-norm and two complementary directions.

**C_Paired_Effects.** Each point is a matched case/arm difference relative to that same case's baseline. Early/late states are paired, not independent replicates. Hamming sums include direct effects, here zero. Return-time differences are shown only if BOTH returns were observed; censoring remains explicit in causal_effects.csv, rather than being assigned the horizon.

**S_Projector_Audit.** Conditioning, independently tested commutation, signed oblique cross term and vector reconstruction identity. Cross terms are necessary because oblique squared components are not additive fractions.

**S_Task36_Envelope_Comparison.** Original Task36 per-unit QR envelopes, averaged equally over nine primary real units, compared with joint-subspace QR leverage and oblique excitation; these are distinct maps. Corresponding descriptive correlations are retained in results.json and screen_associations.csv.

**S_Primary_Units.** All eight natural run histories for each of nine real primary units, with the same original time samples, no extra replicates. **S_Siteclasses_Directions.** Per-amplitude, per-class direction-block summaries;20 black,39 adjacent white,517 other white sites. No independence-based error bars. **S_Small_Signal.** Fixed cells and directions at1e-5 cell RMS, actual-minus-J continuous-logit prediction error at0,1,8,32, separately from finite binary damage.
