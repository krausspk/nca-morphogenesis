# Figure 8 — Morphological homeostasis under repeated perturbations

Figure 8 uses only the archived Task 39 experiment. It shows the forcing/recovery protocol, the three preselected examples, three discrete parameter maps and a condition-level retention/deviation plot. The caption emphasizes biological meaning; measurement conventions and uncertainty appear in S20–S22.

There are no new simulations, model updates, random schedules, training, PCA or MDS calculations. The original F-R1 weights, fixed zero orientation, strict affine-readout threshold, exact F0 reference and toroidal coordinates are unchanged. Pulse marks in panel (a) are explicitly schematic, not measured event times. Real pulses occur before G during global t=0…4095, followed by 4096 unforced updates.

## Examples and timing

- Robust: r0625, P=1, sigma=1. Ordinary and instantaneous post-pulse maximum Hamming errors are both zero.
- Regenerative: r0368, P=.03, sigma=4. The selected snapshots at 1952,1952+,1953,1959 and 8192 retain the actual damage and repair (Hamming 0,1,1,0,0).
- Finite nonreturn: r0563, P=.3, sigma=4. All main time axes end at 8192, matching the common 4096-update recovery horizon. Its 8192 snapshot comes from the archived full binary mask in the projection archive, because the sparse full-state archive has no field at that exact time. No morphology is reconstructed by new dynamics.

Every snapshot uses the same fixed display roll(12,12), with the full 24×24 field and no state-dependent alignment. Blue RMS/black Hamming curves are ordinary H(t); orange points are instantaneous H+(t). Main RMS traces have an explicitly stated display floor of 1e-13. Measurements and summary tables retain unfloored values. The finite nonreturn example's longer observation appears only among the five conditional extensions in S22.

## Summary conventions and supplements

The 42 parameter cells each contain 16 independent replicate seeds, paired across conditions through the same archived schedules. The left map is the median of the 16 per-run mean ordinary driven RMS distances; the middle map is the mean ordinary-time fraction with exact F mask; the right map is confirmed F0 returns out of 16 after the same 4096 recovery updates. Panel(d) contains the same 42 condition summaries, colored by P, with no fitted threshold.

S20 shows all 672 individual run summaries and the archived pointwise Wilson and paired-replicate-bootstrap intervals. S21 separates ordinary and instantaneous damage, and completion from right censoring of driven episodes. S22 distinguishes common-horizon returns from alternative candidates, finite censoring and conditional extensions. Exact final F masks do not necessarily imply the original microscopic F0 state. Stationarity is a numerical criterion, not a local-stability certificate; finite nonreturn is not proven basin escape.

The eight controls are deterministic technical identity checks, not eight extra independent statistical replicates. All denominators in the primary maps remain 672 runs or 16 per condition. Conditional extensions do not increase the primary success count.

## Files and reproduction

Run `python plot_figures.py` here to regenerate the four 180mm-wide figures from figure_data.npz and the accompanying JSON files. PDF/SVG labels, masks and marks are vector; PNGs are 360dpi. Python uses two-space indentation.

prepare_data.py, invoked from the SymmetricMorpho project root, reads the original archives and prepares the plotting arrays without evaluating G. individual_runs.csv, runs.json, conditions.json, episodes.json, condition_damage.csv and snapshot_metadata.json retain every displayed summary and time convention. The full archival confidence intervals remain in conditions.json.

verification.json records independent checks of all event schedules and doses, phase summaries, damage episodes, return windows, confidence intervals, snapshot geometry and export metadata. The previous manuscript bytes are preserved; only Figure 8/S20–S22 blocks are inserted before end-document markers. The existing Figure6 size warning is retained. The human-readable Figure7 caption is preserved. After integration, delivery_verification.json and manifest.sha256 verify the installed package and manuscript PDFs. Do not automatically rerun document assembly after integration; duplicate additions are guarded against.
