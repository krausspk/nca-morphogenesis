# Reduced cellular state dimensionality — Figure S24

This supplement-only scientific addition uses the completed Tasks42–45 archives. Main paper changes are limited to one red todo paragraph in Architecture; the16D reference, abstract, all eight main figures and existing captions/text remain byte-preserved. The supplement gains one short subsection and one two-panel Figure S24. No new NCA update, training, dimensional search, spectrum or dynamical test was run.

## Sources and independent verification

42_4D_F_Morphogenesis,43_2D_F_Morphogenesis,44_1D_F_Morphogenesis,45_1D_R1_Continuation were downloaded from the Research-PC private data mount. final_test.json, selected best.pt/best.json, original source code/plans, independent-test NPZs and every saved validation error history are included in those project folders. prepare_data.py independently reconstructs all formation, continuous-retention, endpoint and orientation-specific outcomes from every update0..256; verifies287 validation checkpoints and all7 final tests; recomputes validation checkpoint selection; checks the exact continuation starting checkpoint and code hashes. audit_server.py reads model tensors on CPU and checks parameter counts and archived test pose/position balance and pairing. It performs no NCA evolution.

The seven rows remain separate, not an independent pooled n128. R1+ is the same1D R1 with another10000 training updates atLR0.0003; it uses fresh test seed448100. Initial D1/2/4 experiments use separate seed sets and10000 updates per run. Success means exact full576-cell target formation by48 and no subsequent error through256. Formation and final correctness are distinct. Fixed orientations are extra local parameters. Organizer amplitude remains+2 per available marked component, so total impulse norm2sqrt(min(D,4)) and network size change with D.

Parameter counts include readout and the disabled angle-output parameters: D16/4/2/1 gives5282/1418/774/452. The unspecified1D R2 selected checkpoint in the brief is verified as500. All stated success counts and rounded continuation endpoint errors agree with the brief. verification.json, results.json/CSV and provenance.json retain exact counts, selections and source hashes.

## Technical limit

At audit time the server reported an NVIDIA driver/library mismatch (NVML580.196; CUDA initialization unavailable). No system changes or restarts were attempted. The initial proposed RNG regeneration could not run. The audit was completed using CPU reads of the existing archives, original RNG seeds/code, and saved pose/organizer-position arrays. Full initial test fields were not archived, so their values could not be independently regenerated or compared during this task. Initial-field pairing follows the verified generation code and consistent archived pose/position data; it is not claimed to be a fresh bitwise full-field replay. Original experiment files were not modified on the server. Optional snapshot masks were omitted because no complete binary masks were archived and new simulations were forbidden.

## Reproduction

Run prepare_data.py, then plot_figure.py to regenerate one180mm vector PDF/SVG and360dpi PNG. All plotted arrays are in figure_data.npz; no model evaluation is needed. Scripts use two-space indentation. The scientific audits are read-only with respect to source experiment archives. assemble_documents.py stages additive review copies and source/PDF backups before installation; do not rerun it after integration. The current LaTeX class and bibliography are retained.

The user brief is C:/Users/Claus/Desktop/MG1_Low_Dimensional_NCA_Supplement_Codex.pdf. It is an instruction document, not empirical data. The request authorizes integration. Numerical stationarity, local stability, dynamical diversity, alternative attractors and homeostasis of low-D models were not established by these experiments. No universal minimum dimension or success probability is inferred.
