# 2D F morphogenesis — unattended training

Analog of Task42 with two state components and new independent random seeds. All training and evaluation runs on Research-PC / Research-GPU, physical GPU1. Two fresh runs of10000 updates each, sequentially; six-hour total wall limit, no automatic restart or architecture search. Codex stops observing after checking startup.

The original model has eight perception inputs,64 hidden ReLU neurons, three update outputs (two state updates plus the unused fixed-angle output), and a two-input readout:774 trainable parameters in total. The organizer adds+2 to both available components once; no extra marker component is introduced. Grid24×24, target F, local bounded update, fixed orientations, synchronous updates, Gaussian initialization SD0.05, balanced four poses, angular SD0/5/10° mixture0.25/0.5/0.25, original loss and128-step BPTT, Adam LR0.001, batch8 and gradient clipping1 are unchanged from the4D experiment. Initial models are fresh; no trained weights are loaded.

Server directory: `/data/claus/private/SymmetricMorpho/43_2D_F_Morphogenesis`.
Project alias: `/home/claus/projects/SymmetricMorpho/43_2D_F_Morphogenesis`.
tmux session: `nca2d43`.
Python: `/home/claus/projects/.venv-task35/bin/python`.

`training.log` is flushed every50 updates and every validation. `status.json` is atomically updated. `performance.tsv` appends results every250 updates on32 fixed validation fields at angular SD0/5/10°, all four orientations, through256 cellular updates. Metrics include exact F formation by48, continuous retention through128/256, final Hamming error and softIoU. All cells of the full576-cell mask must be correct.

Per-run `best.pt` and `best.json` retain the validation-selected model; `latest.pt` stores its own model, Adam and RNG states every250 updates. `validation_history.json` and individual validation NPZ files preserve the numerical histories. After both runs, the selected checkpoints receive one independent64-field final test, saved as `final_test.json`. `COMPLETE.json` or `failure.json` ends the job without automatic continuation. Logs remain on the server until explicitly retrieved.

Weight seeds434100/434200, training seeds435100/435200, validation seed436100 and test seed437100. No4D seeds are reused. The two dimensionalities use the same distributions and evaluation protocol, not identical numerical fields with different component counts.

To inspect later: `tail -n25 training.log`, `status.json`, `performance.tsv`, `R1/best.json`, `R2/best.json`. Creating an empty `STOP` file requests a checkpointed graceful stop. Resume is not automatic. tmux survives laptop disconnection, not a server reboot.
