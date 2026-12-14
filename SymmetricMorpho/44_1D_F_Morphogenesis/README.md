# 1D F morphogenesis — unattended sequential experiment

Analog of the2D and4D experiments: two fresh independent models,10000 optimization updates each, no automatic restart or architecture search. All training and evaluation runs on Research-PC / Research-GPU, physical GPU1. The persistent launcher waits for the preceding2D tmux session to finish and for GPU1 to have no compute process. Queue wait is bounded to six hours; training has its separate six-hour wall limit. No Codex monitoring is needed after startup.

One scalar state per cell, four perception inputs,64 hidden ReLU neurons, two update outputs (state and unused frozen angle), one-input readout:452 trainable parameters. Organizer:+2 once on the sole state component. This preserves component amplitude, not the total organizer-vector norm of higher-dimensional experiments. Grid24×24, target F, local bounded update, fixed orientations, synchronous updates, Gaussian initialization SD0.05, balanced four poses, angular SD0/5/10° mixture0.25/0.5/0.25, loss, full128-step BPTT, Adam LR0.001, batch8 and gradient clipping1 are unchanged. No pretrained weights are loaded.

Server directory:`/data/claus/private/SymmetricMorpho/44_1D_F_Morphogenesis`.
Project alias:`/home/claus/projects/SymmetricMorpho/44_1D_F_Morphogenesis`.
Persistent tmux session:`nca1d44`.
Python:`/home/claus/projects/.venv-task35/bin/python`.

Read `training.log` for queue/start/training messages (loss every50 updates, validation every250). `status.json` is atomically updated and begins with phase queued. `performance.tsv` records validation on32 fixed fields at angular SD0/5/10° through256 cellular updates, including exact F formation by48 and uninterrupted retention through128/256. All four orientations are represented; exact masks require all576 cells correct. Best-validation checkpoints and own optimizer/RNG checkpoints are retained per run, together with full validation histories. After both runs, one independent64-field test per selected model is recorded in `final_test.json`. `COMPLETE.json` or `failure.json` records final status. Logs remain on the server until retrieved.

Weight seeds444100/444200, training445100/445200, validation446100 and test447100 are independent of earlier dimensionality experiments. No common numerical fields across dimensionalities are claimed.

Create an empty `STOP` file for a checkpointed graceful stop, or to cancel while queued. No automatic resume. tmux survives laptop disconnection but not server reboot. After the initial queue health check, Codex stops observing until explicitly asked to inspect again.
