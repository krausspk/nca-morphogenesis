# 4D F morphogenesis — unattended training

Two fresh independent 4D NCAs, 10000 updates each, run sequentially on Research-PC / Research-GPU, physical GPU1. Six-hour total wall limit, no automatic restart or architecture search. All training and evaluation happen on the server. No Codex monitoring or automation is needed after startup.

The original Task20 model is dimensionally adapted: four state components, 16 perception inputs, 64 hidden ReLU neurons, five update outputs (four state updates plus the unused frozen-angle output), four-input readout. The original marker now addresses all four components. Original synchronous rule, bounded update, fixed angles, target, 128-step BPTT, Adam LR0.001, batch8, gradient clipping1, early/late loss and training angular disorder mixture remain unchanged. The original CUDA-graph Trainer is reused with its state buffer changed to four components. No pretrained 16D weights are loaded.

## Server paths

- Working directory: `/data/claus/private/SymmetricMorpho/42_4D_F_Morphogenesis`
- Project alias: `/home/claus/projects/SymmetricMorpho/42_4D_F_Morphogenesis`
- Persistent tmux session: `nca4d42`
- Python: `/home/claus/projects/.venv-task35/bin/python`
- Main log: `training.log` (flushed every50 updates and each validation).
- Current machine-readable status: `status.json` (atomically replaced).
- Validation table: `performance.tsv` (every250 updates, sigma0/5/10 degrees,32 fixed fields,256 updates).
- Best checkpoints and validation histories: `R1/best.pt`, `R1/best.json`, likewise R2.
- Own optimizer/RNG checkpoints: `R1/latest.pt`, `R2/latest.pt`, every250 updates.
- Final independent64-field test: `final_test.json`, after both runs only.
- Completion/failure: `COMPLETE.json` or `failure.json`. Neither triggers an automatic continuation.

Held128/held256 means exact formation by48 and no later whole-grid mask error through128/256. Validation includes all four orientations and uses exact complete576-pixel F masks; softIoU is secondary. Best checkpoints are selected on validation, never final test data. Full validation error/IoU histories and per-orientation success are saved.

To inspect later, use SSH and read `tail -n 25 training.log`, `status.json`, `performance.tsv`, or the per-run best.json. No observer process is required. Logs stay on the server, not automatically synchronized into Dropbox.

For a graceful stop, create an empty `STOP` file in the task directory. The process saves its current model/optimizer/RNG state and stops. A resume is not automatic and should be explicitly requested. tmux survives laptop disconnection; it does not survive a server reboot.

The user explicitly requested unattended execution. After initial startup confirmation, Codex stops inspecting the job until asked again. This folder contains local source copies and launch details; the active logs are on the server.
