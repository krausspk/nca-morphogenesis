# 1D R1 continuation, lower learning rate

User-authorized continuation of Task44 R1 from its last complete update10000, not from its best9250 weights. Additional10000 updates to20000, Adam LR0.0003 instead of0.001. Own model weights, Adam moments/steps, all four training RNG generators and global Torch CPU/CUDA RNG states are restored exactly. The new LR is set before CUDA graph capture; moment tensors are restored afterwards. Initialization capture preserves loaded weights. The initial validation must exactly match archived update10000 before any real continuation update.

All architecture, loss, batch, orientations, perturbations and validation rules remain unchanged. The parent best9250 is retained as a fallback when selecting the best validation checkpoint. The new independent final test uses64 fields and seed448100; earlier inspected test fields447100 are not reused. The32-field validation cohort446100 stays fixed.

Server:`/data/claus/private/SymmetricMorpho/45_1D_R1_Continuation`.
Project alias:`/home/claus/projects/SymmetricMorpho/45_1D_R1_Continuation`.
tmux:`nca1d45`.
Log:`training.log`; current status:`status.json`; validation table:`performance.tsv`.
Exact restoration checks:`resume_verification.json`.
Best checkpoint:`R1/best.pt`, details:`R1/best.json`.
Full optimizer/RNG checkpoints:`R1/latest.pt` every250 updates.
Final evaluation:`final_test.json`; end state:`COMPLETE.json` or `failure.json`.

Runs independently after startup, with a six-hour wall limit, no automatic restart or search. Training loss is logged every50 updates; validation every250. A STOP file requests a checkpointed graceful stop. Original Task44 files are read-only and remain unchanged. Logs stay on the server until requested. Codex does not monitor after startup verification.
