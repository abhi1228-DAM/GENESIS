# GENESIS continual intelligence (v0.5 development)

Simulation-only neural adaptation using noisy observed joint measurements, not inverse-oracle
labels or a physical robot connection. Original v0.3 model and v0.4 verification are preserved.
From the repository root after activating the existing Physical AI environment:
```bash
node continual/test.js
python continual/run.py --backend torch --device mps
python continual/report.py
open learning/runs/continual-report.html
```
NumPy CPU fallback: python continual/run.py --backend numpy
If the original checkpoint is absent, train learning/train.py first.

Protocol: clone the checkpoint for a frozen control, sequential fine-tuning and replay.
Four sequential exposure stages: standard, fifth, third, seventh. Each has 200 distinct
simulated scenes (seeds 200000+k*10000 through +199 for stage k). Each scene supplies six
fixed calibration measurements plus six random independent command/observed-position
pairs. No oracle labels: noisy measured angles serve as inverse goals and the command minus
measured angles is the target correction. No data from evaluation scenes updates weights.
The two adapted policies receive the same observations and perform the same 240 Adam
updates per stage with batch size 64, learning rate 0.0005, and optimizer reset at each stage.
Sequential uses only current-stage observations; replay replaces half the current batch
with observations drawn from a balanced bounded memory of up to 256 examples per
previous stage. It therefore sees fewer current-stage samples per update. The historical
buffer is sampled from newly collected stream data, not the original pretraining corpus.
Normalization is frozen from v0.3. Checkpoints are stored separately from the original.

Evaluate on 120 scenes per condition (seeds 83000–83119) after each stage, without
verification or abstention so the comparison isolates learning. Ninth harmonic is
never seen during training. The seventh and ninth plant add a fixed 0.075-radian
sine/cosine term of the corresponding order to standard distortion. A task passes if
all six endpoints are within 10 simulated mm. These are modeled conditions, not hardware.
The report shows all stages, including learning and forgetting. Do not tune using these
exploratory eval scenes and then call them a fresh confirmatory holdout.

CPU reference endpoint task counts, final stage (standard/fifth/third/seventh/ninth):
frozen 120/120/0/0/0; sequential 0/33/0/4/0; replay 112/74/52/16/0.
Replay beats sequential overall (254 vs 37 of 600) but still forgets, and only modestly
beats the frozen checkpoint (240 of 600). There is no ninth-harmonic transfer.
The MPS training backend is implemented but not validated in the workspace.
The independent v0.4 gate is not automatically applied to these updated models;
future work needs integrated evaluation and fresh random stress families.
AI-assisted implementation; owner should review and validate on their own Mac.
