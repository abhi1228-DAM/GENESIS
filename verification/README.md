# GENESIS verified autonomy experiment (v0.4 development)

This simulated research experiment evaluates the v0.3 trained checkpoint without
changing the browser or overwriting its weights. No physical hardware interface.

From the repository root, activate the Physical AI environment and run:
```bash
node verification/test.js
python verification/run.py
```
If the saved checkpoint is missing, first run `python learning/train.py --backend torch --device mps`.
The evaluation uses the checkpoint in learning/runs/model.npz by default. The results
file records its SHA-256. Reference results included here are from the NumPy CPU
checkpoint (seed 42, 1,200 training episodes, 100 epochs), not the owner's MPS checkpoint.

Protocol: start with six fixed noisy calibration observations, then execute two
independent verification probes. If either measured endpoint error exceeds 5 mm,
collect six additional calibration observations, fit a ridge residual model with
first, third and fifth harmonic features, and execute two separate verification probes.
If a second check fails, abstain. Total budget is 8 or 16 probes, not 6 as in v0.3.
Initial verification samples are not used for the fit. All measurement noise uses
the original simulator's +/-1.5 mm per-axis bound, with independent seeded draws
for verification and fallback. Hidden plant truth is used only to generate simulated
measurements and score tasks, never to select the action or gate outcome.

Test on 200 layouts per condition, seeds 70000–70199 (distinct from v0.3 training
and testing). Third harmonic is new to the neural checkpoint but explicitly modeled
by the fallback. Seventh harmonic is an additional simulator stress function not
represented in the fallback: a fixed 0.075 rad sine/cosine term added to the standard
plant. Success is all six endpoints within 10 simulated mm. The 5 mm gate and probe
locations are engineering choices, not statistically calibrated confidence bounds.
The gate can and does miss task failures after fallback; never use it as a physical
robot safety guarantee.

CPU reference: standard 200/200 solved; fifth 196/200; third 196/200; seventh
2/200. Fifth triggers unnecessary recalibration on 199/200 baseline-successful
tasks and abstains 4 times. Seventh abstains 175 times but executes 23 failed tasks.
This is not a general robustness guarantee; the targeted fallback and additional
probes explain much of the gain. Future work: equal-budget ungated controls,
validation of thresholds on separate calibration seeds, randomized stress families,
and a fresh confirmatory evaluation with uncertainty intervals.

AI-assisted implementation. The repository owner should review the code and run
the experiment on their own checkpoint before claiming results from their hardware.
