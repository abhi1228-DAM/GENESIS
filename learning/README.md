# Neural calibration experiment (v0.3 development)

Run from GENESIS with the existing Physical AI environment activated:
```bash
python learning/train.py --backend torch --device auto
```
Use `--backend numpy` for a CPU-only reproducible fallback (requires NumPy).
No external API or hardware connection. Output is in learning/runs/ (ignored by Git).

The model learns a mapping from six noisy fixed calibration readings and a target joint
pose to a two-joint correction. A 26→96→64→2 MLP is trained with supervised labels
from simulator-oracle inverse commands. During evaluation, it receives only calibration
observations and the desired joint pose; the true simulator is used to score endpoints,
not to choose commands. Save/reload the numerical model before scoring.

Training uses standard and fifth-harmonic scenes, seeds 100000 onward. Evaluation uses
200 paired scenes per condition, seeds 50000–50199, with the original fixed and active
models. Third-harmonic distortion is excluded from training. Success means all six
endpoints are within 10 simulated mm. This is not reinforcement learning, a world model,
or a physical robot controller. The neural model uses substantial simulator pretraining,
while the comparison methods do not. Report that difference and report failures as well
as successes. Repeated tuning on these test seeds would invalidate a final held-out test;
reserve new seeds for later confirmatory experiments.

The original browser simulator is unchanged. This is a separate command-line research
experiment; dashboard integration and abstention on unfamiliar distortions remain future work.

A reference NumPy CPU result is included in reference-numpy-results.json. It solved 200/200
standard and 200/200 fifth-harmonic tests, but 0/200 unseen third-harmonic tests. The active
baseline solved 6/200 unseen tests. This model is not a robustness improvement on that
condition. The PyTorch/MPS backend still needs to be validated on the Mac.
