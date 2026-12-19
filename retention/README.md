# GENESIS knowledge retention (v0.5.1 development)

A simulation-only conservative update experiment. Original v0.3 checkpoint is immutable.
Train separate copies from the original (third and seventh specialists), route using
only the six noisy calibration observations, then promote a specialist only if the
validation policy passes. Unknown or low-confidence contexts continue using the base.
Rejected candidates are not persisted in the active model bank; accepted specialists
are stored with the frozen base and router parameters in separate checkpoints.
No real robot, no runtime rollback after deployment, and no claim of safety.

From the repository root with the physical-ai environment active:
```bash
python retention/test.py
python retention/run.py --backend torch --device mps
```
CPU fallback: python retention/run.py --backend numpy
Requires v0.5 and its existing v0.3 checkpoint learning/runs/model.npz.
Results are written to learning/runs/retention-results.json and model banks retention-<seed>.npz.

Train on the same v0.5 simulation experience stream (200 scenes per known condition,
six calibration + six exploratory observations each). Specialists are independent
full copies, fine-tuned only on their corresponding condition for 240 Adam updates
each. A five-nearest-neighbor classifier over 12 normalized noisy calibration residuals
uses known training condition labels; requires >=4 neighbors in agreement and nearest
distance within a training-only threshold (95th percentile of same-class nearest
distances). Route only to third/seventh specialists. This is supervised routing of
known modeled disturbances rather than discovery of arbitrary new dynamics.
The base and routed policies use identical inference measurement budgets: six
calibration and two independent noisy verification probes, 5 mm maximum error.
Neither task endpoint errors nor hidden plant parameters enter routing or the gate.
The verifier is the v0.4 initial check only, not the extra-probe fallback.
Validation promotion uses simulated task scoring, not online hidden truth: no reduction
in ungated or verified solved counts in any of four known validation conditions, no
increase in failed executions, and strict improvement in total ungated solved count.
This threshold is intentionally conservative and zero validation failures is not a
statistical guarantee. Validation: 100 layouts per known condition (90000–90099).
Final test: 120 layouts per five conditions (92000–92119); ninth is excluded from
training and validation. Three optimization seeds (73,74,75) share the same data and
source checkpoint; do not treat them as independent scene samples. Test results do not
select candidates; do not tune on these same test scenes for a confirmatory claim.

CPU reference: all six candidates rejected. Third specialists solve 75, 81, 66 of
100 third validation tasks ungated, but introduce 16, 9, 22 failed gated executions,
respectively. Seventh specialists solve zero validation tasks. On final test per seed,
frozen and retained policy both solve 240/600 ungated; both execute 135 verified-success
tasks, abstain on 465, and have zero observed failed executions. All 120 standard and
120 fifth ungated successes are retained; the conservative gate abstains on 105 of
120 fifth tasks. No improved task capability was promoted. Zero observed failures
does not imply zero risk. MPS has not been tested in the workspace.

AI-assisted code: review and validate your own run before reporting hardware results.
