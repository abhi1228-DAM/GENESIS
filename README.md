# GENESIS Robotics · v0.2.0

Can a shorter robot arm reproduce a longer arm's demonstration using six calibration moves? This offline, AI-assisted research prototype compares six methods for planar pick-and-place transfer.

![GENESIS transfer preview](preview.svg)

## Run
Open GENESIS.html locally. No server or install needed. Choose Fifth-harmonic distortion and six poses. Play Original correction, then Adaptive calibration. Expand Calibration readings to see the chosen locations. Try Unseen third harmonic to expose the main limitation. Change the order and layout, scrub through the animation or export the trial as JSON. Scores are computed before replay.

## Reproduce
With Node.js 24 run `node build.js`, `node smoke.js` and `node test.js`. No npm packages required. Build regenerates the HTML, SVG preview and benchmark.json. The browser test uses a mock DOM. The benchmark button uses a fixed six poses and 200 layouts per condition regardless of demo controls.

## Paired simulation results
Complete tasks / 200, six probes for calibrated methods. Seeds 50000–50199 cycle three block orders. A task passes when all six pick and place endpoints land within 10 simulated mm. Each method sees the same layouts and indexed noise. The JSON field stress is false for standard, true for fifth harmonic and 2 for third harmonic.

|Method|Standard|Fifth harmonic|Unseen third harmonic|
|---|---:|---:|---:|
|Copy angles|0|0|0|
|Known geometry|18|16|0|
|Constant bias|39|24|0|
|Original correction|200|25|8|
|Expanded, fixed poses|200|200|3|
|Expanded, adaptive poses|200|200|6|

The original model also scored 30/200 on fifth-harmonic layouts in the old v0.1 set (seeds 10000–10199). Compare methods on matching seeds only. The expanded fixed and adaptive models both solved all matched fifth-harmonic cases. The improvement in completion over the original cannot be attributed to adaptive selection alone. Mean endpoint error decreased from 1.544 to 1.212 simulated mm with adaptive selection on that condition. The unfamiliar third harmonic breaks both approaches. Next experiment: reserve independent verification poses and abstain when predictions disagree with measurements.

## How it works
The demonstration is a scripted sequence of six teacher joint poses from the selected ordering. Forward kinematics recovers tool goals. Inverse kinematics accounts for the student's different link lengths. The student sees its own calibration tool positions with ±1.5 mm independent uniform measurement noise per axis. It estimates joint error by recursive least squares. The original features are 1, sin(a), cos(b). The expanded models add sin(5a), cos(5b) to match the known simulator distortion. The active planner scores 42 candidate poses by expected reduction of parameter uncertainty projected onto the six current task commands. It updates after each observation. The two expanded methods share the same prior, features and inverse solver. The fixed baseline has its own predefined six poses.

This is a kinematic benchmark with ideal grasping, known link lengths and a shared coordinate system. No neural policy, human video recognition, motor physics, collision checking or physical robot. The estimated weights describe motor errors. The demonstration provides the sorting sequence. Disclose prior work and AI assistance when entering competitions.
