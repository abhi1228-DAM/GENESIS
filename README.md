# GENESIS v0.1.0 — Robot transfer lab
Independent prototype for Abhilash B. Generated with AI assistance. No external dependencies. Open GENESIS.html locally. For source changes, run node build.js and node smoke.js in this folder using Node.js 24. The build recreates the HTML, preview.svg and benchmark.json. The smoke test uses simulated browser controls.

## Show it in one minute
Leave layout 42 selected. Choose Copy angles, then Play transfer. The short arm misses. Choose Learned correction and play again. Scrub to inspect the two endpoints at each integer step. Switch to Unmodelled distortion. Ask a judge to choose a new layout or a different ordering. Export one trial for inspection. All scores are computed before playback, which shows a synchronized replay. Colors indicate block identity, rings mark the desired slots and crosses indicate misses.

## What transfers
The teacher generates one scripted demonstration from the user's choice of slots. Its six joint poses are the source of the student's tool targets. Both bases use the same known coordinate system. Forward kinematics converts each teacher pose to a point, then analytic inverse kinematics gives nominal student commands. The student estimates its own motor response using separate calibration observations. It does not infer intent, recognize objects from pixels or train a neural network. Its learned parameters model the student's joint errors, not the sorting rule.

Two rigid links move in a plane. The hidden simulated response adds a residual to each command. The student fits each residual against [1, sin(shoulder), cos(elbow)] using recursive least squares with initial covariance 1000 I. Observations are tool positions with independent uniform noise within ±1.5 mm per axis. Six fixed calibration poses are separate from task targets. Six iterations approximately invert the fitted response. The constant-offset baseline averages joint errors on the same probes. The distortion condition adds higher-frequency joint terms outside the fitted family.

## Evidence and limits
Run the paired benchmark in the browser. Seeds 10000–10199 vary layouts and response coefficients. Each condition uses the same scenes for all four methods, cycling three orders. A block requires both endpoints within 10 simulated mm. Only three successful blocks count as a complete task. Mean error includes planned placements even after a failed pickup. Endpoint replay ignores collisions, gripper dynamics, inertia, camera errors and path feasibility. Simulated lengths and errors are illustrative. Standard-mode results are optimistic because the simulator matches the model family. These development trials are not independent physical validation.

## Next experiment
Add an adaptive choice of calibration poses, then compare with the current six fixed probes under a matched observation budget on fresh unseen seeds. Count full-task successes, calibration cost and failures. After validation, add a ROS 2 and Gazebo adapter. The future miniature physical teaching robot is separate from this simulation.

## Sponsor pilot
Ask a university lab for mentor time and supervised access to two existing educational arms of different dimensions. Offer a reproducible comparison of transfer methods and a short failure report. No funding or endorsement is assumed. Disclose this existing prototype and AI assistance when checking event eligibility. Do not submit it as newly built at a from-scratch event.
