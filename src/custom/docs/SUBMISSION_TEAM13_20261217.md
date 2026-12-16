# Team 13 submission candidate

## Run on the evaluation laptop

Use the official December 4 starter and the course Conda environment. Install this
branch's `src/custom` into the starter. At the normal entry point run
`python3 main.py --llm-web` and paste the English instruction into Streamlit.

The team's private SSH setup is in `~/.config/haic-team13/`. Use the renewed
`ai-robot-3-kubeconfig.yaml`, the course-provided Team 13 identity, and the verified
H200 host key in that private directory. The laptop uses the Kubernetes-approved
SSH proxy with the checksum-verified Linux kubectl v1.34.1. The packaged code
looks up the private SSH config locally. It starts the LLM worker when the
instruction arrives and the VLM worker when Mission 4 starts. Workers use an
authenticated SSH stdio connection and keep their respective models loaded for
the life of the worker. Runtime inference uses local model weights on H200.

The team-owned H200 directory is `~/haic-team13-submit-20261217/` and contains
Qwen2.5-1.5B-Instruct, SmolVLM-500M-Instruct, and the worker source. The Qwen and
SmolVLM workers use the Team 13 Python environment at
`~/assignment10/openpi/.venv/bin/python` (PyTorch 2.7.1+cu126 and Transformers
4.53.2). Provision the same private setup under the evaluator's user home.
Keep its kubeconfig and identity in that directory, outside the competition ZIP.

## Submission archives and clean environment

Install the private Team 13 H200 SSH configuration in the evaluator account
before launch. ROS bringup checks it during startup. The competition planner
checks again before creating a plan and reports a connection or readiness
error in Streamlit if the check fails. Both model workers use the assigned H200.

Place the custom folder from custom_13.zip in the official starter. The
official Conda setup installs the starter requirements and the custom
requirements from that folder. Then run python3 main.py --llm-web and enter
the English instruction. The separate policy_13.zip contains the seven M5
HDF5 episodes and metadata, the camera data and training source for M4's
room classifier, and M6's online-PPO training stages, logs and checkpoints. The tuning keeps those
learned artifacts unchanged.

The optimized controller uses a conservative door route into the M4 survey
corridor. M6 centres at the room exit facing west before crossing the doorway and starts
braking earlier during the blind approach to the ball.
M3 begins its first turn farther inside the public hallway and corrects
position independently of the turn on narrow waypoints.

## G1 movement

The official default gait ONNX supplies the 29-joint action. The team's external
executor constructs all 98 inputs using the goal velocity, public raw pelvis IMU,
public joint states, a gait phase and the previous output. Gravity is estimated
from the accelerometer and integrated gyro. Missions send body-frame velocity
only to `/custom/g1/cmd_vel`. The executor outputs `/g1/joint_command`.
No nonzero velocity is sent to the simulator's native velocity controller.
Stale observations and commands stop learned motion, and public respawn events
clear the controller state. Simulator stationary idle takes over after the
external joint command timeout. Mission 6's exclusive kick requests a walking
hold before sending its own joint command.

## Mission source revisions

- M1, M2 and M4 use the already-integrated runtime from team main `126ec11`.
- M3 uses the latest cliff controller `c419654`.
- M5 uses the keypose policy revision `331c62c`.
- M6 uses the keeper-aware navigation, RGB-D and learned kick runtime `c856532`,
  including its accompanying localization changes and training source.
- The starter's simulator and evaluator files match the official base `a12f99d`.

The Qwen worker interpreted the stock test instruction in 11.79 seconds from
the laptop. The SmolVLM CUDA worker returned the medical room on a recorded
640×480 camera view in 12.92 seconds from the laptop, including connection and
worker startup. The test used the renewed Team 13 credential and the separate
submission worktree.

## Default-layout trials

The official December environment, default scenario and simulator viewer were
used. The only main argument was `--llm-web`. The HTTP health check succeeded,
then the test harness sent the English instruction through the official
Streamlit request channel. A read-only ROS observer counted velocity and joint
commands throughout each run. The native `/cmd_vel` carried no nonzero commands.

| Commit | M1 | M2 | M3 | M4 | M5 | M6 | Respawns |
|---|---|---|---|---|---|---|---|
| f6c0d4c | PASS 20.32s | PASS 9.38s | FAIL 95.52s | FAIL 22.33s | PASS 32.08s | Interrupted | 1 |
| eefaa20 | PASS 20.49s | PASS 18.59s | FAIL 91.42s | FAIL 35.28s | PASS 34.19s | Interrupted | 1 |

The first two trials were interrupted after a cliff-course fall changed the
layout for later missions. M4 had no scored room assignment in either trial.
M6 executed a learned kick and continued recovery in the first trial, with a
second respawn before an official verdict. In the second trial M4 captured its
first room view before repeated rejected LiDAR poses blocked the next turn.
These trials exposed the stop transient and the drift during in-place turns.

On commit `9262e1a`, the official GUI run scored M1, M2, M4 and M5.
M4 returned the correct class names for all three rooms and entered the
classroom. The executable plan put the cliff before soccer despite a different
requested order. The cliff fell after reaching its entrance, then the referee
respawn randomized the soccer ball. The run was stopped before soccer got an
official verdict.

The H200 planner uses concise JSON first in `417631d`. An independent
H200 invocation with the exact default prompt returned
`[(1, {'goal': [15.5, 18.0]}), (2, {'color': 'green'}), 4, 5, 6, 3]`.
The simulator test uses the same requested order so a cliff fall cannot
randomize the earlier missions. The planner validates both schemas and only
passes the mission order, goal and cone color to the official runner.

| Mission | Official trial at `9262e1a` |
|---|---|
| 1 | PASS 20.55s |
| 2 | PASS 9.93s |
| 3 | FAIL 116.12s |
| 4 | PASS 111.83s |
| 5 | PASS 35.68s |
| 6 | Interrupted |

## Final default run

Runtime commit `417631d`. The compact H200 planner returned the exact order **1 → 2 → 4 → 5 → 6 → 3**. The web run reached `done` with **3/6 PASS**.

| Mission | Referee verdict | Seconds | Detail |
|---|---|---:|---|
| 1 | PASS | 20.58 | 0.09 m from the requested point. |
| 2 | PASS | 12.25 | In the green-cone target area. |
| 3 | FAIL | 73.31 | Reached the entry, lost fresh LiDAR localization while turning, and later fell. |
| 4 | FAIL | 32.66 | Stalled before reaching the survey area from the cone room. An earlier run classified 3/3 rooms and entered the classroom. |
| 5 | PASS | 33.38 | Pencil released inside the holder. |
| 6 | FAIL | 540.05 | Default ball layout. Repeated approaches stopped with the ball too close for the kick; wall recovery ended at (5.69, 4.15) at the 540 s timeout. |

Scored mission time was 712.23 s, and the Streamlit timer from the instruction was 732.0 s. The point total for the PASS results is 45 out of 100. The referee recorded no respawn during a judged mission. The simulator logged a fall about three seconds after the Mission 3 verdict, while the viewer was still open.

The ROS observer saw 31,520 external joint commands, 11,342 nonzero team velocity commands, and 0 nonzero commands on native `/cmd_vel`. The launch log reported no ground-truth odometry publisher.

Default-test instruction:

> Walk to (15.5, 18.0). Find the green cone and approach it. Deliver the pencil to the correct room. Put the desk pencil into the holder. Score a soccer goal. Cross the cliff course and exit.

Artifacts are on the team notebook under `/home/aril/rai-team13-default.3Fg4IA`, including `run.log`, `official.json`, `web-progress.json` and `ros_topics.json`. The web page reached `done`, and the owned simulator and ROS launch were then stopped to release the shared lock. Unit tests passed (197 shared plus 58 M5). The M4 rerouting and M6 braking-distance experiments remain staged separately from the verified runtime.
