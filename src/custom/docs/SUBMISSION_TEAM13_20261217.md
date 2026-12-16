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
