#!/bin/bash
# Usage: SRC_W=<pinned worktree> run_eval.sh MISSION(2|4) OUTPUT_NAME CASE...
# Runs official cases from that worktree's custom/mission_N/evaluate.py; outputs go to this folder.
D=/home/aril/rai-worktrees/ys-m24-opt-20261201/experiments/ys/m24-opt-20261201
W=${SRC_W:?set SRC_W to a pinned worktree}
mission=$1; out=$2; shift 2
source /opt/ros/humble/setup.bash
source /home/aril/miniconda3/etc/profile.d/conda.sh
conda activate haic_rai301_v2
cd $W/src
export HAIC_ROOT=$W PYTHONPATH=$PWD:${PYTHONPATH:-} MLSPACES_ASSETS_DIR=$W/src/environment/models/assets/molmo
export PYTHONDONTWRITEBYTECODE=1 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=95 YS_EVAL_ROS_DOMAIN_ID=95 MUJOCO_GL=egl
export HAIC_MAP_CORRECTION=0 HAIC_VLM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
args=(); for c in "$@"; do args+=(--case "$c"); done
python custom/mission_$mission/evaluate.py --run "${args[@]}" --output $D/$out
echo "exit $?" > $D/$out.exit
