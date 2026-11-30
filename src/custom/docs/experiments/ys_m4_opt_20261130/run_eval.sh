#!/bin/bash
# Usage: [SRC_W=worktree] run_eval.sh OUTPUT_NAME CASE... ; runs official mission 4 cases on this worktree under the GPU lock.
W=${SRC_W:-/home/aril/rai-worktrees/ys-m4-opt-20261130}
D=/home/aril/rai-worktrees/ys-m4-opt-20261130/experiments/ys/m4-opt-20261130
out=$1; shift
source /opt/ros/humble/setup.bash
source /home/aril/miniconda3/etc/profile.d/conda.sh
conda activate haic_rai301_v2
cd $W/src
export HAIC_ROOT=$W PYTHONPATH=$PWD:${PYTHONPATH:-} MLSPACES_ASSETS_DIR=$W/src/environment/models/assets/molmo
export PYTHONDONTWRITEBYTECODE=1 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=95 YS_EVAL_ROS_DOMAIN_ID=95 MUJOCO_GL=egl
export HAIC_MAP_CORRECTION=0 HAIC_VLM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
args=(); for c in "$@"; do args+=(--case "$c"); done
python custom/mission_4/evaluate.py --run "${args[@]}" --output $D/$out
echo "exit $?" > $D/$out.exit
