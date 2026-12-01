#!/bin/bash
# Batch 4 (2026-12-01): full six-mission chain on the final commit 5f35632 (case of the 11/27 6/6 run).
D=/home/aril/rai-worktrees/ys-m24-opt-20261201/experiments/ys/m24-opt-20261201
W=/home/aril/rai-worktrees/ys-m24-final-20261201
while ! flock -n /tmp/rai-gpu-simulator.lock true; do sleep 15; done
vmstat -t 2 > $D/six.vmstat & V=$!
source /opt/ros/humble/setup.bash
source /home/aril/miniconda3/etc/profile.d/conda.sh
conda activate haic_rai301_v2
cd $W/src
export HAIC_ROOT=$W PYTHONPATH=$PWD:${PYTHONPATH:-} MLSPACES_ASSETS_DIR=$W/src/environment/models/assets/molmo
export PYTHONDONTWRITEBYTECODE=1 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=95 YS_EVAL_ROS_DOMAIN_ID=95 MUJOCO_GL=egl
export HAIC_MAP_CORRECTION=0 HAIC_VLM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m custom.testing.all_missions --run --case all-six-blue --output $D/six > $D/six.stdout 2>&1
echo "exit $?" > $D/six.exit
kill $V
echo BATCH4_DONE > $D/batch4.done
