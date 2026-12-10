#!/usr/bin/env bash
set -eo pipefail
eval_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
source /home/aril/miniconda3/etc/profile.d/conda.sh
conda activate haic_rai301_v2
source "/home/aril/rai-worktrees/hskim-nvidia-580.178.04.aAtsM4/use_isolated_nvidia.sh"
cd "$eval_dir/src"
export HAIC_ROOT="$eval_dir"
export PYTHONPATH="$PWD:/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages"
export ROS_DOMAIN_ID=146 ROS_LOCALHOST_ONLY=1 HAIC_MAP_CORRECTION=0 HAIC_INITIAL_POSE=16,11,0
export HAIC_REQUIRE_LLM=1 HAIC_VLM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1 STREAMLIT_SERVER_ADDRESS=127.0.0.1
export HAIC_LOCALIZATION_TRACE="$eval_dir/evaluation/pose_trace_$(date +%Y%m%d-%H%M%S).jsonl"
unset HAIC_LLM_BASE_URL HAIC_LLM_API_KEY HAIC_LLM_MODEL HAIC_VLM_BASE_URL HAIC_VLM_API_KEY HAIC_VLM_MODEL
exec flock -n -E 75 /tmp/rai-gpu-simulator.lock python "$eval_dir/evaluation/final_web_case.py"
