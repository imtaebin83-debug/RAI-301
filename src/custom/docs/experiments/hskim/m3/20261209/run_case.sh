#!/usr/bin/env bash
set -eo pipefail
run_case="${1:?case name required}"
eval_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$eval_dir/src"
inputs="$eval_dir/evaluation"
case "$run_case" in
  stock_entrance)
    config="$inputs/entrance.yaml"
    initial_pose=13.75,20.125,180
    scenario="$PWD/scenarios/default.yaml"
    missions=(3) ;;
  shuffled_development)
    config="$inputs/entrance.yaml"
    initial_pose=13.75,20.125,180
    scenario="$inputs/development_309.yaml"
    missions=(3) ;;
  shuffled_evaluation)
    config="$inputs/entrance.yaml"
    initial_pose=13.75,20.125,180
    scenario="$inputs/evaluation_1309.yaml"
    missions=(3) ;;
  stock_continuous)
    config="$inputs/continuous.yaml"
    initial_pose=16,11,0
    scenario="$PWD/scenarios/default.yaml"
    missions=(1 2 3) ;;
  *) printf 'Unknown case %s\n' "$run_case" >&2; exit 2 ;;
esac
run_dir=$(mktemp -d "$inputs/${run_case}_$(date +%Y%m%d-%H%M%S).XXXXXX")
printf 'CASE_DIR=%s\n' "$run_dir"
exec > >(tee -a "$run_dir/terminal.log") 2>&1
date -Is
source /home/aril/miniconda3/etc/profile.d/conda.sh
conda activate haic_rai301_v2
export HAIC_ROOT="$eval_dir"
export PYTHONPATH="$PWD:/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages"
export HAIC_INITIAL_POSE="$initial_pose" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python - <<'PY'
import os, sys
from pathlib import Path
import mission_api, referee
from custom.mission_3 import mission_3
root = Path.cwd().resolve()
assert Path(os.environ["HAIC_ROOT"]).resolve() == root.parent
assert Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]).resolve() == root
for module in mission_api, referee, mission_3:
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(root), path
    print(module.__name__, path)
print(sys.executable, os.environ.get("ROS_DISTRO"), os.environ["HAIC_INITIAL_POSE"])
PY
active="$(ps -eo pid=,comm=,args= | awk '$2 !~ /^(awk|sshd|bash|sh|timeout)$/ && $0 ~ /(python.*(main.py|run_g1_ros.py|randomized_suite|web_smoke|train.py|isaaclab)|mujoco|ros2.*bringup)/ {print $1,$2}')"
if [ -n "$active" ]; then
    printf 'Existing simulator/training process(es): %s\n' "$active"
    printf 'preflight_busy\n' > "$run_dir/exit_status"
    exit 75
fi
printf '%s\n' "bash custom/tools/run_sim.sh --headless --config $config --scenario $scenario --missions ${missions[*]} --no-wait"
touch "$run_dir/start.marker"
set +e
timeout --signal=INT --kill-after=25s 11m bash custom/tools/run_sim.sh --headless \
  --config "$config" --scenario "$scenario" --missions "${missions[@]}" --no-wait
status=$?
set -e
printf '%s\n' "$status" > "$run_dir/exit_status"
find "$PWD/results" -maxdepth 1 -type f -name 'run_*.json' -newer "$run_dir/start.marker" -print | tee "$run_dir/referee_files.txt"
while IFS= read -r file; do
    cp "$file" "$run_dir/"
done < "$run_dir/referee_files.txt"
printf 'Finished %s at %s with wrapper exit %s\n' "$run_case" "$(date -Is)" "$status"
exit "$status"
