#!/bin/bash
# Usage: SRC_W=<worktree> queue.sh MISSION OUTPUT_NAME CASE... ; waits for the shared simulator lock, logs vmstat.
D=/home/aril/rai-worktrees/ys-m24-opt-20261201/experiments/ys/m24-opt-20261201
out=$2
while ! flock -n /tmp/rai-gpu-simulator.lock true; do sleep 15; done
vmstat -t 2 > $D/$out.vmstat & V=$!
$D/run_eval.sh "$@" > $D/$out.stdout 2>&1
kill $V
cat $D/$out.exit
