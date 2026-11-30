#!/bin/bash
# Usage: queue.sh OUTPUT_NAME CASE... ; waits for the shared simulator lock to be free, then runs run_eval.sh with a CPU log.
D=/home/aril/rai-worktrees/ys-m4-opt-20261130/experiments/ys/m4-opt-20261130
out=$1
while ! flock -n /tmp/rai-gpu-simulator.lock true; do sleep 15; done
vmstat -t 2 > $D/$out.vmstat & V=$!
$D/run_eval.sh "$@" > $D/$out.stdout 2>&1
kill $V
cat $D/$out.exit
