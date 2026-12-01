#!/bin/bash
# Batch 5 (2026-12-01): two-room decision (d1262aa). Fires: rooms-1, rooms-4 (north start), from-south-m1, -b.
# Does not fire: rooms-0, 2, 3, 5, from-south-m1-c, after-cone.
D=/home/aril/rai-worktrees/ys-m24-opt-20261201/experiments/ys/m24-opt-20261201
T=/home/aril/rai-worktrees/ys-m24-tworoom-20261201
SRC_W=$T $D/queue.sh 4 tworoom_m4 rooms-0 rooms-1 rooms-2 rooms-3 rooms-4 rooms-5 from-south-m1 from-south-m1-b from-south-m1-c after-cone
SRC_W=$T $D/queue.sh 4 tworoom_m4_repeat rooms-1 rooms-4 from-south-m1 from-south-m1-b
echo BATCH5_DONE > $D/batch5.done
