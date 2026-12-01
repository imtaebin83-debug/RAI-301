#!/bin/bash
# Batch 2 (2026-12-01): candidate 2 (1661505) Mission 2 coverage; 0.6 m/s probe (dc860ab).
D=/home/aril/rai-worktrees/ys-m24-opt-20261201/experiments/ys/m24-opt-20261201
C2=/home/aril/rai-worktrees/ys-m24-cand2-20261201; F=/home/aril/rai-worktrees/ys-m24-fast06-20261201
SRC_W=$C2 $D/queue.sh 2 cand2_m2 order-0-blue order-0-green order-0-orange order-1-blue order-1-green order-1-orange order-2-blue order-2-green order-2-orange after-m1-blue after-m1-green after-m1-orange after-m1-south after-m4-south
SRC_W=$F $D/queue.sh 4 fast06_m4 rooms-0 from-south-m1
SRC_W=$F $D/queue.sh 2 fast06_m2 after-m4-south
echo BATCH2_DONE > $D/batch2.done
