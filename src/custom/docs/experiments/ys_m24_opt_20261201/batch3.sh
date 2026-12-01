#!/bin/bash
# Batch 3 (2026-12-01): validate travel at the 0.6 m/s cap (dc860ab = 1661505 + TRAVEL_SPEED .60).
D=/home/aril/rai-worktrees/ys-m24-opt-20261201/experiments/ys/m24-opt-20261201
F=/home/aril/rai-worktrees/ys-m24-fast06-20261201
SRC_W=$F $D/queue.sh 4 fast06_m4_all rooms-1 rooms-2 rooms-3 rooms-4 rooms-5 after-cone
SRC_W=$F $D/queue.sh 2 fast06_m2_all order-0-blue order-0-green order-0-orange order-1-blue order-1-green order-1-orange order-2-blue order-2-green order-2-orange after-m1-blue after-m1-green after-m1-orange after-m1-south
echo BATCH3_DONE > $D/batch3.done
