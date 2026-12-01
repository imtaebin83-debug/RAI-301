#!/bin/bash
# Batch 1 (2026-12-01): transition A/B (old vs candidate) and candidate regression.
D=/home/aril/rai-worktrees/ys-m24-opt-20261201/experiments/ys/m24-opt-20261201
B=/home/aril/rai-worktrees/ys-m24-base-20261201; C=/home/aril/rai-worktrees/ys-m24-cand-20261201
SRC_W=$B $D/queue.sh 4 base_trans_m4 from-south-m1
SRC_W=$B $D/queue.sh 2 base_trans_m2 after-m1-south after-m4-south
SRC_W=$C $D/queue.sh 4 cand_trans_m4 from-south-m1
SRC_W=$C $D/queue.sh 2 cand_trans_m2 after-m1-south after-m4-south
SRC_W=$C $D/queue.sh 4 cand_m4 rooms-1 rooms-2 rooms-3 rooms-4 rooms-5 after-cone
SRC_W=$C $D/queue.sh 2 cand_m2 order-0-green order-1-blue order-1-green order-1-orange order-2-blue order-2-green order-2-orange after-m1-blue after-m1-green after-m1-orange
echo BATCH1_DONE > $D/batch1.done
