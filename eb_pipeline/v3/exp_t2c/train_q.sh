#!/bin/bash
# cross-fitted (5 char folds) session-4-blind ENC2 models, sequential, 1 thread
cd /home/user/work/exp_t2c
for f in 0 1 2 3 4; do
  [ -f models/nos4cf_f${f}_s0.pt ] || NT=1 ARCH=a CH=48 STN=1 TLR=10 DW=0.3 T1X=2 SKIP=3 nice -n 5 python cnn2.py $f 0 30 nos4cf > logs/nos4cf_f${f}_s0.log 2>&1
done
echo done > logs/train_q.done
