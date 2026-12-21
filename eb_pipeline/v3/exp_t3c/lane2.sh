#!/bin/bash
# wait for the running r3 fold-0 model, then train more all-char repeat-3-blind models (seed 1 at 60 epochs, seed 2 at 30)
cd /home/user/work/exp_t3c
while pgrep -f "cnn3.py 0 0 30 r3" >/dev/null; do sleep 10; done
REPSKIP=3 NT=1 ARCH=a CH=48 STN=1 TLR=10 DW=0.3 T1X=2 python cnn3.py -1 1 60 r3e60 > logs/r3e60_f-1_s1.log 2>&1
REPSKIP=3 NT=1 ARCH=a CH=48 STN=1 TLR=10 DW=0.3 T1X=2 python cnn3.py -1 2 30 r3 > logs/r3_f-1_s2.log 2>&1
