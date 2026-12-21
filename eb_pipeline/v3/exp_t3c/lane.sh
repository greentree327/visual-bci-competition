#!/bin/bash
# usage: lane.sh TAG SEED EPOCHS REPSKIP fold fold ...
cd /home/user/work/exp_t3c; tag=$1; seed=$2; ep=$3; rs=$4; shift 4
for f in "$@"; do
  REPSKIP=$rs NT=1 ARCH=a CH=48 STN=1 TLR=10 DW=0.3 T1X=2 python cnn3.py $f $seed $ep $tag > logs/${tag}_f${f}_s${seed}.log 2>&1
done
