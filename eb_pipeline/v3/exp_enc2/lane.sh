#!/bin/bash
# usage: lane.sh TAG SEED EPOCHS fold fold ...   (production config)
cd /home/user/work/exp_enc2; tag=$1; seed=$2; ep=$3; shift 3
for f in "$@"; do
  NT=1 ARCH=${ARCH:-a} CH=${CH:-48} STN=1 TLR=10 DW=0.3 T1X=${T1X:-2} python cnn2.py $f $seed $ep $tag > logs/${tag}_f${f}_s${seed}.log 2>&1
done
