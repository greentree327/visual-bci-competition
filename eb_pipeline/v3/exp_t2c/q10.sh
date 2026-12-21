#!/bin/bash
cd /home/user/work/exp_t2c
while [ ! -f logs/q9.done ]; do sleep 20; done
export NT=2
# ridge weight with GPU encoders (b5 view only; w4 never uses the ridge)
for w in 0.0 0.1; do for m in mice2 mice1; do WR=$w SUF=_wr$w python final.py proxy $m gpu > logs/fp_${m}_gpu_wr$w.log 2>&1; done; done
# mice2 position sensitivity: label-free fit (-1.0,1.25,-0.04) +- 0.75 px in dx
for dx in -1.75 -0.25; do
DELTA=$dx,1.25,-0.04 python final.py proxy mice2 gpu > logs/fp_mice2_gpu_d$dx.log 2>&1
HEAD=w4 DELTA=$dx,1.25,-0.04 python final.py proxy mice2 gpu > logs/fp_mice2_gpu_d${dx}_w4.log 2>&1
done
echo done > logs/q10.done
