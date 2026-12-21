#!/bin/bash
cd /home/user/work/exp_t2c
for m in mice1 mice2; do
NT=1 nice -n 3 python final.py proxy $m gpu > logs/fp_${m}_gpu.log 2>&1
HEAD=w4 NT=1 nice -n 3 python final.py proxy $m gpu > logs/fp_${m}_gpu_w4.log 2>&1
NT=1 nice -n 3 python comb.py $m gpu > logs/comb_${m}_gpu.log 2>&1
done
for m in mice1 mice2; do
NT=1 nice -n 3 python final.py real $m gpu > logs/fr_${m}_gpu.log 2>&1
HEAD=w4 NT=1 nice -n 3 python final.py real $m gpu > logs/fr_${m}_gpu_w4.log 2>&1
done
echo done > logs/q7.done
