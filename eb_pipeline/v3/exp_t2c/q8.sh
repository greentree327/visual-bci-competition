#!/bin/bash
cd /home/user/work/exp_t2c
export NT=2
python comb.py mice1 gpu > logs/comb_mice1_gpu.log 2>&1
python final.py proxy mice2 gpu > logs/fp_mice2_gpu.log 2>&1
HEAD=w4 python final.py proxy mice2 gpu > logs/fp_mice2_gpu_w4.log 2>&1
python comb.py mice2 gpu > logs/comb_mice2_gpu.log 2>&1
for m in mice1 mice2; do
python final.py real $m gpu > logs/fr_${m}_gpu.log 2>&1
HEAD=w4 python final.py real $m gpu > logs/fr_${m}_gpu_w4.log 2>&1
done
echo done > logs/q8.done
