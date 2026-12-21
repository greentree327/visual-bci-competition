#!/bin/bash
cd /home/user/work/exp_t2c
while [ ! -f logs/q8.done ]; do sleep 20; done
export NT=2
rm -f proxy_mice1_s4_gpu_w4.npz
HEAD=w4 python final.py proxy mice1 gpu > logs/fp_mice1_gpu_w4b.log 2>&1
python comb.py mice1 gpu > logs/comb_mice1_gpu.log 2>&1
echo done > logs/q9.done
