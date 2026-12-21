#!/bin/bash
cd /home/user/work/exp_t2c
NT=1 nice -n 3 python final.py proxy mice1 ens3 > logs/fp_m1_ens3.log 2>&1
NT=1 nice -n 3 python final.py proxy mice2 ens3 > logs/fp_m2_ens3.log 2>&1
NT=1 nice -n 3 python e2.py mice1 in1 t2b > logs/e2_m1_t2b.log 2>&1
NT=1 nice -n 3 python e2.py mice2 in1 t2b > logs/e2_m2_t2b.log 2>&1
echo done > logs/q1.done
