#!/bin/bash
cd /home/user/work/exp_t2c
while pgrep -f "evalp.py proxy_mice2_s4_ens3.npz" > /dev/null; do sleep 15; done
HEAD=w4 NT=1 nice -n 3 python final.py proxy mice2 ens3 > logs/fp_m2_ens3_w4.log 2>&1
NT=1 nice -n 3 python comb.py mice2 ens3 > logs/comb_m2.log 2>&1
HEAD=w4 NT=1 nice -n 3 python final.py real mice1 ens3 > logs/fr_m1_ens3_w4.log 2>&1
HEAD=w4 NT=1 nice -n 3 python final.py real mice2 ens3 > logs/fr_m2_ens3_w4.log 2>&1
NT=1 nice -n 3 python evalp.py proxy_mice1_s4_ens3_2v.npz 400 > logs/evalp_m1_2v.log 2>&1
NT=1 nice -n 3 python evalp.py proxy_mice2_s4_ens3_2v.npz 400 > logs/evalp_m2_2v.log 2>&1
NT=1 nice -n 3 python e4.py mice1 ens3 res > logs/e4_m1_res.log 2>&1
NT=1 nice -n 3 python e4.py mice2 ens3 res > logs/e4_m2_res.log 2>&1
NT=1 nice -n 3 python e2.py mice1 in1 t2b > logs/e2_m1_t2b.log 2>&1
NT=1 nice -n 3 python e2.py mice2 in1 t2b > logs/e2_m2_t2b.log 2>&1
NT=1 nice -n 3 python e4.py mice1 ens3 delta > logs/e4_m1_delta.log 2>&1
NT=1 nice -n 3 python e4.py mice2 ens3 delta > logs/e4_m2_delta.log 2>&1
echo done > logs/q6.done
