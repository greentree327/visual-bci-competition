#!/bin/bash
cd /home/user/work/exp_t2b/verify
NT=1 python v.py real mice2 noperm > real_m2_noperm.log 2>&1
NT=1 python v.py real mice1 > real_m1_perm.log 2>&1
NT=1 python v.py st mice1 3 blind2 > st_m1_blind2.log 2>&1
NT=1 python v.py st mice2 3 blind2 > st_m2_blind2.log 2>&1
NT=1 python ocf.py 2.0 1200 p_mice1_3_blind3.npz /home/user/work/exp_t2b/proxy_mice1_s2.npz /home/user/work/exp_t2b/t2s_mice1_3_lf3.npz > ocf1200_m1.log 2>&1
NT=1 python ocf.py 1.5 1200 p_mice2_3_blind3.npz /home/user/work/exp_t2b/proxy_mice2_s4.npz /home/user/work/exp_t2b/proxy_mice2_s3.npz > ocf1200_m2.log 2>&1
echo done > q4.done
