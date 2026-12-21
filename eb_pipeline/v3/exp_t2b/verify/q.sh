#!/bin/bash
cd /home/user/work/exp_t2b/verify
NT=1 python v.py real mice2 > real_m2_perm.log 2>&1
NT=1 python v.py real mice2 noperm > real_m2_noperm.log 2>&1
NT=1 python v.py st mice1 3 blind3 > st_m1.log 2>&1
NT=1 python v.py real mice1 initonly > real_m1_init.log 2>&1
NT=1 python v.py real mice1 initonly noperm > real_m1_init_noperm.log 2>&1
NT=1 python ocf.py 1.5 300 p_mice2_3_blind3.npz > ocf_m2.log 2>&1
NT=1 python ocf.py 2.0 300 p_mice1_3_blind3.npz /home/user/work/exp_t2b/proxy_mice1_s2.npz > ocf_m1.log 2>&1
