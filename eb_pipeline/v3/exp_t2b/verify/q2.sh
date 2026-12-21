#!/bin/bash
cd /home/user/work/exp_t2b/verify
while pgrep -f "q.sh" > /dev/null; do sleep 10; done
NT=1 python ocf.py 2.0 300 /home/user/work/exp_t2b/t2s_mice1_3_lf3.npz /home/user/work/exp_t2b/proxy_mice1_s2.npz > ocf_m1.log 2>&1
NT=1 python ocf.py 1.5 300 /home/user/work/exp_t2b/proxy_mice2_s4.npz > ocf_m2.log 2>&1
