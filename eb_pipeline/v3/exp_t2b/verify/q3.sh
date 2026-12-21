#!/bin/bash
cd /home/user/work/exp_t2b/verify
while pgrep -f "q.sh" > /dev/null; do sleep 10; done
NT=1 python v.py real mice2 noperm > real_m2_noperm.log 2>&1
