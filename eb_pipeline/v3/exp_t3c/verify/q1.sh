cd /home/user/work/exp_t3c/verify
while pgrep -f "v1_deliv.py" >/dev/null; do sleep 5; done
python v3_wfg.py mice1 3 3 > w_mice1_3_3.log 2>&1
python v3_wfg.py mice2 2 1 > w_mice2_2_1.log 2>&1
python v3_wfg.py mice1 1 0 > w_mice1_1_0.log 2>&1
python v2_refinal.py mice2 > v2_mice2.log 2>&1
python v3_wfg.py mice2 1 0 > w_mice2_1_0.log 2>&1
python v3_wfg.py mice1 2 1 > w_mice1_2_1.log 2>&1
python v2_refinal.py mice1 > v2_mice1.log 2>&1
python v3_wfg.py mice1 3 0 > w_mice1_3_0.log 2>&1
python v3_wfg.py mice2 3 0 > w_mice2_3_0.log 2>&1
echo done > q1.done
