cd /home/user/work/exp_t3c
while pgrep -f "p2.py" >/dev/null; do sleep 5; done
python wf.py mice1 > logs/wf_mice1.log 2>&1; python wf.py mice2 > logs/wf_mice2.log 2>&1
python p2.py mice1 0 k+kh+i:r3_0 > logs/p2_mice1_0.log 2>&1; python p2.py mice2 0 k+kh+i:r3_0 > logs/p2_mice2_0.log 2>&1
