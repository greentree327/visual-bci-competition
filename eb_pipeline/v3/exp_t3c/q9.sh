cd /home/user/work/exp_t3c
while pgrep -f "bash q8.sh" >/dev/null; do sleep 5; done
python final.py > logs/final.log 2>&1
VL=w4,b5,c6,c3,s5,e4 python wfg.py mice1 3 "gall" > logs/wfgv6_mice1_3.log 2>&1
VL=w4,b5,c6,c3,s5,e4 python wfg.py mice2 3 "gall" > logs/wfgv6_mice2_3.log 2>&1
echo done > logs/q9.done
