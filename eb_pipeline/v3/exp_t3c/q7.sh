cd /home/user/work/exp_t3c
while pgrep -f "bash q6.sh" >/dev/null; do sleep 5; done
for b in "mice1 3" "mice2 3" "mice1 0" "mice2 0"; do set -- $b; python wfg.py $1 $2 "gall,m5+o:gall,m5" > logs/wfgin_$1_$2.log 2>&1; done
echo done > logs/q7.done
