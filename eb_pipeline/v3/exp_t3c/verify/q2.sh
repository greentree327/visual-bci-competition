cd /home/user/work/exp_t3c/verify
while pgrep -f "bash q1.sh" >/dev/null; do sleep 5; done
for b in "mice2 3" "mice2 1" "mice2 2" "mice1 3" "mice1 1" "mice1 2" "mice2 0" "mice1 0"; do set -- $b; python v4_p2.py $1 $2 > p_$1_$2.log 2>&1; done
echo done > q2.done
