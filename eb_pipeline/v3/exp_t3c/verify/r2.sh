cd /home/user/work/exp_t3c/verify
python v10_perm.py mice2 1 > perm_mice2.log 2>&1
python v10_perm.py mice1 2 > perm_mice1.log 2>&1
for b in "mice2 0 1" "mice1 0 2" "mice2 1 2" "mice1 1 1" "mice2 2 0" "mice1 2 3" "mice2 3 2" "mice1 3 1"; do set -- $b; python v9_gain.py $1 $2 $3 600 > g_$1_$2_$3.log 2>&1; done
echo done > r2.done
