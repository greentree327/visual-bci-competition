cd /home/user/work/exp_t3c/verify
while kill -0 10064 2>/dev/null; do sleep 5; done
for b in "mice2 3" "mice2 1" "mice2 2" "mice1 3" "mice1 1" "mice1 2" "mice2 0" "mice1 0"; do set -- $b; python v4_p2.py $1 $2 > p_$1_$2.log 2>&1; done
for b in mice1_1 mice1_2 mice2_1 mice2_2; do python v5_ocf.py 300 77 tmp/p2_${b}_i_w4b5.npy tmp/p2_${b}_g_w4b5.npy > o2_$b.log 2>&1; done
echo done > q2b.done
