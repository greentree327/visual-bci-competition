cd /home/user/work/exp_t3c
while pgrep -f "bash q7.sh" >/dev/null; do sleep 5; done
M=i-r3_0-r3e60_1-r3_2-enc3-rep3_a48_0-enc3-rep3_b64_0
for b in "mice1 3" "mice2 3" "mice1 0" "mice2 0"; do set -- $b
  python d1.py 400 1,1.5,2,3 tmp/pLL_$1_$2_k_v6.npy tmp/pLL_$1_$2_${M}_v6.npy > logs/d1_$1_$2.log 2>&1
  python wfg.py $1 $2 "m5" > logs/wfgm5_$1_$2.log 2>&1
done
echo done > logs/q8.done
