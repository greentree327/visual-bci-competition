cd /home/user/work/exp_t3c/verify
while pgrep -f "bash q2.sh" >/dev/null; do sleep 5; done
python v6_blind.py > v6.log 2>&1
T=/home/user/work/exp_t3c/tmp; M=i-r3_0-r3e60_1-r3_2-enc3-rep3_a48_0-enc3-rep3_b64_0
python v5_ocf.py 400 123 $T/pLL_mice1_3_${M}_v6.npy $T/pLL_mice1_3_k_v6.npy > o_mice1_3.log 2>&1
python v5_ocf.py 400 123 $T/pLL_mice2_0_${M}_v6.npy $T/pLL_mice2_0_k_v6.npy > o_mice2_0.log 2>&1
for b in mice1_1 mice1_2 mice2_1 mice2_2; do python v5_ocf.py 300 77 tmp/p2_${b}_i_w4b5.npy tmp/p2_${b}_g_w4b5.npy > o2_$b.log 2>&1; done
echo done > q3.done
