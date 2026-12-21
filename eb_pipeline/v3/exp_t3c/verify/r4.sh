cd /home/user/work/exp_t3c/verify
while [ ! -f r3.done ]; do sleep 5; done
for b in mice2_2 mice2_3 mice1_0 mice2_0 mice1_3; do python v5_ocf.py 300 77 tmp/p2_${b}_i_w4b5.npy > o3_$b.log 2>&1; done
echo done > r4.done
