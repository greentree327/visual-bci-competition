cd /home/user/work/exp_t3c/verify
while [ ! -f r2.done ]; do sleep 5; done
python v11_rebuild.py > v11.log 2>&1
echo done > r3.done
