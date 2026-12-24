export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=1000000 MALLOC_TRIM_THRESHOLD_=1000000 OMP_NUM_THREADS=1
cd /home/user/work/swarm/f
while ! grep -q "ctl1 mice1 s4 BP3" chain7.log; do sleep 3; done; pkill -f chain7.sh; pkill -f "mkorder.sh mice2 4"; C=$(pgrep -f "cal.py without mice2 4:"); [ -n "$C" ] && { pkill -P $C; kill $C; }; sleep 1; rm -f /dev/shm/f_Ra.f4
export JT=f_JN TAG=N
bash mkorder.sh mice2 4; python3 real3.py mice2 4 3 0; bash bl7.sh mice2 4
python3 t3real.py mice1 4 4; python3 t3real.py mice2 4 4
bash mkorder.sh mice1 1; python3 real3.py mice1 1 3 0; bash bl7.sh mice1 1; python3 t3real.py mice1 1 4
bash mkorder.sh mice2 1; python3 real3.py mice2 1 3 0; bash bl7.sh mice2 1; python3 t3real.py mice2 1 4
for q in "mice1 2" "mice1 3" "mice2 2" "mice2 3"; do bash mkorder.sh $q; python3 t3real.py $q 4; done
echo CHAIN8DONE
