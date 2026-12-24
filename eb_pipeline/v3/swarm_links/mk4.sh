cd /home/user/work/swarm/b; export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for m in mice1 mice2; do while [ $(free -m | awk 'NR==2{print $7}') -lt 5000 ]; do sleep 10; done; Z56=0 python3 ../i/lean_i.py full $m ${m}4 && python3 sync.py /dev/shm/i_full${m}_${m}_4.npy $m 4; done; echo MKDONE
