cd /home/user/work/swarm/i; for h in mice1 mice2; do for st in old new; do bash pipe.sh $h $st || exit 1; done; python3 cmp.py t2_${h}_old.npz t2_${h}_new.npz; done; echo S1DONE
