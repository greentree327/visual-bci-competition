#!/bin/bash
# usage: qlane.sh QUEUEFILE [WAITPID]  -- pops the first line of the queue file repeatedly: "ENV=.. SEED EP TAG"
cd /home/user/work/exp_enc3; q=$1
if [ -n "$2" ]; then while kill -0 $2 2>/dev/null; do sleep 5; done; fi
while [ -s $q ]; do
  job=$(head -n 1 $q); sed -i 1d $q
  set -- $job; envs=(); while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
  env NT=1 "${envs[@]}" python cnn3.py $1 $2 $3 > logs/$3_s$1.log 2>&1
done
