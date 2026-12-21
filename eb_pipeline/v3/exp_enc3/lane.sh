#!/bin/bash
# usage: lane.sh "ENV=.. ENV=.. SEED EP TAG" ...   runs jobs sequentially with NT=1
cd /home/user/work/exp_enc3
for job in "$@"; do
  set -- $job; envs=(); while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
  env NT=1 "${envs[@]}" python cnn3.py $1 $2 $3 > logs/$3_s$1.log 2>&1
done
