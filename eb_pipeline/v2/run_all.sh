#!/bin/sh
# End-to-end regeneration of submission v2 from the raw competition files.
# usage: DATA=... CACHE=... WORK=... FONT=... OUT=out/submission_v2.zip [THREADS=1] [PAR=1] sh run_all.sh
# Total about 4-5 h of single-core CPU with THREADS=1 (the 10 CNN models dominate; run them PAR at a time).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
: "${DATA:?set DATA to the official data dir}" "${CACHE:?set CACHE}" "${WORK:?set WORK}" "${FONT:?set FONT}"
OUT=${OUT:-$WORK/submission_v2.zip}; PAR=${PAR:-1}
export SICLINK_DATA="$DATA" SICLINK_CACHE="$CACHE" SICLINK_WORK="$WORK" SICLINK_FONT="$FONT" SICLINK_THREADS="${THREADS:-1}"
cd "$HERE"
python prep.py                                   # ~3 min : cache + 340-glyph dictionary
python enc_krr.py                                # ~10 min: Gabor features, KRR encoders, CNN whitening caches
n=0                                              # 10 CNN models: 5 folds x (seed 0: 50 epochs, seed 1: 30 epochs)
for spec in "0 50" "1 30"; do set -- $spec
  for f in 0 1 2 3 4; do
    python enc_cnn.py --fold $f --seed $1 --epochs $2 > "$WORK/cnn_f${f}_s$1.log" 2>&1 &
    n=$((n+1)); [ $((n % PAR)) -eq 0 ] && wait
  done
done; wait
python enc_assemble.py --seeds 0,1 --alpha 0.5   # -> WORK/pred_{mouse}.npz
python run_t1.py                                 # ~20 min idle -> WORK/t1_final.npz   (does not need the CNN)
python run_t2.py real                            # ~5 min idle -> WORK/t2_{mouse}.npz (does not need the CNN)
python run_t3.py real                            # ~5 min  -> WORK/t3_{mouse}_{s}.npz
python write_submission.py --out "$OUT" ${LIKE:+--like "$LIKE"}
