"""MEASUREMENT ONLY (run with python -I): agreement of t2_{mouse}.npz assignments with the public release's crisp Task-2 rows.
The release is never used as label/target/tuning signal. usage: python -I yard.py FILE.npz [key ...]"""
import csv, sys
import numpy as np
ref = {r["sample_id"]: int(r["train_index"]) for r in csv.DictReader(open("/home/user/kaggle_ds/release/predictions_index.csv")) if r["kind"] == "index" and "_task2_" in r["sample_id"]}
z = np.load(sys.argv[1]); sid = [str(s) for s in z["sample_ids"]]; k = np.array([s in ref for s in sid]); r = np.array([ref.get(s, -1) for s in sid])
for key in sys.argv[2:] or ["assign"]:
    a = z[key] if z[key].ndim == 1 else z[key].argmax(1)
    print(f"{sys.argv[1]} {key}: crisp reference rows {k.sum()} agreement {(a[k] == r[k]).mean():.4f}")
