# external yardstick ONLY: agreement of the delivered final 'assign' with the public release's crisp Task-2 rows. One measurement per mouse.
import csv, numpy as np
ref = {}
for row in csv.DictReader(open("/home/user/kaggle_ds/release/predictions_index.csv")):
    if row["sample_id"].startswith("test_task2_pic") and row["kind"] == "index": ref[int(row["sample_id"].split("pic")[1])] = int(row["train_index"])
for m in ("mice1", "mice2"):
    z = np.load(f"/home/user/work/exp_t2b/t2_{m}.npz"); k = np.array([i in ref for i in z["ids"]]); r = np.array([ref.get(int(i), -1) for i in z["ids"]])
    print(m, "crisp ref rows", int(k.sum()), "agreement of delivered assign %.4f" % (z["assign"][k] == r[k]).mean(), "| mean maxP on ref-crisp rows %.3f, other rows %.3f" % (z["maxP"][k].mean(), z["maxP"][~k].mean() if (~k).any() else float("nan")))
