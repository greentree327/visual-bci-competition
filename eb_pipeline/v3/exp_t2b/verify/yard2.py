# external yardstick ONLY (one run): sk-argmax agreement with public crisp T2 rows, delivered LL vs verifier rerun LL (current ENC2 s5 file)
import csv, numpy as np
def sk(LL, T, it=60):
    L = LL.astype(np.float64) / T; L -= L.max(1, keepdims=True); v = np.zeros((1, L.shape[1]))
    from scipy.special import logsumexp
    for _ in range(it):
        u = -logsumexp(L + v, 1, keepdims=True); v = -logsumexp(L + u, 0, keepdims=True)
    return (L + u + v).argmax(1)
ref = {}
for row in csv.DictReader(open("/home/user/kaggle_ds/release/predictions_index.csv")):
    if row["sample_id"].startswith("test_task2_pic") and row["kind"] == "index": ref[int(row["sample_id"].split("pic")[1])] = int(row["train_index"])
for m, T in (("mice1", 2.0), ("mice2", 1.5)):
    z = np.load(f"/home/user/work/exp_t2b/t2_{m}.npz"); k = np.array([i in ref for i in z["ids"]]); r = np.array([ref.get(int(i), -1) for i in z["ids"]])
    q = np.load(f"/home/user/work/exp_t2b/verify/real_{m}_perm.npz"); a = sk(z["LL"], T); b = sk(q["LL"], T)
    print(m, "crisp ref rows", int(k.sum()), "| delivered sk-argmax %.4f (saved key %.4f) | rerun sk-argmax %.4f | delivered==rerun %.4f | 3-way all agree %.4f" % ((a[k] == r[k]).mean(), (z["assign_sinkhorn_argmax"][k] == r[k]).mean(), (b[k] == r[k]).mean(), (a == b).mean(), ((a == b) & (a == r))[k].mean()))
