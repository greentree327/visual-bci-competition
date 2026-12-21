import sys, numpy as np
sys.path.insert(0, "/home/user/work/exp_t3")
from decide import decide, sinkhorn_posterior
from scipy.optimize import linear_sum_assignment
gl = np.load("/home/user/data/official/train/pictures.npz")["images"] >= 128
for m, mode, T in (("mice1", "mbr", 2.0), ("mice2", "argmax", 1.5)):
    z = np.load(f"/home/user/work/exp_t2b/t2_{m}.npz"); LL = z["LL"].astype(np.float64)
    print(m, "finite", np.isfinite(LL).all(), np.isfinite(z["LL_init"]).all(), "T", float(z["temperature"]), "shift", z["shift_dxdy"], "assign range", z["assign"].min(), z["assign"].max(), "unique", len(np.unique(z["assign"])))
    a = decide(LL, gl, mode=mode, T=T)["assign"]; P = sinkhorn_posterior(LL, T, iters=80)
    print("  assign reproduces from LL (%s,T=%s): %.4f" % (mode, T, (a == z["assign"]).mean()), "| sk-argmax", (P.argmax(1) == z["assign_sinkhorn_argmax"]).mean(), "| hung", (linear_sum_assignment(-LL)[1] == z["assign_hungarian"]).mean(),
          "| mbr", (decide(LL, gl, mode="mbr", T=T)["assign"] == z["assign_mbr"]).mean(), "| maxP maxdiff", np.abs(P.max(1) - z["maxP"]).max(), "mean maxP", P.max(1).mean())
    print("  row sums", P.sum(1).min(), P.sum(1).max(), "col sums", P.sum(0).min(), P.sum(0).max(), "| max glyph multiplicity", np.bincount(z["assign"], minlength=2748).max())
