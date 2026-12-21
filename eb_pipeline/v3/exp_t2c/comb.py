"""view combination on the clean proxy: mean of the b5 and w4 final LLs. usage: comb.py MOUSE TAG"""
from lib2c import *
m, tag = sys.argv[1], sys.argv[2]; a = np.load(D_ + f"proxy_{m}_s4_{tag}.npz"); b = np.load(D_ + f"proxy_{m}_s4_{tag}_w4.npz"); truth = a["truth"]; assert (truth == b["truth"]).all()
for nm, LL in (("b5", a["LL"]), ("w4", b["LL"]), ("mean(b5,w4)", 0.5 * (a["LL"].astype(np.float64) + b["LL"])), ("b5 init", a["LL0"]), ("w4 init", b["LL0"]), ("mean init", 0.5 * (a["LL0"].astype(np.float64) + b["LL0"]))):
    log(f"[comb {m} s4 {tag}] {nm}: {fmt(metrics(LL.astype(np.float64), truth, Ts=(1.5, 2.0, 3.0)))}")
np.savez_compressed(D_ + f"proxy_{m}_s4_{tag}_2v.npz", LL=(0.5 * (a["LL"].astype(np.float64) + b["LL"])).astype(np.float32), truth=truth)
