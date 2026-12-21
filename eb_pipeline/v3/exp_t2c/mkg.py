"""Export exp_t2b's shift-aware multitask-ridge products (source sessions only + label-free target position) for use as self-training
features / blend / re-stack regressors: cache/g2_{m}_{t}.npz with G2 [N,K] (multitask features at the target position), devs [ns,N,D],
ridge_t [N,D] (cross-fitted ridge prediction at the target position), ridge_src [ns,N,D] (cross-fitted, own positions), tshift.
Runs in its own process because exp_t2's `common` clashes with exp_enc's `common`. Reads exp_t2b caches, writes only here."""
import sys, os
sys.path.insert(0, "/home/user/work/exp_t2b")
import lib, enc, t2b, senc, t2s, tshift
for mod in (lib, enc, t2b, senc, t2s, tshift): mod.log = lambda *a, **k: print(*a, flush=True)
import numpy as np
m, t = sys.argv[1], int(sys.argv[2])
for f in (f"senc_{m}_{t}.pkl", f"senc_scan_{m}_{t}.npy", f"base_{m}_{t}_b5.pkl"): assert os.path.exists("/home/user/work/exp_t2b/" + f), f   # never write into exp_t2b
sh, surf = tshift.target_shift(m, t); d = t2s.build_s(m, t, sh); se = senc.fit(m, t)
os.makedirs("/home/user/work/exp_t2c/cache", exist_ok=True)
np.savez("/home/user/work/exp_t2c/cache/g2_%s_%d.npz" % (m, t), G2=d["G2"].astype(np.float32), devs=d["devs"].astype(np.float32), ridge_t=d["e"].astype(np.float32), ridge_src=se["ecf"].astype(np.float32), tshift=np.array(sh), T_t2b=d["T"].astype(np.float32), folds=enc.FOLDS)
print(m, t, "tshift", sh, "G2", d["G2"].shape, "devs", d["devs"].shape)
