"""Decision-rule evaluation on a saved proxy LL (truth = arange). usage: evalp.py LLfile.npz [nrows=300]
reports: temperature calibrated by NLL of the Sinkhorn posterior (label needed -> proxy only), accuracy and OFFICIAL OCF on a fixed random row subset
for argmax(LL), Hungarian(LL), Sinkhorn-argmax, MBR (unconstrained), mbr_hung (Hungarian on expected utility)."""
from lib import *
sys.path.insert(0, "/home/user/work/exp_t3"); sys.path.insert(0, "/home/user/visual-bci-competition/baseline")
from decide import decide, sinkhorn_posterior
from src.ocf.score import score
f = sys.argv[1]; nrows = int(sys.argv[2]) if len(sys.argv) > 2 else 300
LL = np.load(f)["LL"].astype(np.float64); N = len(LL); truth = np.arange(N); gl = glyphs(); sub = np.random.default_rng(1).permutation(N)[:nrows]
ocf = lambda a: float(score(gl[a[sub]].astype(np.float32), gl[sub]).mean())
nll = {}
for T in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
    P = sinkhorn_posterior(LL, T, iters=60); nll[T] = float(-np.log(P[truth, truth] + 1e-300).mean()); pm = P.max(1); a = P.argmax(1)
    log(f"[evalp {os.path.basename(f)}] T={T}: NLL {nll[T]:.3f} sinkhorn-argmax acc {(a == truth).mean():.4f} mean maxP {pm.mean():.3f} (calibration gap {pm.mean() - (a == truth).mean():+.3f})")
Tb = min(nll, key=nll.get); res = {}
for mode in ("hung", "argmax", "mbr", "mbr_hung"):
    o = decide(LL, gl, mode=mode, T=Tb); a = o["assign"]; res[mode] = ((a == truth).mean(), ocf(a))
a = LL.argmax(1); res["rawargmax"] = ((a == truth).mean(), ocf(a))
log(f"[evalp {os.path.basename(f)}] NLL-best T={Tb} | " + " | ".join(f"{k}: acc {v[0]:.4f} OCF{nrows} {v[1]:.2f}" for k, v in res.items()))
