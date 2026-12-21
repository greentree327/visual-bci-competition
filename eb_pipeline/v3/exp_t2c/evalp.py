"""Decision rules + OFFICIAL OCF on a proxy LL (keys LL, truth). usage: evalp.py LL.npz [nrows=400] [T list]
(adapted from exp_t2b/evalp.py; logs into exp_t2c/log.md)"""
from lib2c import *
sys.path.insert(0, "/home/user/work/exp_t3"); sys.path.insert(0, "/home/user/visual-bci-competition/baseline")
from decide import decide, sinkhorn_posterior
from src.ocf.score import score
torch.set_num_threads(NT)
f = sys.argv[1]; nrows = int(sys.argv[2]) if len(sys.argv) > 2 else 400; z = np.load(f); LL = z["LL"].astype(np.float64); N = len(LL); truth = z["truth"] if "truth" in z.files else np.arange(N)
gl = np.load("/home/user/data/official/train/pictures.npz")["images"] >= 128; sub = np.random.default_rng(1).permutation(N)[:nrows]
def ocf(a):
    s = score(gl[a[sub]].astype(np.float32), gl[truth[sub]]); return float(s.mean()), float(s.std() / np.sqrt(len(s)))
nll = {}; r = np.arange(N)
for T in (1.0, 1.5, 2.0, 3.0, 4.0):
    P = sinkhorn_posterior(LL, T, iters=60); nll[T] = float(-np.log(P[r, truth] + 1e-300).mean()); pm = P.max(1); a = P.argmax(1)
    log(f"[evalp {os.path.basename(f)}] T={T}: NLL {nll[T]:.3f} sinkhorn-argmax acc {(a == truth).mean():.4f} mean maxP {pm.mean():.3f} (gap {pm.mean() - (a == truth).mean():+.3f})")
Tb = min(nll, key=nll.get); res = {}
for mode in ("hung", "argmax", "mbr", "mbr_hung"):
    a = decide(LL, gl, mode=mode, T=Tb)["assign"]; res[mode] = ((a == truth).mean(),) + ocf(a)
a = LL.argmax(1); res["rawargmax"] = ((a == truth).mean(),) + ocf(a)
log(f"[evalp {os.path.basename(f)}] NLL-best T={Tb} | " + " | ".join(f"{k}: acc {v[0]:.4f} OCF{nrows} {v[1]:.2f}±{v[2]:.2f}" for k, v in res.items()))
