"""T2D: blends of proxy LLs + decision rules + OFFICIAL OCF on a row subset (seed 7; nrows default 800).
usage: dec.py MOUSE NROWS name=w1*file1+w2*file2 ...   (files = proxy npz with LL, truth; identical truth required)"""
from lib2c import *
sys.path.insert(0, "/home/user/work/exp_t3"); sys.path.insert(0, "/home/user/visual-bci-competition/baseline")
from decide import decide, sinkhorn_posterior
from src.ocf.score import score
torch.set_num_threads(NT)
m, nrows = sys.argv[1], int(sys.argv[2]); gl = np.load("/home/user/data/official/train/pictures.npz")["images"] >= 128; N = 2748
sub = np.random.default_rng(7).permutation(N)[:nrows]; truth = None; cache = {}
def ld(f):
    global truth
    if f not in cache:
        z = np.load(D_ + f); cache[f] = z["LL"].astype(np.float64)
        if truth is None: truth = z["truth"]
        assert (z["truth"] == truth).all()
    return cache[f]
def ocf(a):
    s = score(gl[a[sub]].astype(np.float32), gl[truth[sub]]); return float(s.mean()), float(s.std() / np.sqrt(len(s)))
for spec in sys.argv[3:]:
    name, expr = spec.split("="); LL = sum(float(t.split("*")[0]) * ld(t.split("*")[1]) for t in expr.split("+")); r = np.arange(N); nll = {}; t0 = time.time()
    for T in (1.0, 1.5, 2.0, 2.5, 3.0):
        P = sinkhorn_posterior(LL, T, iters=60); nll[T] = float(-np.log(P[r, truth] + 1e-300).mean()); a = P.argmax(1)
        log(f"[dec {m} {name}] T={T}: NLL {nll[T]:.3f} sk-argmax acc {(a == truth).mean():.4f} mean maxP {P.max(1).mean():.3f}")
    if nrows > 0:
        res = {}
        for T in (1.5, 2.0):
            for mode in ("argmax", "mbr", "mbr_hung"):
                a = decide(LL, gl, mode=mode, T=T)["assign"]; res[f"{mode}@{T}"] = ((a == truth).mean(),) + ocf(a)
        a = decide(LL, gl, mode="hung")["assign"]; res["hung"] = ((a == truth).mean(),) + ocf(a); a = LL.argmax(1); res["rawargmax"] = ((a == truth).mean(),) + ocf(a)
        log(f"[dec {m} {name}] top1 {(LL.argmax(1) == truth).mean():.4f} | " + " | ".join(f"{k}: acc {v[0]:.4f} OCF{nrows} {v[1]:.2f}±{v[2]:.2f}" for k, v in res.items()) + f" ({time.time()-t0:.0f}s)")
