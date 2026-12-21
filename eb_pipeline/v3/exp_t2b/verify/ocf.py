"""official OCF on a FRESH random row subset (seed 5, disjoint from evalp's seed-1 subset) for saved LL files with truth = arange.
usage: ocf.py T file [file...]"""
import sys, numpy as np, time
sys.path.insert(0, "/home/user/work/exp_t3"); sys.path.insert(0, "/home/user/visual-bci-competition/baseline")
from decide import decide, sinkhorn_posterior
from src.ocf.score import score
gl = np.load("/home/user/data/official/train/pictures.npz")["images"] >= 128
N = 2748; old = np.random.default_rng(1).permutation(N)[:300]; rest = np.setdiff1d(np.arange(N), old); sub = np.random.default_rng(5).permutation(rest)[:int(sys.argv[2])]; truth = np.arange(N)
T = float(sys.argv[1])
for f in sys.argv[3:]:
    LL = np.load(f)["LL"].astype(np.float64); out = []; t0 = time.time()
    for mode in ("argmax", "mbr"):
        a = decide(LL, gl, mode=mode, T=T)["assign"]; sc = score(gl[a[sub]].astype(np.float32), gl[sub]); ok = a[sub] == sub
        out.append(f"{mode}: acc(all) {(a == truth).mean():.4f} OCF{len(sub)} {sc.mean():.2f} +-{sc.std() / np.sqrt(len(sub)):.2f} (wrong-row mean {sc[~ok].mean():.1f})")
    print(f.split("/")[-1], f"T={T} |", " | ".join(out), f"({time.time()-t0:.0f}s)", flush=True)
