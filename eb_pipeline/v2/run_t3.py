"""Task 3 end to end.

  python run_t3.py real  [--mice mice1,mice2]   -> WORK/t3_{mouse}_{s}.npz        (~30 s per block on one core)
  python run_t3.py proxy [--blocks mice1:1,mice1:4,mice2:1,mice2:4] [--rep 3] [--ocf 250]
Needs WORK/pred_{mouse}.npz (enc_assemble.py). Output keys: LL [2748 samples, 2748 train chars] float32, ids (pic
number), hung, argmax, mbr_hung (SUBMITTED: Hungarian on the expected OCF utility of the Sinkhorn posterior, T=1.5), maxp, T.

Proxy = hold out one repeat of the session as "test". CAVEAT: pred_{mouse}.npz was trained on all 4 repeats, so the
2748-way numbers are contaminated (top-1 is biased DOWN, OCF is biased UP because errors are pushed toward look-alike
chars). The honest figure printed here is the WITHIN-FOLD identification (each of the 5 cross-fitting folds decoded
separately, ~550-way): there the prior of every candidate was fitted without the held-out trial's character.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg
import numpy as np

if __name__ == "__main__":
    ap = cfg.parser(__doc__)
    ap.add_argument("mode", choices=["real", "proxy"]); ap.add_argument("--mice", default="mice1,mice2")
    ap.add_argument("--sessions", default="1,2,3,4"); ap.add_argument("--blocks", default="mice1:1,mice1:4,mice2:1,mice2:4")
    ap.add_argument("--rep", type=int, default=3); ap.add_argument("--ocf", type=int, default=0); ap.add_argument("--T", type=float, default=1.5)
    ap.add_argument("--enc", default="stack")
    a = cfg.parse(ap)
    import common as C, t3_lib as T3, decide as DC, ocf_utility as OU
    gl = C.glyphs(); U = OU.build_utility(gl, cache=cfg.work("U_2748.npy"))
    if a.mode == "real":
        for m in a.mice.split(","):
            pred = np.load(cfg.work(f"pred_{m}.npz")); assert (pred["folds"] == C.FOLDS).all()
            for s in [int(x) for x in a.sessions.split(",")]:
                t = time.time(); X, ids = C.raw_t3(m, s); LL = T3.t3_block(m, s - 1, X, pred, a.enc)
                o = DC.decide(LL, gl, mode="mbr_hung", T=a.T, U=U); h = C.hung(LL); out = cfg.work(f"t3_{m}_{s}.npz")
                np.savez(out, LL=LL.astype(np.float32), ids=ids, hung=h, argmax=LL.argmax(1), mbr_hung=o["assign"], maxp=o["maxp"].astype(np.float32), T=a.T)
                C.log(f"[t3 real {m} s{s}] saved {out}; mean max posterior {o['maxp'].mean():.4f} ({time.time()-t:.0f}s)")
    else:
        truth = np.arange(2748)
        for blk in a.blocks.split(","):
            m, s = blk.split(":"); s = int(s) - 1; t = time.time(); pred = np.load(cfg.work(f"pred_{m}.npz"))
            LL = T3.t3_block(m, s, C.raw_train(m)[s][:, a.rep], pred, a.enc, held_rep=a.rep)
            wf = []
            for f in range(5):
                ix = np.flatnonzero(C.FOLDS == f); L = LL[np.ix_(ix, ix)]; rk = (L > np.diag(L)[:, None]).sum(1)
                wf.append([(rk == 0).mean(), (rk < 20).mean(), (C.hung(L) == np.arange(len(ix))).mean()])
            wf = np.mean(wf, 0); o = DC.decide(LL, gl, mode="mbr_hung", T=a.T, U=U); h = C.hung(LL)
            msg = (f"[t3 proxy {m} s{s+1} rep{a.rep}] HONEST within-fold (~550-way) top1 {wf[0]:.4f} top20 {wf[1]:.4f} hungarian {wf[2]:.4f} || "
                   f"contaminated 2748-way: top1 {(LL.argmax(1) == truth).mean():.4f} hungarian {(h == truth).mean():.4f} mbr_hung {(o['assign'] == truth).mean():.4f}")
            if a.ocf:
                score = cfg.official_scorer(); sub = np.random.default_rng(0).permutation(2748)[:a.ocf]
                msg += f" | official OCF on {a.ocf} rows (contaminated, optimistic): hungarian {float(score(gl[h[sub]].astype(np.float32), gl[sub]).mean()):.2f} mbr_hung {float(score(gl[o['assign'][sub]].astype(np.float32), gl[sub]).mean()):.2f}"
            C.log(msg + f" ({time.time()-t:.0f}s)")
