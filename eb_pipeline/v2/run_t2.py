"""Task 2 end to end.

  python run_t2.py real  [--mice mice1,mice2]          -> WORK/t2_{mouse}.npz   (~2.5 min mice1, ~1 min mice2 on one core)
  python run_t2.py proxy [--sessions 4,1] [--ocf 250]  leave-one-session-out proxies with truth (honest: every fitted
                                                       quantity uses the 3 source sessions + UNLABELED target trials)
Output keys: LL [2748 samples, 2748 train chars] float32, temp, assign_hungarian, assign_sinkhorn_argmax (submitted
decision: argmax of the Sinkhorn posterior of LL/temp; not a permutation), maxP, ids, sample_ids.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg
import numpy as np

if __name__ == "__main__":
    ap = cfg.parser(__doc__)
    ap.add_argument("mode", choices=["real", "proxy"]); ap.add_argument("--mice", default="mice1,mice2")
    ap.add_argument("--sessions", default="4,1"); ap.add_argument("--ocf", type=int, default=0, help="score N rows with the official scorer")
    a = cfg.parse(ap)
    import common as C, t2_lib as T2
    log = C.log
    for m in a.mice.split(","):
        if a.mode == "real":
            t0 = time.time(); LL, P, hist, d = T2.run(m, 4, keep=True); ah = C.hung(LL); ps = P.argmax(1); ids = C.raw_t2(m)[1]
            out = cfg.work(f"t2_{m}.npz")
            np.savez_compressed(out, LL=LL.astype(np.float32), temp=T2.CFG[m]["temp"], assign_hungarian=ah, assign_sinkhorn_argmax=ps,
                                maxP=P.max(1).astype(np.float32), ids=ids, sample_ids=np.array([f"test_task2_pic{i}" for i in ids]))
            log(f"[t2 real {m}] saved {out}; mean maxP {P.max(1).mean():.3f}; argmax changed in last round {(hist[-1] != hist[-2]).mean():.4f} ({time.time()-t0:.0f}s)")
        else:
            truth = np.arange(2748)
            for s in [int(x) - 1 for x in a.sessions.split(",")]:
                t0 = time.time(); LL, P, hist, d = T2.run(m, s); ah = C.hung(LL); ps = P.argmax(1); Lb = T2.baseline_ll(d)
                msg = (f"[t2 proxy {m} leave-session{s+1}-out] no-self-training top1 {(Lb.argmax(1) == truth).mean():.4f} || top1 per round {np.round(hist, 4).tolist()} "
                       f"hungarian {(ah == truth).mean():.4f} sinkhorn-argmax {(ps == truth).mean():.4f} | mean maxP {P.max(1).mean():.3f}")
                if a.ocf:
                    score = cfg.official_scorer(); gl = C.glyphs(); sub = np.random.default_rng(0).permutation(2748)[:a.ocf]
                    msg += f" | official OCF on {a.ocf} rows: sinkhorn-argmax {float(score(gl[ps[sub]].astype(np.float32), gl[sub]).mean()):.2f} hungarian {float(score(gl[ah[sub]].astype(np.float32), gl[sub]).mean()):.2f}"
                log(msg + f" ({time.time()-t0:.0f}s)")
