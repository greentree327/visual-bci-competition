"""Task 1 end to end: 8 softassign models -> ensemble -> WORK/t1_final.npz.

  python run_t1.py                      # full submitted ensemble (~15-20 min on one core)
  python run_t1.py --models v2:5        # a single model (calibrated, nb=5; ~2-3 min incl. encoder prep)
  python run_t1.py --split-half v2:5    # label-free check: decode trials 10 vs 10 independently, report agreement

Model spec "v2:nb" = calibrated Gabor-KRR templates + 1 affine recal round; "v1:nb" = uncalibrated + 2 affine recal
rounds. Submitted ensemble: v2:5,v2:7,v2:4,v2:3,v2:10,v1:5,v1:3,v1:4 (mean of T=1 marginals, Hungarian per block).
Output keys: sample_id [2720], cand_index (into CACHE/dict340.npz), cand_name, block_mouse, block_session,
posterior [8,340,340] (rows x candidates; blocks mice1 s1-4, mice2 s1-4; rows are NOT normalised -- renormalise before
any MBR use), block_ids, block_assign, maxpost.
"""
import os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg
import numpy as np

DEFAULT = "v2:5,v2:7,v2:4,v2:3,v2:10,v1:5,v1:3,v1:4"
KW = {"v2": dict(cal=True, nrecal=1), "v1": dict(cal=False, nrecal=2)}

if __name__ == "__main__":
    ap = cfg.parser(__doc__)
    ap.add_argument("--models", default=DEFAULT); ap.add_argument("--split-half"); ap.add_argument("--out")
    ap.add_argument("--mice", default="mice1,mice2")
    a = cfg.parse(ap)
    import common as C, t1_lib as T
    log = C.log
    if a.split_half:
        v, nb = a.split_half.split(":"); pm = np.random.default_rng(0).permutation(20)
        o1 = T.solve(int(nb), tidx=pm[:10], log=log, **KW[v]); o2 = T.solve(int(nb), tidx=pm[10:], log=log, **KW[v])
        for k in ("ind", "asg"):
            log(f"split-half agreement {a.split_half} {k}: " + " ".join(f"{(o1[k][b] == o2[k][b]).mean():.3f}" for b in T.BL))
        sys.exit()
    outs = []; mice = tuple(a.mice.split(","))
    for spec in a.models.split(","):
        v, nb = spec.split(":"); t0 = time.time(); pf = cfg.work(f"t1/solve_{v}_nb{nb}.pkl")
        if os.path.exists(pf) and mice == T.MICE: o = pickle.load(open(pf, "rb")); log(f"{spec}: loaded {pf}")
        else:
            o = T.solve(int(nb), log=log, mice=mice, **KW[v]); log(f"{spec} done {time.time()-t0:.0f}s")
            if mice == T.MICE: pickle.dump(o, open(pf, "wb"))
        outs.append(o)
    if mice != T.MICE: sys.exit()
    P, A, ids = T.ensemble(outs); names = C.cands()[1]
    log("mean max posterior per block: " + str(P.max(2).mean(1).round(3)) + "  rows with maxP<0.6: " + str((P.max(2) < 0.6).sum(1)))
    out = a.out or cfg.work("t1_final.npz")
    np.savez_compressed(out, sample_id=np.array([f"test_task1_pic{j}" for j in ids.ravel()]), cand_index=A.ravel(), cand_name=names[A.ravel()],
                        block_mouse=np.repeat([b[0] for b in T.BL], 340), block_session=np.repeat([b[1] + 1 for b in T.BL], 340),
                        posterior=P.astype(np.float32), block_ids=ids, block_assign=A,
                        maxpost=P[np.arange(8)[:, None], np.arange(340)[None], A].astype(np.float32), models=np.array(a.models.split(",")))
    log(f"saved {out}")
