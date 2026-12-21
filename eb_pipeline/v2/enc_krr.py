"""Encoder, part 1: Gabor kernel-ridge encoders (cross-fitted over characters) + caches used by the CNN.

  python enc_krr.py [--mice mice1,mice2] [--fs w4,b5,b10]

For every mouse and feature set writes into WORK/enc/:
  Z_{m}_{fs}.npy [4,2748,4,D] z-scored train features, stat_{m}_{fs}.npz (mu, sd), C_{m}_{fs}.npy [5 folds,4,D,D]
      within-char noise covariance from the chars NOT in the fold (used as the CNN loss whitening),
  krr0_{m}_{fs}.npz   baseline encoder (run_pipeline.image_features + KRidge + enc_two_stage, lam 5000/50000)
  krr_{m}_{fs}.npz    same with retuned penalties (15000/150000; b10: 40000/150000)
each with cf [4,2748,D] (5-fold cross-fitted: every char predicted by a model that never saw it) and
cand [4,340,D] (fit on all 2748 chars, predicted for the Task-1 candidates), mu, sd.
Predictions live in the z-scored space of that session's TRAIN trials and predict the per-char mean response.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg
import numpy as np

LAM0 = (5000, 50000)
LAMT = {"w4": (15000, 150000), "b5": (15000, 150000), "b10": (40000, 150000)}


def zc_path(kind, m, fs):
    return cfg.work(f"enc/{kind}_{m}_{fs}." + ("npz" if kind == "stat" else "npy"))


def load_z(m, fs):
    """cached z-scored train features -> Z, mu, sd"""
    import common as C
    p = zc_path("Z", m, fs)
    if os.path.exists(p):
        st = np.load(zc_path("stat", m, fs)); return np.load(p), st["mu"], st["sd"]
    Z, mu, sd = C.train_z(m, *C.FS[fs])
    np.save(p, Z); np.savez(zc_path("stat", m, fs), mu=mu, sd=sd)
    return Z, mu, sd


def fold_covs(m, fs):
    """[5,4,D,D] float32: per fold f, per session, within-char covariance of the chars with FOLDS != f."""
    import common as C, torch
    p = zc_path("C", m, fs)
    if os.path.exists(p):
        return np.load(p, mmap_mode="r")
    Z, _, _ = load_z(m, fs); S, N, R, D = Z.shape; Cv = np.zeros((5, S, D, D), np.float32)
    for s in range(S):
        r = torch.tensor(Z[s] - Z[s].mean(1, keepdims=True))
        G = torch.stack([torch.einsum("nrd,nre->de", r[torch.tensor(C.FOLDS == f)], r[torch.tensor(C.FOLDS == f)]) for f in range(5)])
        for f in range(5):
            Cv[f, s] = ((G.sum(0) - G[f]) / ((C.FOLDS != f).sum() * (R - 1))).numpy()
    np.save(p, Cv)
    return Cv


def run(mice, fss):
    import common as C
    RP = C.RP
    Ftr, Fc = C.imfeats()
    KR = [RP.KRidge(Ftr[C.FOLDS != f], Ftr[C.FOLDS == f]) for f in range(5)]; KRall = RP.KRidge(Ftr, Fc)
    cfg.set_threads()
    for m in mice:
        for fs in fss:
            t = time.time(); Z, mu, sd = load_z(m, fs); fold_covs(m, fs); S, N, R, D = Z.shape
            for tag, lam in (("krr0", LAM0), ("krr", LAMT[fs])):
                cf = np.zeros((S, N, D), np.float32)
                for f in range(5):
                    tr = C.FOLDS != f
                    o = RP.enc_two_stage(KR[f], Z[:, tr].mean((0, 2)), [Z[s, tr].mean(1) for s in range(S)], lam)
                    for s in range(S):
                        cf[s][~tr] = o[s][1]
                o = RP.enc_two_stage(KRall, Z.mean((0, 2)), [Z[s].mean(1) for s in range(S)], lam)
                cand = np.stack([o[s][1] for s in range(S)]).astype(np.float32)
                np.savez(cfg.work(f"enc/{tag}_{m}_{fs}.npz"), cf=cf, cand=cand, mu=mu, sd=sd)
            print(m, fs, "done %.0fs" % (time.time() - t), flush=True)


if __name__ == "__main__":
    ap = cfg.parser(__doc__)
    ap.add_argument("--mice", default="mice1,mice2"); ap.add_argument("--fs", default="w4,b5,b10")
    a = cfg.parse(ap)
    run(a.mice.split(","), a.fs.split(","))
