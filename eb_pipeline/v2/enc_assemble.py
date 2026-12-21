"""Encoder, part 3: combine CNN fold models and KRR into WORK/pred_{mouse}.npz (the interface used by Tasks 1 and 3).

  python enc_assemble.py [--seeds 0,1] [--alpha 0.5]

Keys per feature set FS in {w4,b5,b10} and encoder ENC in {cnn,krr,krr0,stack}:
  {FS}_{ENC}_cf [4,2748,D] cross-fitted; {FS}_{ENC}_cand [4,340,D]; {FS}_mu, {FS}_sd, {FS}_edges, {FS}_offset; folds.
  stack_cf = alpha*cnn + (1-alpha)*krr (retuned);  stack_cand = alpha*cnn + (1-alpha)*krr0 (extrapolates better).
Never use cnn_cand alone for Task 1 (it fails on two real T1 blocks).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg
import numpy as np

if __name__ == "__main__":
    ap = cfg.parser(__doc__)
    ap.add_argument("--seeds", default="0,1"); ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--tag", default="")
    a = cfg.parse(ap)
    import common as C
    seeds = [int(x) for x in a.seeds.split(",")]; alpha = a.alpha
    for m in C.MICE:
        sv = {"folds": C.FOLDS, "alpha": alpha, "cnn_seeds": np.array(seeds)}
        for fs in C.FSN:
            D = C.MICE[m] * C.NB[fs]; cf = np.zeros((4, 2748, D), np.float32); cand = 0
            for f in range(5):
                acc = 0
                for sd in seeds:
                    d = np.load(cfg.work(f"enc/cnn{a.tag}_f{f}_s{sd}.npz")); acc = acc + d[f"te_{m}_{fs}"]; cand = cand + d[f"cand_{m}_{fs}"]; te = d["te"]
                    assert (te == np.flatnonzero(C.FOLDS == f)).all()
                cf[:, te] = acc / len(seeds)
            cand = (cand / (5 * len(seeds))).astype(np.float32)
            k = np.load(cfg.work(f"enc/krr_{m}_{fs}.npz")); k0 = np.load(cfg.work(f"enc/krr0_{m}_{fs}.npz"))
            sv.update({f"{fs}_cnn_cf": cf, f"{fs}_cnn_cand": cand, f"{fs}_krr_cf": k["cf"], f"{fs}_krr_cand": k["cand"],
                       f"{fs}_krr0_cf": k0["cf"], f"{fs}_krr0_cand": k0["cand"],
                       f"{fs}_stack_cf": alpha * cf + (1 - alpha) * k["cf"], f"{fs}_stack_cand": alpha * cand + (1 - alpha) * k0["cand"],
                       f"{fs}_mu": k["mu"], f"{fs}_sd": k["sd"], f"{fs}_edges": np.array(C.FS[fs][0]), f"{fs}_offset": C.FS[fs][1]})
        tmp = cfg.work(f"tmp_pred_{m}.npz"); np.savez(tmp, **sv); os.replace(tmp, cfg.work(f"pred_{m}.npz")); print(m, "saved", flush=True)
