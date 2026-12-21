"""E2: clean proxy, in-sample session-blind encoder: residual weight / per-session residual weights / self-training variants.
usage: e2.py MOUSE TAG(model-set tag) STAGE"""
from st2c import *
m, tag, stage = sys.argv[1], sys.argv[2], sys.argv[3]; t = 3
SETS = {"in1": ([E2 + "nos4_f-1_s0.pt"], False), "cf1": ([D_ + f"models/nos4cf_f{f}_s0.pt" for f in range(5)], True)}
d = load(m, t); p = prep(m, t, tag, *SETS[tag]); x = d["xt"].mean(1); truth = d["truth"]; h = p["h"]; E = p["E"]; own = p["own"]; ns = len(d["src"]); t0 = time.time()
res = d["Y"] - own; n = 4 * ns
tau2 = np.maximum(np.mean([(res[a] * res[b]).mean(0) for a in range(ns) for b in range(ns) if a < b], 0), 0); sig = d["V"].mean(0) / n; Gn = tau2 / (tau2 + sig); rbar = res.mean(0)
Em = E[:ns].mean(0); L = whitener(d["C"], h)
ev = lambda T, hv=None, Ts=(1.0, 2.0): fmt(metrics(loglik(x, T, L if hv is None else whitener(d["C"], hv)), truth, Ts=Ts))
log(f"[e2 {m} s4 {tag}] delta {np.round(p['delta'], 3).tolist()} mean G {Gn.mean():.3f}")
if stage == "rho":
    for rho in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0): log(f"[e2 {m} {tag}] T = meanro + {rho}*G*rbar: {ev(Em + rho * Gn * rbar)}")
    # per-unit instead of per-dim shrinkage, and tpost in the noise model
    U = len(h) // 5; Gu = np.repeat((tau2.reshape(U, 5).sum(1) / (tau2 + sig).reshape(U, 5).sum(1)), 5); log(f"[e2 {m} {tag}] per-unit G: {ev(Em + Gu * rbar)}")
    for hs in (0.5, 1.0, 2.0): log(f"[e2 {m} {tag}] G*rbar, noise h*{hs}: {ev(Em + Gn * rbar, hs * h)}")
    # per-source-session residual weights: leave-one-source-out learned (predict session a's residual from the others), per unit
    for k in range(ns): log(f"[e2 {m} {tag}] only source session {d['src'][k]+1} residual (G from 4 trials): {ev(Em + (tau2 / (tau2 + d['V'][k] / 4)) * res[k])}")
if stage == "st":
    T0 = Em + Gn * rbar; A = np.concatenate([E[:ns] - Em, res]); B = p["B"]
    Ad = E[:ns] - Em; Ar = np.stack([(tau2 / (tau2 + d["V"][k] / 4)) * res[k] for k in range(ns)]); Ar = Ar - Ar.mean(0)
    VAR = {"devs": dict(A=Ad), "B": dict(B=B), "B3e4": dict(B=B, lamB=3e4), "B300": dict(B=B, lamB=300.0), "devsB": dict(A=Ad, B=B), "devs_res300": dict(A=np.concatenate([Ad, Ar]), lamA=300.0), "nogainB": dict(B=B, gain=False)}
    g = np.load(D_ + f"cache/g2_{m}_{t}.npz"); G2 = g["G2"].astype(np.float64); dv = g["devs"].astype(np.float64)
    VAR.update({"G": dict(G=G2), "Gdev": dict(G=G2, A=dv), "BG": dict(B=B, G=G2), "BGdev": dict(B=B, G=G2, A=dv), "Gdev10": dict(G=G2, A=dv, rounds=10)})
    VAR.update({"oracleB": dict(B=B, oracle=truth, rounds=1), "oracleB300": dict(B=B, oracle=truth, rounds=1, lamB=300.0), "oracleBG": dict(B=B, G=G2, oracle=truth, rounds=1)})
    if any(v.startswith("C") for v in sys.argv[4].split(",")):
        cp = D_ + f"cache/cnnG_{m}_{t}_{tag}.npy"
        if not os.path.exists(cp): np.save(cp, cnn_G(EncSet(*SETS[tag]), d, p["delta"]).astype(np.float32))
        CG = np.load(cp).astype(np.float64)
        VAR.update({"C": dict(G=CG), "C1e5": dict(G=CG, lamG=1e5), "C2e6": dict(G=CG, lamG=2e6), "CG": dict(G=np.concatenate([CG, G2], 1) / np.sqrt(2)), "oracleC": dict(G=CG, oracle=truth, rounds=1), "oracleG": dict(G=G2, oracle=truth, rounds=1)})
    half = np.random.default_rng(5).random(len(truth)) < 0.5; VAR["oracleG"] = dict(G=G2, oracle=truth, rounds=1)
    for k_ in list(VAR):
        if k_.startswith("oracle"): VAR["h" + k_] = dict(VAR[k_], fit_rows=half)      # honest oracle: fit on half the rows (true labels), score the other half
    for nm in sys.argv[4].split(","):
        kw = VAR[nm]
        LL, Tt, hist = self_train(d, T0, h, truth=truth, verbose=1, tag=nm, **kw)
        if "fit_rows" in kw: log(f"[e2 {m} {tag} st] {nm}: HONEST oracle top1 on rows not used for fitting: {(LL.argmax(1) == truth)[~half].mean():.4f} (start {(loglik(x, T0, L).argmax(1) == truth)[~half].mean():.4f}); on fitted rows {(LL.argmax(1) == truth)[half].mean():.4f}")
        log(f"[e2 {m} {tag} st] {nm}: hist {np.round(hist, 4).tolist()} | {fmt(metrics(LL, truth, Ts=(1.0, 1.5, 2.0, 3.0)))} ({time.time()-t0:.0f}s)")
        np.savez_compressed(D_ + f"cache/LL_{m}_{t}_{tag}_{nm.replace(' ', '').replace('+', '_').replace('(', '').replace(')', '').replace(',', '')}.npz", LL=LL.astype(np.float32), truth=truth)

if stage == "blend":
    g = np.load(D_ + f"cache/g2_{m}_{t}.npz"); rt = g["ridge_t"].astype(np.float64); rs = g["ridge_src"].astype(np.float64)
    for w in (0.0, 0.15, 0.3, 0.5, 1.0):
        r2 = d["Y"] - ((1 - w) * own + w * rs); t2_ = np.maximum(np.mean([(r2[a] * r2[b]).mean(0) for a in range(ns) for b in range(ns) if a < b], 0), 0); G_ = t2_ / (t2_ + sig)
        log(f"[e2 {m} {tag} blend] (1-{w})*CNN + {w}*shift-aware ridge, + G*rbar (mean G {G_.mean():.3f}): {ev((1 - w) * Em + w * rt + G_ * r2.mean(0), Ts=(1.5,))}")

if stage == "st2":
    T0 = Em + Gn * rbar; B = p["B"]; g = np.load(D_ + f"cache/g2_{m}_{t}.npz"); G2 = g["G2"].astype(np.float64); rt = g["ridge_t"].astype(np.float64); rs = g["ridge_src"].astype(np.float64); w = 0.2
    r2 = d["Y"] - ((1 - w) * own + w * rs); t2_ = np.maximum(np.mean([(r2[a] * r2[b]).mean(0) for a in range(ns) for b in range(ns) if a < b], 0), 0); G_ = t2_ / (t2_ + sig); T0b = (1 - w) * Em + w * rt + G_ * r2.mean(0)
    VAR = {"G": dict(G=G2), "Gx4": dict(G=G2, xfit=4), "BGx4": dict(B=B, G=G2, xfit=4), "bl_G": dict(G=G2, T0=T0b), "bl_BG": dict(G=G2, B=B, T0=T0b), "bl_BGx4": dict(G=G2, B=B, T0=T0b, xfit=4), "bl_Gx4": dict(G=G2, T0=T0b, xfit=4),
           "bl_BG_t15": dict(G=G2, B=B, T0=T0b, temp=1.5), "bl_BG_t3": dict(G=G2, B=B, T0=T0b, temp=3.0), "bl_BG_l2e5": dict(G=G2, B=B, T0=T0b, lamG=2e5), "bl_BG_l1e6": dict(G=G2, B=B, T0=T0b, lamG=1e6)}
    for nm in sys.argv[4].split(","):
        kw = dict(VAR[nm]); T0_ = kw.pop("T0", T0); LL, Tt, hist = self_train2(d, T0_, h, truth=truth, verbose=1, tag=nm, **kw)
        log(f"[e2 {m} {tag} st2] {nm}: hist {np.round(hist, 4).tolist()} | {fmt(metrics(LL, truth, Ts=(1.0, 1.5, 2.0, 3.0)))} ({time.time()-t0:.0f}s)")
        np.savez_compressed(D_ + f"cache/LL_{m}_{t}_{tag}_st2_{nm}.npz", LL=LL.astype(np.float32), truth=truth)

if stage == "t2b":   # exp_t2b recipe re-implemented with CLEAN ingredients: (2/3 blind CNN at the label-free delta + 1/3 shift-aware ridge) + scalar EB, then
    # exp_t2-style self-training (per-unit gain, source-session deviation encoders, ridge delta on multitask Gabor features), 10 rounds / 5 rounds
    g = np.load(D_ + f"cache/g2_{m}_{t}.npz"); G2 = g["G2"].astype(np.float64); rt = g["ridge_t"].astype(np.float64); rs = g["ridge_src"].astype(np.float64); dv = g["devs"].astype(np.float64); w = 1 / 3
    r2 = d["Y"] - ((1 - w) * own + w * rs); t2_ = np.maximum(np.mean([(r2[a] * r2[b]).mean(0) for a in range(ns) for b in range(ns) if a < b], 0), 0); G_ = t2_ / (t2_ + sig); T0b = (1 - w) * Em + w * rt + G_ * r2.mean(0)
    kw = dict(rounds=10, lamG=5e5, temp=2.0, gk=0.05, lamA=30.0) if m == "mice1" else dict(rounds=5, lamG=1e6, temp=1.0, gain=False, lamA=300.0)
    LL, Tt, hist = self_train(d, T0b, h, A=dv, G=G2, truth=truth, verbose=1, tag="t2b-clean", **kw)
    log(f"[e2 {m} {tag} t2b-recipe, clean ingredients] hist {np.round(hist, 4).tolist()} | {fmt(metrics(LL, truth, Ts=(1.0, 1.5, 2.0, 3.0), do_hung=True))} ({time.time()-t0:.0f}s)")
    np.savez_compressed(D_ + f"cache/LL_{m}_{t}_{tag}_t2bclean.npz", LL=LL.astype(np.float32), truth=truth)
