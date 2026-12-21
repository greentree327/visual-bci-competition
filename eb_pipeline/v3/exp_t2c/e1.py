"""E1: clean proxy (target = train session 4, in-sample session-4-blind model nos4): label-free delta, basic templates."""
from lib2c import *
m = sys.argv[1]; t = 3; d = load(m, t); mi = d["mi"]; x = d["xt"].mean(1); truth = d["truth"]; t0 = time.time()
enc = EncSet([E2 + "nos4_f-1_s0.pt"], cf=False); log(f"[e1 {m}] core feats {time.time()-t0:.0f}s; learned source transforms (dx,dy,ls) {np.round(enc.th(mi), 2).tolist()}")
cfp = np.load(f"/home/user/work/exp_enc2/pred_{m}.npz")["b5_cnn2_cf"]; Zm = load_train(m, "b5")[0]
h = np.maximum(np.mean([((Zm[s].mean(1) - cfp[s]) ** 2).mean(0) - Zm[s].var(1, ddof=1).mean(0) / 4 for s in d["src"]], 0), 0.01)   # variance scale only (non-blind cf)
dl, best, cache = fit_delta(enc, d, h, verbose=True)
ks = sorted(cache, key=lambda k: -cache[k][1])[:3]; log(f"[e1 {m}] label-free delta {np.round(dl,3).tolist()} top1 there {cache[tuple(np.round(dl,3))][1]:.4f}; best-top1 evaluated deltas {[(k, round(cache[k][1],4)) for k in ks]}; at zero {cache[(0.0,0.0,0.0)][1]:.4f}")
E = enc.common(mi, dl); own = enc.own(mi); res = d["Y"] - own; ns = 12
tau2 = np.maximum(np.mean([(res[a] * res[b]).mean(0) for a in range(3) for b in range(3) if a < b], 0), 0); sig = d["V"].mean(0) / ns; Gn = tau2 / (tau2 + sig); rbar = res.mean(0)
log(f"[e1 {m}] in-sample residual: mean tau2 {tau2.mean():.4f} sig {sig.mean():.4f} mean G {Gn.mean():.3f} | h mean {h.mean():.4f}")
for nm, T, hv in (("A shared", E[3], h), ("A' mean of source readouts", E[:3].mean(0), h), ("B shared+G*rbar", E[3] + Gn * rbar, h), ("B' meanro+G*rbar", E[:3].mean(0) + Gn * rbar, h),
                  ("B'' meanro+rbar", E[:3].mean(0) + rbar, h), ("A' h*0.5", E[:3].mean(0), 0.5 * h), ("A' h*2", E[:3].mean(0), 2 * h)):
    LL = loglik(x, T, whitener(d["C"], hv)); log(f"[e1 {m} s4 blind in-sample] {nm}: {fmt(metrics(LL, truth, Ts=(1.0, 2.0)))}")
log(f"[e1 {m}] done {time.time()-t0:.0f}s")
