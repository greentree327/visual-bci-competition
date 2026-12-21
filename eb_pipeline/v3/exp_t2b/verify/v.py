"""Adversarial verification of T2B. usage: v.py init M S | v.py st M S VARIANT | v.py real M
All target rows are randomly permuted (seed 11) before anything sees them; truth is only used for scoring."""
import os, sys, time
V = "/home/user/work/exp_t2b/verify/"
sys.path.insert(0, "/home/user/work/exp_t2b"); sys.path.insert(0, "/home/user/work/exp_t3")
import lib; lib.log.__defaults__ = (V + "vlog.md",)
import common; common.log.__defaults__ = (V + "vlog_st.md",)
from t2s import *
import t2b, senc, tshift as tsh, t2s
from lib import log
assert log.__defaults__[0].startswith(V)
E2 = "/home/user/work/exp_enc2/"
def gridat(G, gx, gy, src):
    x0, y0 = int(np.floor(gx)), int(np.floor(gy)); fx, fy = gx - x0, gy - y0; out = 0
    for xx, wx in ((x0, 1 - fx), (x0 + 1, fx)):
        for yy, wy in ((y0, 1 - fy), (y0 + 1, fy)):
            if wx * wy > 1e-6: out = out + wx * wy * G[int(np.clip(yy, -3, 3)) + 3, int(np.clip(xx, -3, 3)) + 3][src].mean(0).astype(np.float64)
    return out
def build_v(m, s, tshift, kind, pos, wcnn, wcnn2, perm):
    """copy of t2s.build_s with a selectable ENC2 source: kind = cf (s5 grid, cross-fit chars, core saw all sessions),
    in (s5in: all chars in-sample, core saw all 4 sessions), blind (s4blind: all chars in-sample, core never saw session 4)"""
    b = base(m, s); se = fit(m, s); ms = b["ms"]; ns, N, D = ms.shape; Sw = b["Sw"]; sig = np.diag(Sw); n = ns * 4; mod = se["mods"][5]
    src = [q for q in b["src"] if q < 4]; wm = 1 - wcnn - wcnn2
    e_t = predict_cf(se, *tshift)
    cnn = np.load(f"/home/user/work/exp_enc/pred_{m}.npz")["b5_cnn_cf"][src].mean(0).astype(np.float64) if wcnn > 0 else 0.0
    if kind == "cf": G = np.load(E2 + f"s5_{m}.npz", mmap_mode="r")["s5_b5_shift"]; c2s = np.load(E2 + f"pred_{m}.npz")["b5_cnn2_cf"][src].mean(0).astype(np.float64)
    else:
        Z = np.load(E2 + ("s5in" if kind == "in" else "s4blind") + f"_{m}.npz", mmap_mode="r"); G = Z["b5_shift"]; c2s = Z["b5_own"][src].mean(0).astype(np.float64)
    r = b["pooled"] - (wcnn2 * c2s + wcnn * cnn + wm * se["ecf"].mean(0))
    tau2 = np.clip((r ** 2).mean(0) - sig / n, 1e-5, None); k_ = tau2 / (tau2 + sig / n)
    At = feats_clip(*tshift); G2 = (At - mod["a0"]) @ mod["M"]; devs = []
    for k in range(ns):
        Gk = (feats_clip(*se["shifts"][k]) - mod["a0"]) @ mod["M"]; g0 = Gk.mean(0); Gc = Gk - g0
        W = tsolve(Gc.T @ Gc + 50000.0 * np.eye(Gc.shape[1]), Gc.T @ ((ms[k] - se["ecf"][k]) - r)); devs.append((G2 - g0) @ W)
    d = dict(tpost=tau2 * (1 - k_), Sw=Sw, xt=b["xt"][perm], G2=G2, devs=np.stack(devs), r=r, k=k_)
    mk = lambda p: wcnn2 * gridat(G, p[0], p[1], src) + wcnn * cnn + wm * e_t + k_ * r
    if pos is None:   # label-free: mixture marginal likelihood of the template over the integer grid (no truth)
        M = np.zeros((7, 7)); Si = tinv((0.5 * Sw + 0.5 * dg(Sw)) / 4 + np.diag(d["tpost"]) + 0.05 * np.eye(D)); xm = d["xt"].mean(1)   # same matrix as t2b.ll0
        for iy in range(-3, 4):
            for ix in range(-3, 4):
                L = torch.tensor(fmahal(xm, mk((ix, iy)), Si)); M[iy + 3, ix + 3] = float((torch.logsumexp(L, 1) - np.log(N)).mean())
        pos = tuple(float(v) for v in subpix(M, 3)); d["scan"] = M
    d["T"] = mk(pos); d["pos"] = pos
    return d
def ev(LL, truth, T, tag, save=None):
    from decide import decide, sinkhorn_posterior
    P = sinkhorn_posterior(LL, T, iters=60)
    s = f"argmax {(LL.argmax(1) == truth).mean():.4f} hung {(hung(LL) == truth).mean():.4f} sk-argmax(T={T}) {(P.argmax(1) == truth).mean():.4f} maxP {P.max(1).mean():.3f}"
    if save: np.savez_compressed(V + save, LL=LL[np.argsort(truth)].astype(np.float32))
    return s
if __name__ == "__main__":
    mode, m = sys.argv[1], sys.argv[2]; TEMP = {"mice1": 2.0, "mice2": 1.5}[m]; t0 = time.time()
    perm = np.random.default_rng(11).permutation(2748)
    if mode in ("init", "st"):
        s = int(sys.argv[3]); sh, _ = tsh.target_shift(m, s); P2 = t2s.ENC2_POS[m][s]
        VAR = {"orig": ("cf", P2, .25, .5), "orig_lf": ("cf", None, .25, .5), "in3": ("in", None, .25, .5), "blind3": ("blind", None, .25, .5), "blind2": ("blind", None, 0.0, .5),
               "in2": ("in", None, 0.0, .5), "ridge": ("cf", P2, 0.0, 0.0), "r1ridge": ("cf", P2, .25, 0.0), "blind1": ("blind", None, 0.0, 1.0), "in1": ("in", None, 0.0, 1.0), "cf1": ("cf", P2, 0.0, 1.0)}
        for name in (sys.argv[4:] or ["orig", "in3", "blind3", "blind2", "ridge"]):
            kind, pos, wc, wc2 = VAR[name]; d = build_v(m, s, sh, kind, pos, wc, wc2, perm); L0 = ll0(d)
            msg = f"[v {mode} {m} s{s+1} {name}: enc2={kind} w=({wc2},{wc},{1-wc-wc2:.2f}) grid pos ({d['pos'][0]:+.2f},{d['pos'][1]:+.2f}) ridge pos ({sh[0]:+.2f},{sh[1]:+.2f}) PERMUTED rows] init: {ev(L0, perm, TEMP, name)}"
            if mode == "st":
                LL, Tt, hist = run_st(m, d, truth=perm); msg += f" | top1/round {np.round(hist, 4).tolist()} | final: {ev(LL, perm, TEMP, name, save=f'p_{m}_{s}_{name}.npz')}"
            log(msg + f" ({time.time()-t0:.0f}s)")
    elif mode == "real":
        # from-scratch rerun of final.py's real path with the session-5 rows permuted: base and the label-free scan are recomputed in verify/
        od = t2b.data
        def pdata(mm, ss, bins="b5"):
            Z, src = od(mm, ss, bins); assert ss == 4; Z = Z.copy(); Z[4] = Z[4][perm]; return Z, src
        pre = V + ("np_" if "noperm" in sys.argv[3:] else "p_"); t2b.D_ = pre; tsh.D_ = pre; t2b.data = pdata   # separate caches for permuted / unpermuted runs
        import importlib.util as iu; sp = iu.spec_from_file_location('t2b_final', '/home/user/work/exp_t2b/final.py'); final = iu.module_from_spec(sp); sp.loader.exec_module(final)   # NOT 'import final' (exp_t2/final.py shadows it)
        flags = sys.argv[3:]
        if "noperm" in flags: perm = np.arange(2748)
        if "initonly" in flags:
            sh, surf = tsh.target_shift(m, 4); d = t2s.build_s(m, 4, sh, wcnn=final.WCNN, wcnn2=final.WCNN2); LL0 = ll0(d); LL = LL0
        else: LL0, LL, hist, sh = final.run(m, 4)
        z = np.load(f"/home/user/work/exp_t2b/t2_{m}.npz")
        for nm, A, B in (("LL_init", LL0, z["LL_init"]), ("LL", LL, z["LL"])):
            B = B[perm].astype(np.float64); log(f"[v real {m} {flags}] {nm}: max|diff| {np.abs(A - B).max():.3e} (LL scale sd {B.std():.2f}); row-argmax equal {(A.argmax(1) == B.argmax(1)).mean():.4f}")
        log(f"[v real {m}] shift {np.round(sh, 3)} vs saved {np.round(z['shift_dxdy'], 3)} ({time.time()-t0:.0f}s)")
        np.savez_compressed(V + f"real_{m}_{'_'.join(flags) or 'perm'}.npz", LL=LL[np.argsort(perm)].astype(np.float32), LL0=LL0[np.argsort(perm)].astype(np.float32))
