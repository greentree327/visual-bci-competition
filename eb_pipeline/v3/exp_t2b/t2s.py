"""Shift-aware build for self-training. build_s(m, s, tshift=(dx,dy), enc_extra=None)"""
from senc import *
# position (dx,dy) of each TRAIN session relative to the mean train position in ENC2's gauge (SHIFTS.md v4, labelled) -- used only to
# place a held-out training session on ENC2's prediction grid in the proxies; the real session 5 uses ENC2's label-free fit (s5_*_fit).
ENC2_POS = {"mice1": [(-2.96, 0.21), (-1.07, 1.70), (2.74, -2.19), (1.30, 0.27)], "mice2": [(0.76, -2.13), (-0.97, 2.37), (0.22, -0.38), (0.00, 0.14)]}
def cnn2_target(m, s, src):
    """ENC2 CNN (STN) prediction for the target session: mean of the SOURCE-session readouts under the target's transform (cross-fitted over chars)"""
    Z = np.load(f"/home/user/work/exp_enc2/s5_{m}.npz", mmap_mode="r")
    if s == 4: return Z["s5_b5_fit"][src].mean(0).astype(np.float64)
    G = Z["s5_b5_shift"]; gx, gy = ENC2_POS[m][s]; x0, y0 = int(np.floor(gx)), int(np.floor(gy)); fx, fy = gx - x0, gy - y0; out = 0
    for xx, wx in ((x0, 1 - fx), (x0 + 1, fx)):
        for yy, wy in ((y0, 1 - fy), (y0 + 1, fy)):
            if wx * wy > 1e-6: out = out + wx * wy * G[int(np.clip(yy, -3, 3)) + 3, int(np.clip(xx, -3, 3)) + 3][src].mean(0).astype(np.float64)
    return out
def build_s(m, s, tshift, rho=1.0, wcnn=0.0, wcnn2=0.0):
    b = base(m, s); se = fit(m, s); ms = b["ms"]; ns, N, D = ms.shape; Sw = b["Sw"]; sig = np.diag(Sw); n = ns * 4; mod = se["mods"][5]
    r = (ms - se["ecf"]).mean(0)                               # cross-fitted residual of each char at its own session positions, pooled
    tau2 = np.clip((r ** 2).mean(0) - sig / n, 1e-5, None); k_ = tau2 / (tau2 + sig / n)
    e_t = predict_cf(se, *tshift)                              # cross-fitted prediction at the target position
    if wcnn2 > 0:  # 3-way blend: ENC2 CNN at the target transform + round-1 CNN + shift-aware ridge
        src = [q for q in b["src"] if q < 4]; cnn = np.load(f"/home/user/work/exp_enc/pred_{m}.npz")["b5_cnn_cf"][src].mean(0).astype(np.float64)
        c2s = np.load(f"/home/user/work/exp_enc2/pred_{m}.npz")["b5_cnn2_cf"][src].mean(0).astype(np.float64); wm = 1 - wcnn - wcnn2
        e_t = wcnn2 * cnn2_target(m, s, src) + wcnn * cnn + wm * e_t; r = b["pooled"] - (wcnn2 * c2s + wcnn * cnn + wm * se["ecf"].mean(0))
        tau2 = np.clip((r ** 2).mean(0) - sig / n, 1e-5, None); k_ = tau2 / (tau2 + sig / n)
    elif wcnn > 0:   # blend with the exp_enc round-1 CNN (cross-fitted over chars; mean of the SOURCE-session readouts; position-blurred)
        cnn = np.load(f"/home/user/work/exp_enc/pred_{m}.npz")["b5_cnn_cf"][[q for q in b["src"] if q < 4]].mean(0).astype(np.float64)
        e_t = wcnn * cnn + (1 - wcnn) * e_t; r = b["pooled"] - (wcnn * cnn + (1 - wcnn) * se["ecf"].mean(0))
        tau2 = np.clip((r ** 2).mean(0) - sig / n, 1e-5, None); k_ = tau2 / (tau2 + sig / n)
    T = e_t + rho * k_ * r
    At = feats_clip(*tshift); G2 = (At - mod["a0"]) @ mod["M"]
    # per-source-session deviation encoders (ridge on multitask features at that session's position), predicted at the target position
    devs = []
    for k in range(ns):
        Gk = (feats_clip(*se["shifts"][k]) - mod["a0"]) @ mod["M"]; g0 = Gk.mean(0); Gc = Gk - g0
        W = tsolve(Gc.T @ Gc + 50000.0 * np.eye(Gc.shape[1]), Gc.T @ ((ms[k] - se["ecf"][k]) - r))
        devs.append((G2 - g0) @ W)
    return dict(T=T, e=e_t, tpost=tau2 * (1 - k_), Sw=Sw, xt=b["xt"], G2=G2, devs=np.stack(devs), r=r, k=k_)
if __name__ == "__main__":
    import json
    m, s, dx, dy, tag = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]; over = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
    rho = over.pop("rho", 1.0); wcnn = over.pop("wcnn", 0.0); wcnn2 = over.pop("wcnn2", 0.0); d = build_s(m, s, (dx, dy), rho=rho, wcnn=wcnn, wcnn2=wcnn2); N = len(d["T"]); truth = np.arange(N) if s < 4 else None; t0 = time.time()
    a0 = (ll0(d).argmax(1) == truth).mean() if s < 4 else refagree(m, ll0(d).argmax(1))[0]
    LL, Tt, hist = run_st(m, d, truth=truth, **over)
    P = objectives(LL, T=over.get("temp", CFG[m]["temp"]))[2]; ps = P.argmax(1)
    if s < 4: log(f"[t2s {m} s{s+1} target shift ({dx},{dy}) rho={rho} wcnn={wcnn} wcnn2={wcnn2} {over}] init top1 {a0:.4f} | top1/round {np.round(hist, 4).tolist()} | hungarian {(hung(LL) == truth).mean():.4f} sinkhorn-argmax {(ps == truth).mean():.4f} meanmaxP {P.max(1).mean():.3f} ({time.time()-t0:.0f}s)")
    else: log(f"[t2s {m} s5 target shift ({dx},{dy}) rho={rho} wcnn={wcnn} wcnn2={wcnn2} {over}] init ref-agree {a0:.4f} | final ref-agree argmax {refagree(m, LL.argmax(1))[0]:.4f} sinkhorn-argmax {refagree(m, ps)[0]:.4f} meanmaxP {P.max(1).mean():.3f} ({time.time()-t0:.0f}s)")
    np.savez_compressed(D_ + f"t2s_{m}_{s}_{tag}.npz", LL=LL.astype(np.float32), Tt=Tt.astype(np.float32))
