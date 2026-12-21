"""ENC2 CNN (STN, p1) in the held-out-session proxy: target prediction = readouts of the SOURCE sessions (k != s) evaluated at session s's
position (enc2 s5 grid, bilinear in the integer grid; position in enc2's gauge given on the command line = labelled value from SHIFTS.md v4).
Leak caveat: chars are cross-fitted, but the shared core / STN were trained with session-s responses of other chars.
Blends with the round-1 CNN and the shift-aware ridge; scalar EB on pooled source residuals."""
from t2s import *
from st import get_enc
m, s, dx, dy, gx, gy = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
b = base(m, s); se = fit(m, s); x = b["xt"].mean(1); N, D = x.shape; truth = np.arange(N); Sw = b["Sw"]; sig = np.diag(Sw)
ms = b["ms"]; ns = len(ms); n = 4 * ns; Sws = 0.5 * Sw + 0.5 * dg(Sw); src = [k for k in b["src"] if k < 4]; pooled = b["pooled"]
def ev(T, extra=None):
    Si = tinv(Sws / 4 + (np.diag(extra) if extra is not None else 0) + 0.05 * np.eye(D)); return (fmahal(x, T, Si).argmax(1) == truth).mean()
def cnn2_at(m, gx, gy, readouts):
    G = np.load(f"/home/user/work/exp_enc2/s5_{m}.npz", mmap_mode="r")["s5_b5_shift"]; x0, y0 = int(np.floor(gx)), int(np.floor(gy)); fx, fy = gx - x0, gy - y0; out = 0
    for xx, wx in ((x0, 1 - fx), (x0 + 1, fx)):
        for yy, wy in ((y0, 1 - fy), (y0 + 1, fy)):
            if wx * wy > 1e-6: out = out + wx * wy * G[int(np.clip(yy, -3, 3)) + 3, int(np.clip(xx, -3, 3)) + 3][readouts].mean(0).astype(np.float64)
    return out
e_mt = predict_cf(se, dx, dy); e_mt_src = se["ecf"].mean(0); cnn1 = get_enc(m, s, "cnn", b)
c2t = cnn2_at(m, gx, gy, src); c2t_shared = cnn2_at(m, gx, gy, [4]); c2src = np.load(f"/home/user/work/exp_enc2/pred_{m}.npz")["b5_cnn2_cf"][src].mean(0).astype(np.float64)
def rep(name, et, es):
    r = pooled - es; tau2 = np.clip((r ** 2).mean(0) - sig / n, 1e-5, None); k = tau2 / (tau2 + sig / n)
    log(f"[blend3 {m} s{s+1}] {name}: enc-only top1 {ev(et):.4f} | EB top1 {ev(et + k * r, tau2 * (1 - k)):.4f}")
rep("cnn2 src-readouts @target", c2t, c2src); rep("cnn2 shared-readout @target (leaky)", c2t_shared, c2src)
for w2, w1, wm in ((0.5, 0, 0.5), (0.5, 0.25, 0.25), (0.34, 0.33, 0.33), (0.6, 0.2, 0.2), (0.7, 0.3, 0)):
    rep(f"cnn2 {w2} + cnn1 {w1} + shift-mt {wm}", w2 * c2t + w1 * cnn1 + wm * e_mt, w2 * c2src + w1 * cnn1 + wm * e_mt_src)
