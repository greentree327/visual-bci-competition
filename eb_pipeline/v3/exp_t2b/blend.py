"""EB templates from blends of the exp_enc CNN (cross-fitted, source-session readouts) and the shift-aware multitask ridge at the target position."""
from t2s import *
from st import get_enc
m, s, dx, dy = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); b = base(m, s); se = fit(m, s); x = b["xt"].mean(1); N, D = x.shape; truth = np.arange(N); Sw = b["Sw"]; sig = np.diag(Sw)
ms = b["ms"]; ns = len(ms); n = 4 * ns; pooled = b["pooled"]; Sws = 0.5 * Sw + 0.5 * dg(Sw)
def ev(T, extra=None):
    Si = tinv(Sws / 4 + (np.diag(extra) if extra is not None else 0) + 0.05 * np.eye(D)); return (fmahal(x, T, Si).argmax(1) == truth).mean()
cnn = get_enc(m, s, "cnn", b); e_t = predict_cf(se, dx, dy); e_src = se["ecf"].mean(0)
for w in (0.0, 0.3, 0.5, 0.7, 1.0):
    # target prediction: blend at target position; source-side prediction used for the residual: same blend at the source positions
    et = w * cnn + (1 - w) * e_t; es = w * cnn + (1 - w) * e_src; r = pooled - es
    tau2 = np.clip((r ** 2).mean(0) - sig / n, 1e-5, None); k = tau2 / (tau2 + sig / n)
    log(f"[blend {m} s{s+1} target ({dx},{dy})] w_cnn={w}: enc-only top1 {ev(et):.4f} | EB top1 {ev(et + k * r, tau2 * (1 - k)):.4f} | mean k {k.mean():.3f}")
