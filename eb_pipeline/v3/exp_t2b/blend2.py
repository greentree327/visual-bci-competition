"""Residual-transfer templates with ENC2 CNN (cnn2_cf: cross-fitted over chars, each source session at its own fitted position):
et = e_mt(target pos) + w * mean_k (cnn2_cf[k] - e_mt(pos_k))   [CNN2's gain over the shift-aware ridge, transferred from the source positions]
then scalar EB on the per-session residuals ms[k] - (e_mt(pos_k) + w (cnn2_cf[k] - e_mt(pos_k)))."""
from t2s import *
from st import get_enc
m, s, dx, dy = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); b = base(m, s); se = fit(m, s); x = b["xt"].mean(1); N, D = x.shape; truth = np.arange(N); Sw = b["Sw"]; sig = np.diag(Sw)
ms = b["ms"]; ns = len(ms); n = 4 * ns; Sws = 0.5 * Sw + 0.5 * dg(Sw); src = [k for k in b["src"] if k < 4]
def ev(T, extra=None):
    Si = tinv(Sws / 4 + (np.diag(extra) if extra is not None else 0) + 0.05 * np.eye(D)); return (fmahal(x, T, Si).argmax(1) == truth).mean()
e_t = predict_cf(se, dx, dy); P2 = np.load(f"/home/user/work/exp_enc2/pred_{m}.npz"); cnn = get_enc(m, s, "cnn", b)
for key in ("b5_cnn2_cf", "b5_cnn2cal_cf", "b5_stack2_cf"):
    c2 = P2[key][src].astype(np.float64)
    for w, wc in ((1.0, 0.0), (0.7, 0.0), (0.5, 0.0), (0.5, 0.25), (0.35, 0.3)):
        es = se["ecf"] + w * (c2 - se["ecf"]) + wc * (cnn[None] - se["ecf"]); et = e_t + (es - se["ecf"]).mean(0); r = (ms - es).mean(0)
        tau2 = np.clip((r ** 2).mean(0) - sig / n, 1e-5, None); k = tau2 / (tau2 + sig / n)
        log(f"[blend2 {m} s{s+1} target ({dx},{dy})] {key} w={w} w_cnn1={wc}: enc-only top1 {ev(et):.4f} | EB top1 {ev(et + k * r, tau2 * (1 - k)):.4f}")
