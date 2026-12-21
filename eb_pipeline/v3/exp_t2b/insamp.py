"""In-sample (all chars) encoder fits as T2 templates: the chars are seen, so smoothing the pooled means with the encoder in-sample is legitimate."""
from t2b import *
m, s = sys.argv[1], int(sys.argv[2]); b = base(m, s); x = b["xt"].mean(1); N, D = x.shape; truth = np.arange(N); Sw = b["Sw"]; pooled = b["pooled"]
Sws = 0.5 * Sw + 0.5 * dg(Sw); Si = tinv(Sws / 4 + 0.05 * np.eye(D)); ev = lambda T: (fmahal(x, T, Si).argmax(1) == truth).mean()
A0 = feats_at(0, 0)
log(f"[insamp {m} s{s+1}] cross-fitted mt {ev(b['e_cf']):.4f} scalarEB {ev(b['T0']):.4f} | in-sample mt (5000/50000) {ev(b['e_full0']):.4f}")
for lam1, lam2 in ((5000, 20000), (5000, 8000), (5000, 3000), (2000, 8000), (2000, 3000), (1000, 1000)):
    e = mt_pred(mt_fit(A0, pooled, lam1, lam2), A0); log(f"   in-sample mt lam1={lam1} lam2={lam2}: top1 {ev(e):.4f}")
