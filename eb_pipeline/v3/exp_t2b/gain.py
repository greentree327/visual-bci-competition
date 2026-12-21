"""Item 4: per-row gain. (a) scale-marginalised likelihood: x ~ N(mean + a (T_c - mean), Sigma), a ~ N(1, sa^2), profile/marginal over a per (row, candidate).
(b) gain predicted from the row's projection on the top-k noise eigenvectors + population mean (regression fitted on SOURCE sessions with labels)
usage: gain.py mouse s t2s_file"""
from t2s import *
m, s, f = sys.argv[1], int(sys.argv[2]), sys.argv[3]; b = base(m, s); Tt = np.load(f)["Tt"].astype(np.float64); x = b["xt"].mean(1); N, D = x.shape; truth = np.arange(N); Sw = b["Sw"]
Sws = 0.5 * Sw + 0.5 * dg(Sw); Si = tinv(Sws / 4 + np.diag(base(m, s)["tpost"]) + 0.05 * np.eye(D))
mu = Tt.mean(0); tc = Tt - mu; xc = x - mu; TS = tc @ Si; proj = xc @ TS.T; nrm = (TS * tc).sum(1)[None]
LLb = proj - 0.5 * nrm; log(f"[gain {m} s{s+1} {os.path.basename(f)}] baseline top1 {(LLb.argmax(1) == truth).mean():.4f}")
for sa in (0.05, 0.1, 0.2, 0.4):
    p = 1 / sa ** 2; LLp = (proj + p) ** 2 / (2 * (nrm + p)); LLm = LLp - 0.5 * np.log(nrm + p)
    log(f"   (a) scale prior sd {sa}: profile top1 {(LLp.argmax(1) == truth).mean():.4f} | marginal top1 {(LLm.argmax(1) == truth).mean():.4f}")
# (b) on source sessions: true gain of each 4-trial row vs its template = (x Si t)/(t Si t); predictors = projections of the row residual on top-k noise eigvecs + mean
ms = b["ms"]; ns = len(ms); w, V = teigh(Sw); Vk = V[:, ::-1][:, :8]
ah = np.diagonal(proj) / nrm[0]; log(f"   target rows: ML gain vs own true template: mean {ah.mean():.3f} sd {ah.std():.3f} (sd expected from noise alone {np.sqrt((1 / nrm[0]).mean()):.3f})")
