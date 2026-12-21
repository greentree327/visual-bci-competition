"""Label-free position of the target session: mixture marginal likelihood of the 4-trial means under shift-aware encoder templates
N(b * e_c(shift), Sws/4 + diag(h)) with slope b and model-error h calibrated (labelled, cross-fitted) on the SOURCE sessions."""
from senc import *
def target_shift(m, s, rad=4, verbose=True):
    b = base(m, s); se = fit(m, s); ms = b["ms"]; ns, N, D = ms.shape; Sw = b["Sw"]; sig = np.diag(Sw); x = b["xt"].mean(1); Sws = 0.5 * Sw + 0.5 * dg(Sw)
    cp = D_ + f"senc_scan_{m}_{s}.npy"
    if os.path.exists(cp): out = np.load(cp)
    else:
        E = se["ecf"].reshape(-1, D); Y = ms.reshape(-1, D); Ec = E - E.mean(0); Yc = Y - Y.mean(0); bsl = (Ec * Yc).sum(0) / (Ec ** 2).sum(0); h = np.clip(((Yc - bsl * Ec) ** 2).mean(0) - sig / 4, 1e-4, None)
        Si = tinv(Sws / 4 + np.diag(h) + 0.05 * np.eye(D)); out = np.zeros((2 * rad + 1, 2 * rad + 1, 2)); truth = np.arange(N) if s < 4 else None; xc = x - x.mean(0)
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                e = predict_cf(se, dx, dy); LL = fmahal(xc, bsl * (e - e.mean(0)), Si)
                out[dy + rad, dx + rad] = [float((torch.logsumexp(torch.tensor(LL), 1) - np.log(N)).mean()), (LL.argmax(1) == truth).mean() if truth is not None else np.nan]
        np.save(cp, out)
    sp = subpix(out[:, :, 0], rad)
    return (float(sp[0]), float(sp[1])), out
