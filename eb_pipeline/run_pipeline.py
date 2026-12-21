"""End-to-end CPU pipeline: encoding-model + empirical-Bayes template decoder for all three tasks.

Usage:
  python eb_pipeline/run_pipeline.py --data /path/to/official_data --font /path/to/SourceHanSansSC-Regular.otf \
      --level1 /path/to/level-1.txt --out out_dir [--validate]

Method (see eb_pipeline/README.md for the measurements behind each choice):
  * features : sqrt spike counts in 4 windows (45-95, 95-145, 145-195, 195-250 ms) per unit, z-scored per session
  * encoder  : kernel ridge from a Gabor-energy bank (6 scales x 8 orientations) + 12x12 pixels to the features
  * templates: empirical-Bayes shrinkage of per-character mean responses toward the cross-fitted encoder prediction
  * decoder  : Gaussian likelihood with shrunk full noise covariance, one-to-one (Hungarian) assignment
  * Task 1   : exact font-rendered 340-candidate dictionary, cross-session shared-residual EM (+ residual refit)
  * output   : the crisp binary glyph of the assigned character (the metric punishes any blur)
"""
import argparse, base64, csv, io, json, os, sys, time, zipfile
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

torch.set_num_threads(os.cpu_count() or 4)
MICE = {"mice1": 134, "mice2": 78}
BINS = [(9, 19), (19, 29), (29, 39), (39, 50)]  # in 5 ms bins
RARE40 = list("叿妅屾吢坔吅圸忎岄沝奀沯旵呇圼炏圭弜吙夼砳孖圲汖昍杳㺭斦旲旻牪杲玨杄屸灴夶坓砇杕")
SCALES = ((4, 1.7, 8), (6, 2.5, 8), (10, 4, 8), (16, 6.5, 6), (26, 10, 4), (40, 16, 3))


# ----------------------------------------------------------------------------- data
def load_block(path, nu):
    d = np.load(path)
    tp, ss, ui = d["trial_ptr"], d["spike_samples"], d["unit_index"]
    nt = len(tp) - 1
    tr = np.repeat(np.arange(nt), np.diff(tp))
    X = np.zeros((nt, nu, 50), np.float32)
    np.add.at(X, (tr, ui, np.minimum(ss // 150, 49)), 1)
    F_ = np.sqrt(np.stack([X[..., a:b].sum(-1) for a, b in BINS], -1)).reshape(nt, -1)
    return F_, [str(s) for s in d["sample_ids"]], (d["target"] if "target" in d.files else None)


def load_train(root, m):
    out = []
    for s in range(1, 5):
        Fm, _, y = load_block(f"{root}/train/{m}/session{s}.npz", MICE[m])
        out.append(Fm[np.argsort(y, kind="stable")].reshape(2748, 4, -1))
    return np.stack(out)  # (session, char, rep, D)


# ----------------------------------------------------------------------------- images / encoder features
def render(ch, font):
    im = Image.new("L", (2000, 2000), 0)
    ImageDraw.Draw(im).text((1000, 1000), ch, fill=255, font=font, anchor="mm")
    g = im.crop(im.getbbox())
    c = Image.new("L", (2000, 2000), 0)
    c.paste(g, ((2000 - g.size[0]) // 2, (2000 - g.size[1]) // 2))
    return np.asarray(c.resize((500, 500), Image.Resampling.LANCZOS).resize((64, 64), Image.Resampling.LANCZOS))


def build_dictionary(train_u8, font_path, level1_path):
    font = ImageFont.truetype(font_path, 1600)
    L1 = [l.strip() for l in open(level1_path, encoding="utf8") if l.strip()][:3048]
    G = np.stack([render(c, font) for c in L1])
    a = (train_u8 >= 128).reshape(2748, -1).astype(np.float32)
    b = (G >= 128).reshape(len(G), -1).astype(np.float32)
    d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    r, c = linear_sum_assignment(d)
    assert d[r, c].max() == 0, "font renderer does not reproduce the training glyphs exactly"
    seen = np.zeros(len(G), bool)
    seen[c] = True
    un = np.flatnonzero(~seen)
    cand = np.concatenate([G[un], np.stack([render(ch, font) for ch in RARE40])])
    return (cand >= 128), [L1[i] for i in un] + RARE40


def image_features(imgs):
    I = torch.tensor(np.asarray(imgs, np.float32))[:, None]
    feats = []
    for lam, sg, pool in SCALES:
        k = int(4 * sg) | 1
        r = torch.arange(k) - k // 2
        yy, xx = torch.meshgrid(r, r, indexing="ij")
        for th in np.arange(8) * np.pi / 8:
            u = xx * np.cos(th) + yy * np.sin(th)
            env = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sg ** 2))
            ge = env * torch.cos(2 * np.pi * u / lam)
            go = env * torch.sin(2 * np.pi * u / lam)
            ge = ge - ge.mean()
            o = F.conv2d(I, torch.stack([ge, go])[:, None].float(), padding=k // 2)
            en = torch.sqrt(o[:, 0] ** 2 + o[:, 1] ** 2 + 1e-6)[:, None]
            feats.append(F.adaptive_avg_pool2d(en, pool).flatten(1))
    feats.append(3 * F.adaptive_avg_pool2d(I, 12).flatten(1))
    return torch.cat(feats, 1).numpy()


class KRidge:
    """Dual ridge with a cached eigendecomposition (cheap for many targets / penalties)."""

    def __init__(self, Ftr, Fte):
        mx, sx = Ftr.mean(0), Ftr.std(0) + 1e-6
        A = torch.tensor((Ftr - mx) / sx, dtype=torch.float64)
        B = torch.tensor((Fte - mx) / sx, dtype=torch.float64)
        K = A @ A.T
        self.ev, self.V = torch.linalg.eigh(K)
        self.Ktr, self.Kte = K, B @ A.T

    def __call__(self, Y, lam):
        my = Y.mean(0)
        al = self.V @ ((self.V.T @ torch.tensor(Y - my, dtype=torch.float64)) / (self.ev + lam)[:, None])
        return (self.Ktr @ al).numpy() + my, (self.Kte @ al).numpy() + my


class CV:
    """5-fold cross-fitted kernel ridge over characters with cached factorizations."""

    def __init__(self, Fm, folds):
        self.folds = folds
        self.kr = [KRidge(Fm[folds != f], Fm[folds == f]) for f in range(folds.max() + 1)]

    def __call__(self, Y, lam):
        P = np.zeros_like(Y)
        for f, kr in enumerate(self.kr):
            P[self.folds == f] = kr(Y[self.folds != f], lam)[1]
        return P


# ----------------------------------------------------------------------------- decoding utilities
def sinkhorn(LL, it=200):
    L = torch.tensor(LL, dtype=torch.float64)
    u = torch.zeros(L.shape[0], 1, dtype=torch.float64)
    v = torch.zeros(1, L.shape[1], dtype=torch.float64)
    for _ in range(it):
        u = -torch.logsumexp(L + v, 1, keepdim=True)
        v = -torch.logsumexp(L + u, 0, keepdim=True)
    return torch.exp(L + u + v).numpy()


def mahal(x, T, Si):
    return (x @ Si) @ T.T - 0.5 * np.einsum("cd,de,ce->c", T, Si, T)[None]


def zscore_sessions(Zt):
    mu = Zt.mean((1, 2))
    sd = Zt.std((1, 2)) + 1e-6
    return (Zt - mu[:, None, None]) / sd[:, None, None], mu, sd


def eb_template(trials, weights, cv, lam=5000):
    """trials: list of (N, r_k, D) arrays; weights per array. Returns template, posterior var, single-trial noise var."""
    num = sum(w * t.sum(1) for w, t in zip(weights, trials))
    den = sum(w * t.shape[1] for w, t in zip(weights, trials))
    pooled = num / den
    neff = den ** 2 / sum(w ** 2 * t.shape[1] for w, t in zip(weights, trials))
    sig = np.mean([(t - t.mean(1, keepdims=True)).reshape(-1, t.shape[2]).var(0) * t.shape[1] / (t.shape[1] - 1) for t in trials], 0)
    e = cv(pooled, lam)
    tau2 = np.clip(((pooled - e) ** 2).mean(0) - sig / neff, 1e-5, None)
    k = tau2 / (tau2 + sig / neff)
    return e + k * (pooled - e), tau2 * (1 - k), sig


def noise_cov(trials):
    D = trials[0].shape[2]
    c, n = np.zeros((D, D)), 0
    for t in trials:
        r = (t - t.mean(1, keepdims=True)).reshape(-1, D)
        c += r.T @ r * t.shape[1] / (t.shape[1] - 1)
        n += len(r)
    return c / n


def precision(cov, n_trials, tpost, shrink=0.5, ridge=0.05):
    dg = np.diag(np.diag(cov))
    return np.linalg.inv(((1 - shrink) * cov + shrink * dg) / n_trials + np.diag(tpost) + ridge * np.eye(len(cov)))


# ----------------------------------------------------------------------------- Task 3 / Task 2
def decode_task3(Z, s, x, cv, held_rep=None):
    """Z (S,N,4,D) z-scored train; x (N_test, D) single trials of session s (already z-scored with session stats)."""
    trials = [Z[k] for k in range(Z.shape[0])]
    if held_rep is not None:
        trials[s] = np.delete(Z[s], held_rep, 1)
    w = [2.0 if k == s else 1.0 for k in range(len(trials))]
    T, tpost, _ = eb_template(trials, w, cv)
    Si = precision(noise_cov([trials[s]]), 1, tpost, 0.5, 0.1)
    return mahal(x, T, Si)


def decode_task2(Ztr, x, n, cv):
    """Ztr (S,N,4,D) z-scored train sessions; x (N, D) n-trial means z-scored within the test session."""
    trials = [Ztr[k] for k in range(Ztr.shape[0])]
    T, tpost, _ = eb_template(trials, [1.0] * len(trials), cv)
    Si = precision(noise_cov(trials), n, tpost, 0.5, 0.05)
    return mahal(x, T, Si)


# ----------------------------------------------------------------------------- Task 1
def enc_two_stage(kr, Zpooled, ys_list, lam=(5000, 50000)):
    p_tr, p_te = kr(Zpooled, lam[0])
    out = []
    for ys in ys_list:
        a = ((p_tr - p_tr.mean(0)) * (ys - ys.mean(0))).sum(0) / ((p_tr - p_tr.mean(0)) ** 2).sum(0)
        b_tr = ys.mean(0) + a * (p_tr - p_tr.mean(0))
        b_te = ys.mean(0) + a * (p_te - p_tr.mean(0))
        r_tr, r_te = kr(ys - b_tr, lam[1])
        out.append((b_tr + r_tr, b_te + r_te))
    return out


def task1_prepare(Z, Ftr, Fc, folds):
    S, N, R, D = Z.shape
    ys = [Z[s].mean(1) for s in range(S)]
    SIG = [(Z[s] - ys[s][:, None]).reshape(-1, D).var(0) * R / (R - 1) for s in range(S)]
    RES = np.zeros((S, N, D), np.float32)
    for f in range(folds.max() + 1):
        tr = folds != f
        o = enc_two_stage(KRidge(Ftr[tr], Ftr[~tr]), Z[:, tr].mean((0, 2)), [y[tr] for y in ys])
        for s in range(S):
            RES[s][~tr] = ys[s][~tr] - o[s][1]
    tsh = np.clip(np.mean([(RES[a] * RES[b]).mean(0) for a in range(S) for b in range(S) if a != b], 0), 1e-5, None)
    ttot = np.stack([np.clip((RES[s] ** 2).mean(0) - SIG[s] / R, 1e-5, None) for s in range(S)])
    E = [o[1] for o in enc_two_stage(KRidge(Ftr, Fc), Z.mean((0, 2)), ys)]
    return dict(E=E, SIG=SIG, tsh=tsh, ttot=np.maximum(ttot, tsh[None]))


def task1_em(X, p, n, Fc, iters=6, refit=0.0):
    """X: list over sessions of (n_cand, D) sample means. Shared-residual EM across sessions of one mouse."""
    E, SIG, tsh, ttot = p["E"], p["SIG"], p["tsh"], p["ttot"]
    S, nc = len(X), E[0].shape[0]
    tss = np.maximum(ttot - tsh[None], 1e-6)
    X = [X[s] - X[s].mean(0) + E[s].mean(0) for s in range(S)]  # permutation-invariant block-offset correction
    LL = [(X[s] / (SIG[s] / n + ttot[s])) @ E[s].T - 0.5 * ((E[s] ** 2) / (SIG[s] / n + ttot[s])).sum(1)[None] for s in range(S)]
    cf = np.random.default_rng(5).integers(0, 5, nc)
    krs = [KRidge(Fc[cf != f], Fc[cf == f]) for f in range(5)] if refit else None
    for _ in range(iters):
        P = [sinkhorn(L) for L in LL]
        rho = [P[s].T @ X[s] - E[s] for s in range(S)]
        conf = [(P[s] ** 2).sum(0) for s in range(S)]
        LL = []
        for s in range(S):
            oth = [k for k in range(S) if k != s]
            prec = np.stack([conf[k][:, None] / (tss[k] + SIG[k] / n)[None] for k in oth])
            num = sum(prec[i] * rho[k] for i, k in enumerate(oth))
            pt = prec.sum(0)
            prior = 0
            if refit:
                raw = num / np.maximum(pt, 1e-9)
                wgt = np.sqrt(np.mean([conf[k] for k in oth], 0))[:, None]
                prior = np.zeros_like(raw)
                for f in range(5):
                    prior[cf == f] = krs[f](raw[cf != f] * wgt[cf != f], refit)[1]
            post = 1 / tsh[None] + pt
            T = E[s] + (num + prior / tsh[None]) / post
            v = (SIG[s] / n + tss[s])[None] + 1 / post
            LL.append(-(0.5 * np.log(v)).sum(1)[None] - 0.5 * ((X[s] ** 2) @ (1 / v).T - 2 * X[s] @ (T / v).T + ((T ** 2) / v).sum(1)[None]))
    return LL


# ----------------------------------------------------------------------------- submission
def write_submission(out_dir, preds):
    """preds: dict sample_id -> (64,64) bool/uint8 image."""
    os.makedirs(out_dir, exist_ok=True)
    png_zip, kag_zip = f"{out_dir}/submission.zip", f"{out_dir}/kaggle_submission.zip"
    for p in (png_zip, kag_zip):
        if os.path.exists(p):
            os.remove(p)
    order = sorted(preds, key=lambda s: (s.split("_pic")[0], int(s.split("_pic")[1])))
    with zipfile.ZipFile(png_zip, "w", zipfile.ZIP_STORED) as zp, zipfile.ZipFile(kag_zip, "w", zipfile.ZIP_DEFLATED) as zk:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["sample_id", "prediction"])
        for sid in order:
            b = io.BytesIO()
            Image.fromarray((np.asarray(preds[sid]) > 0).astype(np.uint8) * 255, mode="L").save(b, format="PNG")
            zp.writestr(f"{sid.split('_')[1]}/{sid}.png", b.getvalue())
            w.writerow([sid, base64.b64encode(b.getvalue()).decode("ascii")])
        zk.writestr("submission.csv", buf.getvalue())
    return png_zip, kag_zip


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--font", required=True)
    ap.add_argument("--level1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--validate", action="store_true", help="run held-out proxies with the official scorer instead of predicting")
    ap.add_argument("--baseline", default=os.path.join(os.path.dirname(__file__), "..", "baseline"))
    args = ap.parse_args()
    t0 = time.time()
    train_u8 = np.load(f"{args.data}/train/pictures.npz")["images"]
    glyph = train_u8 >= 128
    cand, cand_names = build_dictionary(train_u8, args.font, args.level1)
    Ftr, Fc = image_features(glyph), image_features(cand)
    folds = np.random.default_rng(0).integers(0, 5, 2748)
    cv = CV(Ftr, folds)
    print(f"[setup] dictionary {len(cand)} candidates, features {Ftr.shape} ({time.time()-t0:.0f}s)", flush=True)

    if args.validate:
        sys.path.insert(0, args.baseline)
        from src.ocf.score import score
        truth = np.arange(2748)
        rng = np.random.default_rng(0)
        sub = rng.permutation(2748)[:250]
        rep = {}
        for m in MICE:
            Z, _, _ = zscore_sessions(load_train(args.data, m))
            for s in (0, 3):
                LL = decode_task3(Z, s, Z[s][:, 3], cv, held_rep=3)
                a = linear_sum_assignment(-LL)[1]
                o = score(glyph[a[sub]].astype(np.float32), glyph[sub]).mean()
                rep[f"T3 proxy {m} s{s+1}"] = ((a == truth).mean(), o)
                print(f"[validate] T3 proxy {m} session{s+1}: top1(hungarian) {(a==truth).mean():.4f}  official OCF (250 samples) {o:.2f}", flush=True)
                Ztr = np.delete(Z, s, 0)
                LL = decode_task2(Ztr, Z[s].mean(1), 4, cv)
                a = linear_sum_assignment(-LL)[1]
                o = score(glyph[a[sub]].astype(np.float32), glyph[sub]).mean()
                rep[f"T2 proxy {m} s{s+1}"] = ((a == truth).mean(), o)
                print(f"[validate] T2 proxy {m} leave-session{s+1}-out: top1(hungarian) {(a==truth).mean():.4f}  official OCF (250 samples) {o:.2f}", flush=True)
        json.dump({k: [float(x) for x in v] for k, v in rep.items()}, open(f"{args.out}/validation.json", "w"), indent=1)
        return

    preds, diag = {}, {}
    for m, nu in MICE.items():
        Zt = load_train(args.data, m)
        Z, mu, sd = zscore_sessions(Zt)
        D = Z.shape[3]
        # ---- Task 3
        for s in range(4):
            x, ids, _ = load_block(f"{args.data}/test/task3/{m}/session{s+1}.npz", nu)
            LL = decode_task3(Z, s, (x - mu[s]) / sd[s], cv)
            a = linear_sum_assignment(-LL)[1]
            for i, sid in enumerate(ids):
                preds[sid] = glyph[a[i]]
            diag[f"task3_{m}_s{s+1}_argmax_eq_assign"] = float((LL.argmax(1) == a).mean())
        print(f"[task3] {m} done ({time.time()-t0:.0f}s)", flush=True)
        # ---- Task 2
        x, ids, _ = load_block(f"{args.data}/test/task2/{m}/session5.npz", nu)
        x = x.reshape(2748, 4, D)
        x = ((x - x.mean((0, 1))) / (x.std((0, 1)) + 1e-6)).mean(1)
        LL = decode_task2(Z, x, 4, cv)
        a = linear_sum_assignment(-LL)[1]
        for i, sid in enumerate(ids[::4] if len(ids) == 2748 * 4 else ids):
            preds[sid] = glyph[a[i]]
        print(f"[task2] {m} done ({time.time()-t0:.0f}s)", flush=True)
        # ---- Task 1
        p = task1_prepare(Z, Ftr, Fc, folds)
        X, IDS = [], []
        for s in range(4):
            x, ids, _ = load_block(f"{args.data}/test/task1/{m}/session{s+1}.npz", nu)
            X.append(((x.reshape(340, 20, D)) .mean(1) - mu[s]) / sd[s])
            IDS.append(ids)
        LL = task1_em(X, p, 20, Fc, iters=6, refit=3000.0 if m == "mice1" else 0.0)
        for s in range(4):
            a = linear_sum_assignment(-LL[s])[1]
            for i, sid in enumerate(IDS[s]):
                preds[sid] = cand[a[i]]
        print(f"[task1] {m} done ({time.time()-t0:.0f}s)", flush=True)

    n = {t: sum(k.startswith(f"test_{t}_") for k in preds) for t in ("task1", "task2", "task3")}
    assert n == {"task1": 2720, "task2": 5496, "task3": 21984}, n
    png_zip, kag_zip = write_submission(args.out, preds)
    json.dump(diag, open(f"{args.out}/diagnostics.json", "w"), indent=1)
    print(f"[done] {n} -> {kag_zip} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
