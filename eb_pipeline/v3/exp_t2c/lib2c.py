"""STREAM T2C library: CNN-encoder templates at an arbitrary target transform, label-free transform fit, LL, Sinkhorn, metrics.
Conventions: features b5 (5 x ~42 ms, Anscombe), z-scored per session (target block on its own unlabeled trials); D = units*5 (unit-major).
delta = (dx right px, dy down px, log-scale) relative to the mean transform of the model's ACTIVE train sessions."""
import os, sys, time
os.environ.setdefault("NT", "1"); NT = int(os.environ["NT"])
os.environ["OMP_NUM_THREADS"] = str(NT); os.environ["MKL_NUM_THREADS"] = str(NT)
sys.path.insert(0, "/home/user/work/exp_enc"); sys.path.insert(0, "/home/user/work/exp_t2c")
import numpy as np, torch
from common import IMG, FOLDS, MICE, O, feat, load_train, noise_cov      # exp_enc/common (imports run_pipeline -> resets threads)
torch.set_num_threads(NT)
from cnn2 import Enc, shift
from scipy.optimize import linear_sum_assignment
HEAD = os.environ.get("HEAD", "b5"); NBIN = 5 if HEAD == "b5" else 4; HS = "" if HEAD == "b5" else "_" + HEAD   # feature view
D_ = "/home/user/work/exp_t2c/"; ML = list(MICE); UL = list(MICE.values()); E2 = "/home/user/work/exp_enc2/models/"
def log(msg, f=D_ + "log.md"):
    print(msg, flush=True)
    with open(f, "a") as fh: fh.write(msg + "\n")
def zs(F): return (F - F.mean((0, 1))) / (F.std((0, 1)) + 1e-6)
def teigh(A): return torch.linalg.eigh(torch.as_tensor(A, dtype=torch.float64))
def tinv(A): return torch.linalg.inv(torch.as_tensor(A, dtype=torch.float64)).numpy()

# ---------------------------------------------------------------- encoders
def sload(f):
    """model files downloaded from the Kaggle GPU kernels (exp_gpu/dl) are loaded with the restricted unpickler (tensors + numpy arrays only)"""
    if "/exp_gpu/dl/" not in f: return torch.load(f, weights_only=False)
    import numpy.dtypes as _dt
    ok = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np._core.multiarray.scalar] + [getattr(_dt, k) for k in dir(_dt) if k.endswith("DType")]
    with torch.serialization.safe_globals(ok): return torch.load(f, weights_only=True)
class EncSet:
    """list of (net, char index array, TTA core features). cross-fitted set: every char is predicted by the model(s) that never saw it;
    in-sample set: every model predicts all chars (mean)."""
    def __init__(s, files, cf, head=None):
        head = HEAD if head is None else head
        s.items = []; s.cf = cf; s.head = head; X = torch.tensor(IMG)[:, None]
        for f in files:
            d = sload(f); net = Enc(d["cfg"]); net.load_state_dict(d["state"]); net.eval()
            idx = np.flatnonzero(FOLDS == d["fold"]) if cf else np.arange(2748)
            with torch.no_grad():
                F_ = torch.cat([sum(net.core(shift(X[idx[i:i + 256]], a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9 for i in range(0, len(idx), 256)])
            s.items.append((net, idx, F_))
        s.cnt = np.zeros(2748);
        for _, idx, _ in s.items: s.cnt[idx] += 1
        assert s.cnt.min() > 0; s.act = s.items[0][0].act; s.tsl = slice(4, 9) if head == "b5" else slice(0, 4)
    def _ro(s, net, ff, sl, si):
        """ff B,C,256 (already warped) -> B,U,nb for readout si (None = shared = mean over active sessions of g,b, no dW)"""
        p = torch.einsum("bcp,up->buc", ff, net.mask[sl]); w = net.W[sl] if si is None else net.W[sl] + net.dW[si, sl]
        y = torch.einsum("buk,ukt->but", torch.einsum("buc,ukc->buk", p, w), net.A[sl])
        y = y * net.g[net.act][:, sl].mean(0) + net.b[net.act][:, sl].mean(0) if si is None else y * net.g[si, sl] + net.b[si, sl]
        return y[:, :, s.tsl].reshape(len(y), -1)
    def common(s, mi, delta, readouts=None):
        """all requested readouts (default: active sessions + shared(None)) under ONE transform mean_act(th)+delta -> [len(readouts), 2748, D]"""
        u0 = sum(UL[:mi]); sl = slice(u0, u0 + UL[mi]); ro = (list(s.act) + [None]) if readouts is None else readouts
        out = torch.zeros(len(ro), 2748, UL[mi] * (5 if s.head == "b5" else 4)); d = torch.as_tensor(delta, dtype=torch.float32)
        with torch.no_grad():
            for net, idx, F_ in s.items:
                ff = net.warp(F_, net.th[mi, net.act].mean(0) + d).flatten(2)
                for j, si in enumerate(ro): out[j, idx] += s._ro(net, ff, sl, si)
        return (out / torch.tensor(s.cnt, dtype=torch.float32)[None, :, None]).numpy()
    def own(s, mi):
        """each active session readout under its OWN learned transform -> [n_act, 2748, D]"""
        u0 = sum(UL[:mi]); sl = slice(u0, u0 + UL[mi]); out = torch.zeros(len(s.act), 2748, UL[mi] * (5 if s.head == "b5" else 4))
        with torch.no_grad():
            for net, idx, F_ in s.items:
                for j, si in enumerate(s.act): out[j, idx] += s._ro(net, net.warp(F_, net.th[mi, si]).flatten(2), sl, si)
        return (out / torch.tensor(s.cnt, dtype=torch.float32)[None, :, None]).numpy()
    def th(s, mi):
        """learned per-session transforms relative to the active-session mean, averaged over models [n_act,3]"""
        return np.mean([(n.th[mi, n.act] - n.th[mi, n.act].mean(0)).detach().numpy() for n, _, _ in s.items], 0)

# ---------------------------------------------------------------- data
def load(m, t, seed=0):
    """t = 0..3: train session t+1 is the unlabeled target (rows permuted; truth = perm), sources = the other sessions; t = 4: real session 5.
    -> dict xt [N,4,D] target trials (z-scored on itself), Y [S,N,D] source char means (z, own session), V [S,D] per-trial noise var, src, truth, C"""
    Z, _, _ = load_train(m, HEAD); src = [k for k in range(4) if k != t]
    if t == 4:
        d = np.load(O + f"t2_{m}_5.npz"); xt = zs(feat(d["X"], HEAD)).astype(np.float64); truth = None; ids = d["ids"]
    else:
        perm = np.random.default_rng(100 + seed).permutation(2748); xt = Z[t][perm].astype(np.float64); truth = perm; ids = None
    Y = Z[src].mean(2).astype(np.float64); V = np.stack([Z[k].var(1, ddof=1).mean(0) for k in src]).astype(np.float64)
    return dict(xt=xt, Y=Y, V=V, src=src, truth=truth, C=noise_cov(xt.astype(np.float32)), ids=ids, m=m, t=t, mi=ML.index(m))

# ---------------------------------------------------------------- likelihood / decisions
def whitener(C, hv, n=4, a=0.5, ridge=0.0):
    ev, V = teigh((a * C + (1 - a) * np.diag(np.diag(C))) / n + np.diag(hv) + ridge * np.eye(len(C))); return ((V / ev.sqrt()) @ V.T)
def loglik(x, T, L, center=True):
    """x [M,D], T [N,D], L whitening -> LL [M,N] (row-constant terms dropped)"""
    T = torch.as_tensor(T, dtype=torch.float64); x = torch.as_tensor(x, dtype=torch.float64)
    if center: T = T - T.mean(0)
    tw = T @ L; xw = x @ L
    return (xw @ tw.T - 0.5 * (tw ** 2).sum(1)[None]).numpy()
def mixll(x, T, L):
    T = torch.as_tensor(T, dtype=torch.float64); x = torch.as_tensor(x, dtype=torch.float64); tw = (T - T.mean(0)) @ L; xw = x @ L
    LL = xw @ tw.T - 0.5 * (tw ** 2).sum(1)[None] - 0.5 * (xw ** 2).sum(1)[:, None]
    return float(torch.logsumexp(LL, 1).mean()), LL.numpy()
def sinkhorn(LL, T=1.0, it=60):
    L = torch.as_tensor(LL, dtype=torch.float64) / T; L = L - L.max(1, keepdim=True)[0]; v = torch.zeros(1, L.shape[1], dtype=torch.float64)
    for _ in range(it):
        u = -torch.logsumexp(L + v, 1, keepdim=True); v = -torch.logsumexp(L + u, 0, keepdim=True)
    u = -torch.logsumexp(L + v, 1, keepdim=True)
    return torch.exp(L + u + v).numpy()
def hung(LL): return linear_sum_assignment(-LL)[1]
def metrics(LL, truth, Ts=(1.0, 1.5, 2.0, 3.0), do_hung=False):
    """top-1 of raw argmax; per temperature: Sinkhorn-argmax accuracy and NLL of the true char under the Sinkhorn posterior"""
    out = dict(top1=float((LL.argmax(1) == truth).mean())); r = np.arange(len(LL))
    for T in Ts:
        P = sinkhorn(LL, T); out[f"sk{T}"] = float((P.argmax(1) == truth).mean()); out[f"nll{T}"] = float(-np.log(P[r, truth] + 1e-300).mean())
    if do_hung: out["hung"] = float((hung(LL) == truth).mean())
    return out
def fmt(o): return " ".join(f"{k} {v:.4f}" for k, v in o.items())

# ---------------------------------------------------------------- label-free target transform
def fit_delta(enc, d, hv, start=(0, 0, 0), slope=None, verbose=False, rad=4, scale=True):
    """maximise the marginal likelihood mean_i logsumexp_c N(x_i; b*T_c(delta), (0.5C+0.5diagC)/4+diag(hv)) of the 4-trial row means over
    delta (shared readout).  Integer grid +-rad for (dx,dy), then coordinate refinement (0.5, 0.25 px; log-scale 0.04, 0.02)."""
    x = d["xt"].mean(1); L = whitener(d["C"], hv); mi = d["mi"]; cache = {}; b = 1.0 if slope is None else slope
    def ev(dl):
        key = tuple(np.round(dl, 3))
        if key not in cache:
            T = enc.common(mi, list(key), readouts=[None])[0]; sc, LL = mixll(x, b * (T - T.mean(0)), L)
            cache[key] = (sc, float((LL.argmax(1) == d["truth"]).mean()) if d["truth"] is not None else np.nan)
        return cache[key][0]
    cur = np.array(start, float); best = ev(cur)
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            v = ev(np.array([dx, dy, cur[2]]))
            if v > best: best, cur = v, np.array([dx, dy, cur[2]], float)
    for steps in ([0.5, 0.5, 0.04], [0.25, 0.25, 0.02]):
        for rnd in range(4):
            imp = False
            for ax in range(3 if scale else 2):
                for sg in (1, -1):
                    while True:
                        c2 = cur.copy(); c2[ax] += sg * steps[ax]; v = ev(c2)
                        if v > best + 1e-6: best, cur, imp = v, c2, True
                        else: break
            if not imp: break
    if verbose: log(f"   fit_delta: best delta {np.round(cur, 3).tolist()} mixLL {best:.4f} (vs zero {cache[(0.0, 0.0, 0.0)][0] if (0.0, 0.0, 0.0) in cache else np.nan:.4f}), {len(cache)} evals")
    return cur, best, cache

# ---------------------------------------------------------------- cached encoder products for one (mouse, target, model set)
def pooled(enc, mi, delta, item=0):
    """masked-pooled channel activations of every unit at the target transform -> [2748, U, CH] (in-sample sets only: first model)"""
    net, idx, F_ = enc.items[item]; u0 = sum(UL[:mi]); sl = slice(u0, u0 + UL[mi])
    with torch.no_grad(): ff = net.warp(F_, net.th[mi, net.act].mean(0) + torch.as_tensor(delta, dtype=torch.float32)).flatten(2); p = torch.einsum("bcp,up->buc", ff, net.mask[sl])
    out = np.zeros((2748,) + tuple(p.shape[1:]), np.float32); out[idx] = p.numpy(); return out
def hscale(m, src, head=None):
    head = HEAD if head is None else head; return _hscale(m, src, head)
def _hscale(m, src, HEAD):
    """model-error variance scale per feature from the exp_enc2 cross-fitted predictions of the source sessions (a variance scale only)"""
    cfp = np.load(f"/home/user/work/exp_enc2/pred_{m}.npz")[HEAD + "_cnn2_cf"]; Zm = load_train(m, HEAD)[0]
    return np.maximum(np.mean([((Zm[s].mean(1) - cfp[s]) ** 2).mean(0) - Zm[s].var(1, ddof=1).mean(0) / 4 for s in src], 0), 0.01)
def prep(m, t, tag, files, cf, delta=None, want_pooled=True, h=None):
    """label-free delta (unless given), readouts at delta [n_act+1,N,D] (last = shared), own-transform predictions [n_act,N,D], pooled feats. cached."""
    cp = D_ + f"cache/prep_{m}_{t}_{tag}{HS}.npz"
    if os.path.exists(cp): return dict(np.load(cp))
    os.makedirs(D_ + "cache", exist_ok=True); d = load(m, t); mi = d["mi"]; enc = EncSet(files, cf); h = hscale(m, d["src"]) if h is None else h
    if delta is None: delta, best, _ = fit_delta(enc, d, h, verbose=True)
    out = dict(delta=np.asarray(delta, float), E=enc.common(mi, delta), own=enc.own(mi), th=enc.th(mi), h=h, act=np.array(enc.act))
    if want_pooled and not cf: out["B"] = np.concatenate([pooled(enc, mi, delta, j) for j in range(len(enc.items))], 2)
    np.savez(cp, **out); return out

def cnn_G(enc, d, delta, K=800, lam1=5000.0, alpha=0.99, item=0, pool=1):
    """global self-training features from the CNN: top-K PCs of the warped core feature maps (at the target transform), shaped by a
    multitask prior (population covariance of the source-session ridge weights, as exp_t2b/enc.mt_fit) -> [2748, K] float64"""
    net, idx, F_ = enc.items[item]; mi = d["mi"]; assert len(idx) == 2748
    with torch.no_grad():
        ff = net.warp(F_, net.th[mi, net.act].mean(0) + torch.as_tensor(delta, dtype=torch.float32))
        if pool > 1: ff = torch.nn.functional.avg_pool2d(ff, pool)
        X = ff.flatten(1).double(); X = X - X.mean(0)
    w, V = torch.linalg.eigh(X @ X.T); o = torch.argsort(w, descending=True)[:K]; A = V[:, o] * w[o].clamp(min=0).sqrt()      # PC scores [N,K]
    Y = torch.as_tensor(d["Y"].mean(0)); Yc = Y - Y.mean(0); I = torch.eye(K, dtype=torch.float64)
    lam = lam1 * float(torch.trace(A.T @ A) / K) / 1.0e3      # ridge scaled to the feature energy
    W0 = torch.linalg.solve(A.T @ A + lam * I, A.T @ Yc); Sg = W0 @ W0.T; Sg = Sg / torch.trace(Sg) * K; ww, VV = torch.linalg.eigh(Sg)
    M = VV * torch.sqrt(alpha * ww.clamp(min=0) + (1 - alpha))
    G = (A @ M).numpy(); return G * np.sqrt(1.87e7 / (G ** 2).sum())      # energy matched to exp_t2b's G2 so the same ridge scale applies

def prep_big(m, t, tag, files, chunk=4, nslot=2, delta=None):
    """prep for large in-sample model sets, BOTH views in one pass, bounded memory: models are processed in chunks of `chunk`; the label-free
    delta is fitted (b5 view) with the first chunk only; E / own / th are means over all models; slot features B from the first nslot models."""
    cps = {v: D_ + f"cache/prep_{m}_{t}_{tag}{'' if v == 'b5' else '_' + v}.npz" for v in ("b5", "w4")}
    if all(os.path.exists(c) for c in cps.values()): return
    assert HEAD == "b5", "run the b5 view first (it builds the prep caches of both views)"
    d = load(m, t); mi = d["mi"]; acc = {v: [0.0, 0.0] for v in cps}; th = 0.0; delta = None; B = None; t0 = time.time()
    for i in range(0, len(files), chunk):
        enc = EncSet(files[i:i + chunk], False, head="b5"); n = len(enc.items)
        if B is None:
            if delta is None: delta, best, _ = fit_delta(enc, d, hscale(m, d["src"]), verbose=True)
            B = np.concatenate([pooled(enc, mi, delta, j) for j in range(min(nslot, n))], 2)
        for v in cps:
            enc.head = v; enc.tsl = slice(4, 9) if v == "b5" else slice(0, 4); acc[v][0] = acc[v][0] + n * enc.common(mi, delta); acc[v][1] = acc[v][1] + n * enc.own(mi)
        th = th + n * enc.th(mi); act = np.array(enc.act); del enc; log(f"   prep_big {m} t{t} {tag}: {min(i + chunk, len(files))}/{len(files)} models ({time.time()-t0:.0f}s)")
    for v, c in cps.items():
        np.savez(c, delta=np.asarray(delta, float), E=(acc[v][0] / len(files)).astype(np.float32), own=(acc[v][1] / len(files)).astype(np.float32), th=th / len(files), h=hscale(m, d["src"], v), act=act, B=B)
def prep_any(m, t, tag, files, delta=None):
    if len(files) <= 4: return prep(m, t, tag, files, False, delta=delta)
    prep_big(m, t, tag, files, delta=delta); return dict(np.load(D_ + f"cache/prep_{m}_{t}_{tag}{HS}.npz"))
