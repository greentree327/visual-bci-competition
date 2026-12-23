"""Batched (multi-row) GPU port of render_job/run_render.py + olib2.py. Self-contained (numpy, scipy, torch).
Settings are the ones fixed on held-out data and are NOT changed; only the batching differs.
  python imggpu.py main JOBS.npz OUTDIR      (spawns one worker per GPU, merges checkpoints into OUTDIR/out_v9.npz)
  python imggpu.py worker I NW JOBS.npz PICTURES PART.npz
"""
import os, sys, time, subprocess
from itertools import product
import numpy as np, torch, torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from scipy.special import cosdg, sindg

TOPK = 32; ROUNDS = 3; STEPS = 10; LR = 0.35; REG_ITERS = 30; POWER = 1.6; GATE_ITERS = 40; SKIP_ABOVE = 0.4
ANGLES = tuple(sorted(range(-10, 11, 2), key=lambda angle: (abs(angle), angle)))
OFFSETS = tuple(sorted(product(range(-2, 3), repeat=2), key=lambda d: (d[0]**2 + d[1]**2, d)))
DEV = torch.device('cpu')
def set_device(d):
    global DEV; DEV = torch.device(d)

# ---------------- primitives (shared by the per-row reference path and the batched path) ----------------
def k1d(sigma, order=0):
    r = int(4 * sigma + 0.5); imp = np.zeros(2 * r + 1, np.float64); imp[r] = 1
    return torch.tensor(gaussian_filter1d(imp, sigma, order=order, mode='constant')[::-1].copy(), dtype=torch.float32)
_M = {}
def bmat(k, n, st):
    key = (id(k), n, st, str(DEV))
    if key not in _M:
        r = len(k) // 2; m = torch.zeros((n + st - 1) // st, n)
        for i in range(m.shape[0]):
            for j in range(max(0, i * st - r), min(n, i * st + r + 1)): m[i, j] = k[j - i * st + r]
        _M[key] = m.to(DEV)
    return _M[key]
def sep(x, ky, kx, st=1):
    return bmat(ky, x.shape[-2], st) @ x @ bmat(kx, x.shape[-1], st).T
G1 = k1d(1); G2 = k1d(2); G4 = k1d(4)
def blur(x, g): return sep(x, g, g)
def unit_mass(x):
    s = blur(x, G2); return s / s.sum((-2, -1), keepdim=True).clamp_min(1e-12)
E = 80
_C = {}
def grid(size):
    key = ('g', size, str(DEV))
    if key not in _C:
        v = torch.arange(size, dtype=torch.float32, device=DEV); _C[key] = torch.stack(torch.meshgrid(v, v, indexing='ij'))[None]
    return _C[key]
def rotation_index(size, angle):
    key = ('r', size, angle, str(DEV))
    if key not in _C:
        c, s = cosdg(angle), sindg(angle); rotation = np.array([[c, s], [-s, c]]); center = np.full(2, (size - 1) / 2)
        offset = center - rotation @ center; points = np.indices((size, size), dtype=np.float64).reshape(2, -1)
        coords = rotation @ points + offset[:, None]; valid = ((coords >= 0) & (coords <= size - 1)).all(axis=0)
        indices = np.floor(coords + 0.5).astype(np.int64).clip(0, size - 1); flat = indices[0] * size + indices[1]
        _C[key] = (torch.as_tensor(flat, device=DEV), torch.as_tensor(valid, device=DEV))
    return _C[key]
def nearest(image, coords):
    size = image.shape[-1]; valid = ((coords >= 0) & (coords <= size - 1)).all(dim=1)
    indices = torch.floor(coords + 0.5).long().clamp_(0, size - 1); flat = indices[:, 0] * size + indices[:, 1]
    return image.flatten(1).gather(1, flat.flatten(1)).reshape_as(image) * valid
def bilinear(image, coords):
    size = image.shape[-1]; valid = ((coords >= 0) & (coords <= size - 1)).all(dim=1, keepdim=True)
    normalized = (coords.flip(1).permute(0, 2, 3, 1) * (2 / (size - 1))) - 1
    return F.grid_sample(image, normalized, mode='bilinear', padding_mode='zeros', align_corners=True) * valid
def bound_field(flow):
    amplitude = flow.abs().amax((1, 2, 3), keepdim=True); flow = flow * (2 / amplitude.clamp_min(1e-12)).clamp_max(1)
    dy, dx = torch.gradient(flow, dim=(-2, -1))
    norm = (dy[:, 0].square() + dx[:, 0].square() + dy[:, 1].square() + dx[:, 1].square()).amax((-2, -1)).sqrt()
    return flow * (0.45 / norm.clamp_min(1e-12)).clamp_max(1)[:, None, None, None]
def _rot(t, angle):
    idx, valid = rotation_index(E, angle); return (t.flatten(1)[:, idx] * valid).reshape_as(t)
@torch.no_grad()
def smooth(fixed, target, iters=60):
    """fixed (1 or N,80,80), target (N,80,80); every quantity (bounds, best-so-far) is per element of N"""
    gr = grid(E); flow = torch.zeros((len(target), 2, E, E), device=DEV); mv = unit_mass(target)
    dy, dx = torch.gradient(mv, dim=(-2, -1)); f = torch.stack((mv, dy, dx), 1)
    best_err = (fixed - mv).square().sum((-2, -1)); best_flow = flow; warped = f
    for _ in range(iters):
        grad = warped[:, 1:]; res = fixed - warped[:, 0]
        den = grad[:, 0].square() + grad[:, 1].square() + res.square() + 1e-12
        delta = res[:, None] * grad / den[:, None]
        flow = bound_field(blur(flow + 0.8 * blur(delta, G4), G1))
        warped = bilinear(f, gr + flow)
        err = (fixed - warped[:, 0]).square().sum((-2, -1)); imp = err < best_err
        best_err = torch.where(imp, err, best_err); best_flow = torch.where(imp[:, None, None, None], flow, best_flow)
    return nearest(target, gr + best_flow)
XP = 8; H = E + 2 * XP; SC = (1, 2); KS = {s: (k1d(s, 0), k1d(s, 1), k1d(s, 2)) for s in SC}
def dfields(x, sc=SC):
    """x (N,96,96) -> (N,S,4,H,H)"""
    out = []
    for s in sc:
        g0, g1, g2 = KS[s]
        gxx = sep(x, g0, g2); gyy = sep(x, g2, g0); gxy = sep(x, g1, g1); h = 0.5 * (gxx + gyy)
        out.append(torch.stack([gxx, h + gxy, gyy, h - gxy], 1))
    return torch.stack(out, 1)
def energy(D, st): return sep((D * D).sum(2), G2, G2, st).clamp_min(0)
SHIFTS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
def finish(img, power=1.0):
    return np.round(np.clip(img, 0, 1)**power * 255).astype(np.uint8)

# ---------------- per-row reference path (olib2.py, device-aware, otherwise unchanged) ----------------
@torch.no_grad()
def ref_rigid(fixed, targets):
    K = len(targets); best_err = torch.full((K,), float('inf'), device=DEV); best = torch.zeros((K, 3), dtype=torch.long, device=DEV); rots = []
    for ai, angle in enumerate(ANGLES):
        rt = targets if angle == 0 else _rot(targets, angle); rots.append(rt)
        mv = F.pad(unit_mass(rt), (2,) * 4)
        for dy, dx in OFFSETS:
            err = (fixed - mv[:, 2 - dy:2 - dy + E, 2 - dx:2 - dx + E]).abs().sum((-1, -2))
            imp = err < best_err - 1e-10; best_err = torch.where(imp, err, best_err)
            best[imp, 0] = ai; best[imp, 1] = dy; best[imp, 2] = dx
        if angle == 0: simple = best.clone()
    opts = torch.stack(rots, 1); b = torch.arange(K, device=DEV); gr = grid(E)
    rg = nearest(opts[b, best[:, 0]], gr - best[:, 1:, None, None]); tr = nearest(targets, gr - simple[:, 1:, None, None])
    return rg, tr, (best != simple).any(1)
@torch.no_grad()
def ref_register(img, targets, iters=60):
    fixed = unit_mass(F.pad(img[None], (8,) * 4)); t = F.pad(targets, (8,) * 4)
    rg, tr, dif = ref_rigid(fixed, t); fit = smooth(fixed, rg, iters); sel = torch.where(dif)[0]
    if len(sel):
        alt = smooth(fixed, tr[sel], iters)
        e0 = (fixed - unit_mass(fit[sel])).square().sum((-2, -1)); e1 = (fixed - unit_mass(alt)).square().sum((-2, -1))
        ch = e1 < e0 - 1e-12; fit[sel] = torch.where(ch[:, None, None], alt, fit[sel])
    return fit
class RefAligned:
    def __init__(self, fit, st=2, sc=SC):
        with torch.no_grad():
            self.st = st; self.sc = sc; D = dfields(F.pad(fit, (XP,) * 4), sc); self.K = len(fit)
            self.E = energy(D, st); Ew = F.pad(energy(D, 1), (1,) * 4); self.Dw = F.pad(D, (1,) * 4)
            self.Esh = torch.stack([Ew[..., 1 - dy:1 - dy + H, 1 - dx:1 - dx + H][..., ::st, ::st] for dy, dx in SHIFTS], 1)
            self.Etot = self.E.sum((1, 2, 3))
def ref_mscore(img, al):
    st = al.st; Dp = dfields(F.pad(img[None], (8 + XP,) * 4), al.sc); Ep = energy(Dp, st)[0]
    cr = torch.stack([(Dp * al.Dw[..., 1 - dy:1 - dy + H, 1 - dx:1 - dx + H]).sum(2) for dy, dx in SHIFTS], 1)
    cross = sep(cr, G2, G2, st).clamp_min(0); dn = Ep * al.Esh
    c2 = (cross * cross / dn.clamp_min(1e-30)).clamp_max(1) * (dn > 0)
    agree = c2.max(1)[0]; sh = (torch.minimum(Ep, al.E) * agree).sum((1, 2, 3)); tot = Ep.sum() + al.Etot - sh
    return 100 * sh / tot
@torch.no_grad()
def ref_fscore(img, targets, iters=60):
    img = torch.as_tensor(img, dtype=torch.float32, device=DEV); targets = torch.as_tensor(targets, dtype=torch.float32, device=DEV)
    s = ref_mscore(img, RefAligned(ref_register(img, targets, iters), st=1)).cpu().numpy().astype(np.float64)
    eq = (targets == img[None]).flatten(1).all(1).cpu().numpy(); s[eq] = 100.0
    return s
def ref_optimise(targets, w, init, rounds=4, steps=9, lr=0.35, reg_iters=30, sc=(1,)):
    targets = torch.as_tensor(targets, dtype=torch.float32, device=DEV); w = torch.as_tensor(w, dtype=torch.float32, device=DEV)
    x0 = np.clip(init, 0.03, 0.97); logit = torch.tensor(np.log(x0 / (1 - x0)), dtype=torch.float32, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([logit], lr=lr)
    for r in range(rounds):
        al = RefAligned(ref_register(torch.sigmoid(logit).detach(), targets, reg_iters), 2, sc)
        for s in range(steps):
            e = (ref_mscore(torch.sigmoid(logit), al) * w).sum(); opt.zero_grad(); (-e).backward(); opt.step()
    return torch.sigmoid(logit).detach().cpu().numpy()
def ref_row(G, idx, w, crisp):
    """exactly run_render._row. idx int64 [K], w float64 normalised [K]"""
    T = G[idx]; init = (T * w[:, None, None]).sum(0); init = init / max(init.max(), 1e-6)
    img = ref_optimise(T, w, init, rounds=ROUNDS, steps=STEPS, lr=LR, reg_iters=REG_ITERS)
    out = finish(img, POWER); Tt = torch.tensor(T)
    eo = float((ref_fscore((out / 255.).astype(np.float32), Tt, GATE_ITERS) * w).sum())
    ec = float((ref_fscore(G[crisp], Tt, GATE_ITERS) * w).sum())
    return out, eo, ec

# ---------------- batched path: B rows x K candidates ----------------
@torch.no_grad()
def rigid_b(fixed, targets):
    """fixed (N,80,80), targets (N,80,80); the argmin over rotations/offsets is tracked per element"""
    N = len(targets); best_err = torch.full((N,), float('inf'), device=DEV); best = torch.zeros((N, 3), dtype=torch.long, device=DEV); src = targets
    for ai, angle in enumerate(ANGLES):
        rt = targets if angle == 0 else _rot(targets, angle)
        mv = F.pad(unit_mass(rt), (2,) * 4); anyimp = torch.zeros(N, dtype=torch.bool, device=DEV)
        for dy, dx in OFFSETS:
            err = (fixed - mv[:, 2 - dy:2 - dy + E, 2 - dx:2 - dx + E]).abs().sum((-1, -2))
            imp = err < best_err - 1e-10; best_err = torch.where(imp, err, best_err)
            best[imp, 0] = ai; best[imp, 1] = dy; best[imp, 2] = dx; anyimp |= imp
        if angle != 0: src = torch.where(anyimp[:, None, None], rt, src)     # == opts[b, best[:,0]]
        if angle == 0: simple = best.clone()
    gr = grid(E)
    rg = nearest(src, gr - best[:, 1:, None, None]); tr = nearest(targets, gr - simple[:, 1:, None, None])
    return rg, tr, (best != simple).any(1)
@torch.no_grad()
def register_b(img, targets, iters):
    """img (B,64,64); targets (B,K,64,64) -> aligned (B,K,80,80)"""
    B, K = targets.shape[:2]
    fixed = unit_mass(F.pad(img, (8,) * 4))[:, None].expand(B, K, E, E).reshape(B * K, E, E)
    t = F.pad(targets.reshape(B * K, 64, 64), (8,) * 4)
    rg, tr, dif = rigid_b(fixed, t); fit = smooth(fixed, rg, iters); sel = torch.where(dif)[0]
    if len(sel):
        fs = fixed[sel]; alt = smooth(fs, tr[sel], iters)
        e0 = (fs - unit_mass(fit[sel])).square().sum((-2, -1)); e1 = (fs - unit_mass(alt)).square().sum((-2, -1))
        ch = e1 < e0 - 1e-12; fit[sel] = torch.where(ch[:, None, None], alt, fit[sel])
    return fit.reshape(B, K, E, E)
class AlignedB:
    def __init__(self, fit, st=2, sc=SC):
        with torch.no_grad():
            B, K = fit.shape[:2]; self.st = st; self.sc = sc; S = len(sc)
            D = dfields(F.pad(fit.reshape(B * K, E, E), (XP,) * 4), sc)                      # (N,S,4,H,H)
            Est = energy(D, st); self.E = Est.reshape(B, K, S, *Est.shape[-2:])
            self.Ew = F.pad(energy(D, 1), (1,) * 4).reshape(B, K, S, H + 2, H + 2)
            self.Dw = F.pad(D, (1,) * 4).reshape(B, K, S, 4, H + 2, H + 2); self.Etot = self.E.sum((2, 3, 4))
def mscore_b(img, al):
    """img (B,64,64) -> (B,K). Same arithmetic as ref_mscore, one shift at a time (the max over shifts is unchanged)."""
    st = al.st; Dp = dfields(F.pad(img, (8 + XP,) * 4), al.sc); Ep = energy(Dp, st)            # (B,S,4,H,H), (B,S,h,h)
    Dq = Dp[:, None]; Eq = Ep[:, None]; c2s = []; agree = None; grad = torch.is_grad_enabled() and img.requires_grad
    for dy, dx in SHIFTS:
        cr = (Dq * al.Dw[..., 1 - dy:1 - dy + H, 1 - dx:1 - dx + H]).sum(3)                   # (B,K,S,H,H)
        cross = sep(cr, G2, G2, st).clamp_min(0); dn = Eq * al.Ew[..., 1 - dy:1 - dy + H, 1 - dx:1 - dx + H][..., ::st, ::st]
        c2 = (cross * cross / dn.clamp_min(1e-30)).clamp_max(1) * (dn > 0)
        if grad: c2s.append(c2)
        else: agree = c2 if agree is None else torch.maximum(agree, c2)
    if grad: agree = torch.stack(c2s, 2).max(2)[0]
    sh = (torch.minimum(Eq, al.E) * agree).sum((2, 3, 4)); tot = Ep.sum((1, 2, 3))[:, None] + al.Etot - sh
    return 100 * sh / tot
@torch.no_grad()
def fscore_b(img, targets, iters):
    """img (B,64,64) float32 tensor, targets (B,K,64,64) -> float64 numpy (B,K)"""
    s = mscore_b(img, AlignedB(register_b(img, targets, iters), st=1)).cpu().numpy().astype(np.float64)
    eq = (targets == img[:, None]).flatten(2).all(2).cpu().numpy(); s[eq] = 100.0
    return s
def optimise_b(targets, w, init, rounds, steps, lr, reg_iters, sc=(1,)):
    """targets (B,K,64,64) tensor, w (B,K) float32 tensor, init numpy float64 (B,64,64). Adam is elementwise and the loss is a sum
    of per-row terms, so one Adam over the (B,64,64) parameter equals B independent per-row Adams."""
    x0 = np.clip(init, 0.03, 0.97); logit = torch.tensor(np.log(x0 / (1 - x0)), dtype=torch.float32, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([logit], lr=lr)
    for r in range(rounds):
        al = AlignedB(register_b(torch.sigmoid(logit).detach(), targets, reg_iters), 2, sc)
        for s in range(steps):
            e = (mscore_b(torch.sigmoid(logit), al) * w).sum(); opt.zero_grad(); (-e).backward(); opt.step()
        del al
    return torch.sigmoid(logit).detach().cpu().numpy()
def rows_b(G, idx, w, crisp):
    """idx int64 (B,K), w float64 normalised (B,K), crisp int (B,) -> out uint8 (B,64,64), Eo (B,), Ec (B,)"""
    T = G[idx]                                                                                  # (B,K,64,64) float32
    init = np.stack([(T[b] * w[b][:, None, None]).sum(0) for b in range(len(T))]); init = init / np.maximum(init.max((1, 2), keepdims=True), 1e-6)
    Tt = torch.as_tensor(T, device=DEV); wt = torch.as_tensor(w, dtype=torch.float32, device=DEV)
    img = optimise_b(Tt, wt, init, ROUNDS, STEPS, LR, REG_ITERS)
    out = finish(img, POWER)
    eo = (fscore_b(torch.as_tensor((out / 255.).astype(np.float32), device=DEV), Tt, GATE_ITERS) * w).sum(1)
    ec = (fscore_b(torch.as_tensor(G[crisp], device=DEV), Tt, GATE_ITERS) * w).sum(1)
    return out, eo, ec

# ---------------- job plumbing ----------------
def load_jobs(path):
    J = np.load(path, allow_pickle=False); d = {k: J[k] for k in ('sid', 'idx', 'crisp', 'maxp')}; d['w'] = np.exp(-J['q8'].astype(np.float32) / 255 * 13.9) * J['w0'][:, None]; return d
def job_args(J, rows):
    w = J['w'][rows].astype(np.float64); w = np.stack([x / x.sum() for x in w])
    return J['idx'][rows].astype(np.int64), w, J['crisp'][rows].astype(np.int64)
def todo_rows(J):
    return [r for r in range(len(J['crisp']) - 1, -1, -1) if J['maxp'][r] < SKIP_ABOVE]       # REVERSE order: last row first
def selfcheck(G, J, rows):
    t = time.time(); idx, w, crisp = job_args(J, rows); ob, eob, ecb = rows_b(G, idx, w, crisp); tb = time.time() - t; t = time.time(); agree = 0
    for i, r in enumerate(rows):
        o, eo, ec = ref_row(G, idx[i], w[i], int(crisp[i])); d = np.abs(o.astype(int) - ob[i].astype(int)); g = (eo - ec > 2.0) == (eob[i] - ecb[i] > 2.0); agree += g
        print(f'SELFCHECK row {r}: px maxdiff {d.max()} meandiff {d.mean():.4f} | Eo ref {eo:.3f} batched {eob[i]:.3f} | Ec ref {ec:.3f} batched {ecb[i]:.3f} | gate agree {bool(g)}', flush=True)
    print(f'SELFCHECK summary: gate agreement {agree}/{len(rows)}; batched {tb:.1f}s for {len(rows)} rows, per-row reference {(time.time() - t) / len(rows):.2f}s/row on {DEV}', flush=True)
def worker(i, nw, jobs, pictures, part):
    T0 = float(os.environ.get('IMG_T0', time.time())); deadline = T0 + float(os.environ.get('IMG_HOURS', 10.5)) * 3600
    set_device('cuda' if torch.cuda.is_available() else 'cpu'); B = int(os.environ.get('IMG_BATCH', 48 if DEV.type == 'cuda' else 4))
    if DEV.type == 'cuda': print(f'worker {i}: {torch.cuda.get_device_name(0)}', flush=True)
    G = (np.load(pictures, allow_pickle=False)['images'] >= 128).astype(np.float32); J = load_jobs(jobs)
    todo = todo_rows(J)[i::nw]; lim = int(os.environ.get('IMG_LIMIT', 0))
    if lim: todo = todo[:lim]
    n = len(J['crisp']); opt = np.zeros((n, 64, 64), np.uint8); Eo = np.full(n, np.nan); Ec = np.full(n, np.nan)
    print(f'worker {i}/{nw} on {DEV}: {len(todo)} rows, batch {B}', flush=True)
    if i == 0 and int(os.environ.get('IMG_SELFCHECK', 8)):
        selfcheck(G, J, todo[:int(os.environ.get('IMG_SELFCHECK', 8))])
    def save():
        d = np.where(~np.isnan(Eo))[0]; np.savez(part + '.tmp.npz', rows=d, opt=opt[d], Eo=Eo[d], Ec=Ec[d]); os.replace(part + '.tmp.npz', part)
    t0 = time.time(); last = t0; k = 0
    while k < len(todo) and time.time() < deadline:
        rows = todo[k:k + B]
        try:
            o, eo, ec = rows_b(G, *job_args(J, rows))
        except RuntimeError as ex:
            if 'out of memory' not in str(ex).lower() or B <= 4: raise
            torch.cuda.empty_cache(); B = max(4, B // 2); print(f'worker {i}: out of memory, batch -> {B}', flush=True); continue
        opt[rows] = o; Eo[rows] = eo; Ec[rows] = ec; k += len(rows); el = time.time() - t0
        mem = f', peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB' if DEV.type == 'cuda' else ''
        print(f'worker {i}: {k}/{len(todo)} rows, {k / el:.2f} rows/s, about {el / k * (len(todo) - k) / 60:.0f} min left{mem}', flush=True)
        if time.time() - last > 180: save(); last = time.time()
    save(); print(f'worker {i}: finished {k}/{len(todo)} rows in {(time.time() - t0) / 60:.1f} min ({k / max(time.time() - t0, 1e-9):.2f} rows/s)', flush=True)
def find_pictures():
    p = os.environ.get('IMG_PICTURES')
    if p: return p
    for root, _, files in os.walk('/kaggle/input'):
        if 'pictures.npz' in files and os.path.basename(root) == 'train': return os.path.join(root, 'pictures.npz')
    raise SystemExit('train/pictures.npz not found under /kaggle/input')
def main(jobs, outdir):
    T0 = time.time(); pictures = find_pictures(); ng = torch.cuda.device_count(); nw = max(ng, 1); J = load_jobs(jobs); n = len(J['crisp'])
    print(f'pictures {pictures}; GPUs {ng}; rows {n}, to do {len(todo_rows(J))}', flush=True)
    out = os.path.join(outdir, 'out_v9.npz'); parts = [os.path.join(outdir, f'part_{i}.npz') for i in range(nw)]; procs = []
    for i in range(nw):
        env = dict(os.environ, IMG_T0=str(T0), PYTHONUNBUFFERED='1')
        if ng: env['CUDA_VISIBLE_DEVICES'] = str(i)
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), 'worker', str(i), str(nw), jobs, pictures, parts[i]], env=env))
    seen = {}
    def merge():
        opt = np.zeros((n, 64, 64), np.uint8); Eo = np.full(n, np.nan); Ec = np.full(n, np.nan)
        for p in parts:
            if os.path.exists(p):
                d = np.load(p, allow_pickle=False); r = d['rows']; opt[r] = d['opt']; Eo[r] = d['Eo']; Ec[r] = d['Ec']
        np.savez_compressed(out + '.tmp.npz', opt=opt, Eo=Eo, Ec=Ec, crisp=J['crisp'], sid=J['sid']); os.replace(out + '.tmp.npz', out)
        el = time.time() - T0; k = int((~np.isnan(Eo)).sum())
        print(f'checkpoint: {k} rows done after {el / 60:.1f} min ({k / el:.2f} rows/s overall); gate (Eo-Ec>1) passes on {int(np.nansum(Eo - Ec > 1.0))}', flush=True)
        return k
    while any(p.poll() is None for p in procs):
        time.sleep(20); cur = {p: os.path.getmtime(p) for p in parts if os.path.exists(p)}
        if cur != seen: seen = cur; merge()
    k = merge(); rc = [p.returncode for p in procs]; print(f'finished: {k} rows in {out}; worker return codes {rc}', flush=True)
    for p in parts:
        if os.path.exists(p): os.remove(p)
    if any(rc) and k == 0: raise SystemExit(1)
if __name__ == '__main__':
    if sys.argv[1] == 'worker': worker(int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:7])
    else: main(sys.argv[2], sys.argv[3])
