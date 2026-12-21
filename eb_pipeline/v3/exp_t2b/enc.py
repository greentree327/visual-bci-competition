from lib import *
R = 4; NS = 2 * R + 1
def sidx(dx, dy): return (dy + R) * NS + (dx + R)
_sp = {}
def shiftpc():
    if "a" not in _sp: _sp["a"] = np.load(D_ + "shiftpc.npy", mmap_mode="r")
    return _sp["a"]
def data(m, s, bins="b5"):
    """returns Z (S,N,R,D) z-scored per session (target on its own unlabeled trials), src list. s=0..3 proxy; s=4 real (t2 rows in sample order)"""
    Zr = load_train(m, bins)
    if s == 4: Zr = np.concatenate([Zr, load_t2(m, bins)[0][None]])
    Z = np.stack([zs(Zr[k]) for k in range(len(Zr))]).astype(np.float32)
    return Z, [k for k in range(len(Z)) if k != s]
def mt_fit(A, Y, lam1=5000.0, lam2=50000.0, alpha=0.99):
    """multitask-prior ridge (exp_t2.mt_encoder). A (n,K) Y (n,D) -> dict with a0,y0,B (K,D): pred = (A_new-a0)@B+y0"""
    A = torch.as_tensor(A, dtype=torch.float64); Y = torch.as_tensor(Y, dtype=torch.float64)
    a0 = A.mean(0); y0 = Y.mean(0); A = A - a0; Yc = Y - y0; K = A.shape[1]; I = torch.eye(K, dtype=torch.float64)
    AtA = A.T @ A; AtY = A.T @ Yc
    W0 = torch.linalg.solve(AtA + lam1 * I, AtY)
    Sg = W0 @ W0.T; Sg = Sg / torch.trace(Sg) * K; w, V = torch.linalg.eigh(Sg); h = torch.sqrt(alpha * w.clamp(min=0) + (1 - alpha))
    M = V * h; W = torch.linalg.solve(M.T @ AtA @ M + lam2 * I, M.T @ AtY)
    return dict(a0=a0.numpy(), y0=y0.numpy(), B=(M @ W).numpy(), M=M.numpy())
def mt_pred(mod, A): return ((np.asarray(A, np.float64) - mod["a0"]) @ mod["B"] + mod["y0"])
FOLDS = np.random.default_rng(0).integers(0, 5, 2748)
