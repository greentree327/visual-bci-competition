import os, sys
NT = int(os.environ.get("NT", "1"))
os.environ["OMP_NUM_THREADS"] = str(NT); os.environ["MKL_NUM_THREADS"] = str(NT)
import numpy as np, torch, time
torch.set_num_threads(NT)
sys.path.insert(0, "/home/user/work/exp_t2")
from common import load_train, load_t2, glyphs, zs, mahal, hung, dg, BINSETS, image_features, refagree, refidx, O, MICE
D_ = "/home/user/work/exp_t2b/"
def log(msg, f=D_ + "results.md"):
    print(msg, flush=True)
    with open(f, "a") as fh: fh.write(msg + "\n")
def shift_img(G, dx, dy):
    """integer shift of bool/float images (N,64,64): content moves right by dx, down by dy, zero fill"""
    out = np.zeros_like(G); H = G.shape[1]
    ys = slice(max(dy, 0), H + min(dy, 0)); yt = slice(max(-dy, 0), H + min(-dy, 0))
    xs = slice(max(dx, 0), H + min(dx, 0)); xt = slice(max(-dx, 0), H + min(-dx, 0))
    out[:, ys, xs] = G[:, yt, xt]; return out
def tsinkhorn(L, it=60):
    """L torch (N,C) log-lik/T. returns log P (doubly-normalised) and the row-marginal objective"""
    L = L - L.max(1, keepdim=True)[0]
    v = torch.zeros(1, L.shape[1], dtype=L.dtype)
    for _ in range(it):
        u = -torch.logsumexp(L + v, 1, keepdim=True)
        v = -torch.logsumexp(L + u, 0, keepdim=True)
    return L + u + v
def teigh(A):
    w, V = torch.linalg.eigh(torch.as_tensor(A, dtype=torch.float64)); return w.numpy(), V.numpy()
def tinv(A): return torch.linalg.inv(torch.as_tensor(A, dtype=torch.float64)).numpy()
def tsolve(A, B): return torch.linalg.solve(torch.as_tensor(A, dtype=torch.float64), torch.as_tensor(B, dtype=torch.float64)).numpy()
def fmahal(x, T, Si):
    x = torch.as_tensor(x, dtype=torch.float64); T = torch.as_tensor(T, dtype=torch.float64); Si = torch.as_tensor(Si, dtype=torch.float64)
    TS = T @ Si; return (x @ TS.T - 0.5 * (TS * T).sum(1)[None]).numpy()
