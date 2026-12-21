"""Gabor-energy features of glyphs shifted by integer (dx,dy) in -R..R, exact (conv on enlarged canvas, crop), projected on the
800 PCs of the unshifted standardised feature bank. Output shiftpc.npy [ (2R+1)^2, 2748, 800 ] float32, index = (dy+R)*(2R+1)+(dx+R)."""
from lib import *
import torch.nn.functional as F
from run_pipeline import SCALES
R = 4; n = 2 * R + 1
g = glyphs().astype(np.float32); N = len(g)
I = torch.tensor(g)[:, None]
feats = [[] for _ in range(n * n)]
t0 = time.time()
def crops(M, pool):
    # M (N,1,64+2R,64+2R): response on enlarged canvas. shifted-image response at p = M[p - shift + R]
    for iy, dy in enumerate(range(-R, R + 1)):
        for ix, dx in enumerate(range(-R, R + 1)):
            c = M[:, :, R - dy:R - dy + 64, R - dx:R - dx + 64]
            feats[iy * n + ix].append(F.adaptive_avg_pool2d(c, pool).flatten(1).numpy())
with torch.no_grad():
    for lam, sg, pool in SCALES:
        k = int(4 * sg) | 1
        r = torch.arange(k) - k // 2
        yy, xx = torch.meshgrid(r, r, indexing="ij")
        for th in np.arange(8) * np.pi / 8:
            u = xx * np.cos(th) + yy * np.sin(th)
            env = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sg ** 2))
            ge = env * torch.cos(2 * np.pi * u / lam); go = env * torch.sin(2 * np.pi * u / lam); ge = ge - ge.mean()
            o = F.conv2d(I, torch.stack([ge, go])[:, None].float(), padding=k // 2 + R)
            en = torch.sqrt(o[:, 0] ** 2 + o[:, 1] ** 2 + 1e-6)[:, None]
            crops(en, pool)
        print(lam, time.time() - t0, flush=True)
    crops(3 * F.pad(I, (R, R, R, R)), 12)
F0 = np.load("/home/user/work/exp_t2/gabor_feat.npy")
c = np.concatenate(feats[R * n + R], 1); print("check vs cached unshifted", np.abs(c - F0).max())
mu = F0.mean(0, dtype=np.float64); sd = F0.std(0, dtype=np.float64) + 1e-6
A = torch.tensor((F0 - mu) / sd, dtype=torch.float64)
w, V = torch.linalg.eigh(A.T @ A); V = V[:, torch.argsort(w, descending=True)[:800]]
G0 = np.load("/home/user/work/exp_t2/gabor_pc800.npy"); Gc = (A @ V).numpy()
sgn = np.sign((G0 * Gc).sum(0)); V = V * torch.tensor(sgn); print("pc check", np.abs((A @ V).numpy() - G0).max())
out = np.lib.format.open_memmap(D_ + "shiftpc.npy", mode="w+", dtype=np.float32, shape=(n * n, N, 800))
for i in range(n * n):
    f = np.concatenate(feats[i], 1); feats[i] = None
    out[i] = ((torch.tensor((f - mu) / sd, dtype=torch.float64)) @ V).numpy()
out.flush(); np.savez(D_ + "pcbasis.npz", mu=mu, sd=sd, V=V.numpy()); print("done", time.time() - t0)
