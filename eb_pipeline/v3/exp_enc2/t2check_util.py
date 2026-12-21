import numpy as np, torch
def zs(F): return (F - F.mean((0, 1))) / (F.std((0, 1)) + 1e-6)


def decode(T, x, C, n, hv):
    Sg = torch.tensor((0.5 * C + 0.5 * np.diag(np.diag(C))) / n + np.diag(hv)); ev, V = torch.linalg.eigh(Sg); L = ((V / ev.sqrt()) @ V.T).float()
    t = torch.tensor(T - T.mean(0)).float() @ L; xw = torch.tensor(x).float() @ L
    LL = xw @ t.T - 0.5 * (t ** 2).sum(1)[None]
    return LL.argmax(1).numpy(), torch.logsumexp(LL - 0.5 * (xw ** 2).sum(1)[:, None], 1).mean().item()


