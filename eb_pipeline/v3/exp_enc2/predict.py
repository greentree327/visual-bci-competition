# Load trained ENC2 models and predict responses of any session readout to arbitrary (shifted) glyph images.
#   from predict import load_models, predict_grid, predict_images
#   nets = load_models('/home/user/work/exp_enc2/models/TAG_f0_s0.pt', ...)      # list of files (ensemble = mean)
#   P = predict_images(nets, imgs, dy=0, dx=0)   # imgs [n,64,64] binary float; glyph displaced dy px DOWN, dx px RIGHT
#       -> dict (mouse, fs) -> [5, n, D] float32 : index 0..3 = readouts of sessions 1..4, index 4 = shared (session-average) readout
#          in the z-scored train space of that session (shared: no particular session), D = units*nbins (unit*nb+bin), 9-shift TTA
#   G = predict_grid(nets, imgs, R=3)            # dict (mouse, fs) -> [2R+1, 2R+1, 5, n, D] indexed [dy+R, dx+R]
import sys, os
sys.path.insert(0, '/home/user/work/exp_enc'); sys.path.insert(0, '/home/user/work/exp_enc2')
import numpy as np, torch
from cnn2 import Enc, split, shift, HEADS, MICE, NB


def load_models(*files):
    nets = []
    for f in files:
        d = torch.load(f, weights_only=False); n = Enc(d['cfg']); n.load_state_dict(d['state']); n.eval(); nets.append(n)
    return nets


def _raw(net, X, dy, dx, bs=256):
    """no TTA; -> tensor n,5,U,TT (4 session readouts + shared)"""
    with torch.no_grad():
        return torch.cat([torch.cat([net(shift(X[i:i + bs], dy, dx)), net(shift(X[i:i + bs], dy, dx), shared=True)], 1) for i in range(0, len(X), bs)])


def predict_grid(nets, imgs, R=3, tta=True, dtype=np.float32, log=False):
    X = torch.tensor(np.asarray(imgs, np.float32))[:, None]; E = R + (1 if tta else 0); out = None
    for net in nets:
        raw = {}
        for dy in range(-E, E + 1):
            for dx in range(-E, E + 1): raw[dy, dx] = _raw(net, X, dy, dx)
            if log: print('dy', dy, flush=True)
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                nb = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)] if tta else [(0, 0)]
                v = sum(raw[dy + a, dx + b] for a, b in nb) / len(nb)
                d = {k: (p.numpy().transpose(1, 0, 2) / len(nets)) for k, p in split(v).items()}
                if out is None: out = {k: np.zeros((2 * R + 1, 2 * R + 1) + p.shape, dtype) for k, p in d.items()}
                for k in d: out[k][dy + R, dx + R] += d[k].astype(dtype)
    return out


def predict_images(nets, imgs, dy=0, dx=0, tta=True):
    X = torch.tensor(np.asarray(imgs, np.float32))[:, None]; out = None
    nb = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)] if tta else [(0, 0)]
    for net in nets:
        v = sum(_raw(net, X, dy + a, dx + b) for a, b in nb) / len(nb)
        d = {k: p.numpy().transpose(1, 0, 2) / len(nets) for k, p in split(v).items()}
        out = d if out is None else {k: out[k] + d[k] for k in d}
    return {k: v.astype(np.float32) for k, v in out.items()}


def predict_common(nets, imgs, delta, tta=True):
    """'Session-5 mode' for STN models: all 5 readouts (sessions 1-4 + shared) evaluated under ONE common transform
    mean_s(th_s) + delta, delta = [mice,3] (dx right px, dy down px, log-scale) or [3] (same for both mice).
    -> dict (mouse, fs) -> [5, n, D] float32.  NOTE: nets trained on chars in imgs are in-sample for them; for the 2748 train
    glyphs use the cross-fitted files s5_{mouse}.npz instead."""
    X = torch.tensor(np.asarray(imgs, np.float32))[:, None]; delta = torch.as_tensor(delta, dtype=torch.float32)
    if delta.ndim == 1: delta = delta[None].repeat(2, 1)
    nb = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)] if tta else [(0, 0)]; acc = 0
    with torch.no_grad():
        for net in nets:
            F_ = torch.cat([sum(net.core(shift(X[i:i + 256], a, b)) for a, b in nb) / len(nb) for i in range(0, len(X), 256)])
            acc = acc + net.readout(F_, common_th=net.th[:, net.act].mean(1) + delta) / len(nets)
    return {k: v.numpy().transpose(1, 0, 2).astype(np.float32) for k, v in split(acc).items()}
