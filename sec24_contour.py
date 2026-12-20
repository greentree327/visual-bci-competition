"""CPU/GPU PyTorch loss for the Visual BCI experiment.

Training approximation only. It omits OCF's rigid and non-rigid alignment,
and defaults to an 8-pixel border. Use the supplied OCF scorer for reporting.
Inputs are float white-on-black [batch, 1, 64, 64], in [0, 1].
"""
from functools import lru_cache

import torch
from torch.nn import functional as F


@lru_cache(maxsize=10)
def _operators(size, device):
    # A fixed matrix per derivative lets us apply the separable kernels via
    # batched matrix multiplication. Outside the canvas the field is zero.
    r = torch.arange(size, dtype=torch.float64)
    d = r[:, None] - r[None, :]
    ops = []
    for s in (1, 2, 4):
        g = (-0.5 * (d / s).square()).exp() * (d.abs() <= 4*s)
        g /= g[size//2].sum().clone()
        ops.extend([g, -d*g/s**2, (d.square()/s**4 - 1/s**2)*g])
    x = torch.stack(ops).to(device=device, dtype=torch.float32)
    y = x[[2, 1, 0, 5, 4, 3, 8, 7, 6]]
    return x.transpose(-1, -2).contiguous(), y, x[3]


def _fields(images, border):
    if images.ndim != 4 or images.shape[1:] != (1, 64, 64):
        raise ValueError('Expected [batch,1,64,64]')
    x = F.pad(images.float(), [border]*4)
    horizontal, vertical, _ = _operators(x.size(-1), x.device)
    # [B,9,H,W] in groups of three derivatives per scale.
    hessian = vertical @ (x @ horizontal)
    yy, xy, xx = hessian.reshape(len(x), 3, 3, *x.shape[-2:]).unbind(2)
    avg = (xx+yy) * .5
    return torch.stack([xx, avg+xy, yy, avg-xy], dim=2)


def contour_features(images, grid=8):
    """Unit vectors for approximate visual similarities via feats @ feats.T.

    Pool each sign separately to avoid cancelling opposite contour responses.
    Normalize each scale separately to preserve coarse information. Features
    have 24*grid*grid entries. Batch large galleries to limit memory use.
    """
    with torch.autocast(device_type=images.device.type, enabled=False):
        x = _fields(images, 0).flatten(1, 2)
        signed = torch.cat([x.relu(), (-x).relu()], dim=1)
        pooled = F.adaptive_avg_pool2d(signed, grid)
        pooled = pooled.view(len(images), 2, 3, -1).transpose(1, 2).flatten(2)
        return F.normalize(F.normalize(pooled, dim=2).flatten(1), dim=1)


def _blur(x, g):
    return g @ x @ g


def contour_scores(pred, target, *, border=8, shifts=True):
    """Differentiable overlap per pair in [0,1]. Target is binarized.

    Set shifts=False to disable the nine-way directional match for faster
    training. Use border=32, shifts=True to compare the unregistered
    directional-energy calculation to the native implementation.
    """
    if pred.shape != target.shape or pred.device != target.device:
        raise ValueError('Expected prediction and target of identical shape and device')
    if not 0 <= border <= 32:
        raise ValueError('Expected border between 0 and 32')
    # The quotient of squared energies underflows in half precision.
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = _fields(pred, border)
        t = _fields(target >= 0.5, border)
        h = p.shape[-1]
        _, _, g = _operators(h, p.device)
        a = _blur(p.square().sum(2), g)
        b = _blur(t.square().sum(2), g)
        if shifts:
            wide_t, wide_b = F.pad(t, (1,)*4), F.pad(b, (1,)*4)
            offsets = [(i, j) for i in range(3) for j in range(3)]
        else:
            wide_t, wide_b = t, b
            offsets = [(0, 0)]
        agreement = torch.zeros_like(a)
        for i, j in offsets:
            # Slices are views. Do not allocate nine copies of the 12 fields.
            shifted = wide_t[..., i:i+h, j:j+h]
            energy = wide_b[..., i:i+h, j:j+h]
            cross = _blur((p * shifted).sum(2), g)
            cosine2 = cross.relu().square() / (a * energy).clamp_min(1e-18)
            agreement = torch.maximum(agreement, cosine2.clamp_max(1))
        # Shift only for orientation agreement, never for the energy cap.
        shared = (torch.minimum(a, b) * agreement).sum((1, 2, 3))
        union = (a + b).sum((1, 2, 3)) - shared
        return torch.where(union > 0, shared / union.clamp_min(1e-12),
                           torch.ones_like(union))


def contour_loss(pred, target, *, border=8, shifts=True):
    """Scalar mean 1 - overlap. Combine with BCE/Dice for blank outputs."""
    return 1 - contour_scores(pred, target, border=border, shifts=shifts).mean()


def _test():
    import sys
    from pathlib import Path
    import numpy as np

    torch.set_num_threads(2)
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root/'baseline'))
    from src.ocf.ocf_native import matched_energy
    from src.ocf.score import score

    path = root/'Kaggle data/siclink_chinese_character_decoding_dataset/train/pictures.npz'
    with np.load(path) as f:
        x = torch.tensor(f['images'][:4].reshape(-1, 1, 64, 64) >= 128).float()
    p = torch.cat([x[:1], x[1:2]*.7, x[2:3].roll(1, dims=-1), x[0:1]])
    p.requires_grad_()
    loss = contour_loss(p,x)
    loss.backward()
    assert torch.isfinite(p.grad).all() and p.grad[1].abs().sum() > 0
    assert torch.isfinite(contour_features(x)).all()
    assert contour_loss(torch.zeros_like(x), torch.zeros_like(x)).item() == 0.
    with torch.no_grad():
        values = contour_scores(p, x, border=32).numpy()
        native = []
        for a,b in zip(p.detach().numpy()[:,0], x.numpy()[:,0]):
            h,u = np.sum([matched_energy(np.pad(a,32),np.pad(b,32),s)
                          for s in (1,2,4)], axis=0)
            native.append(h/u)
        print('Unregistered agreement, PyTorch',values,flush=True)
        print('Unregistered agreement, native',native,flush=True)
        np.testing.assert_allclose(values, native, atol=2e-5)
        print('Registered official OCF', score(p.detach().numpy(),x.numpy()),flush=True)
        print('Mean loss',loss.item(),'gradient norm',p.grad.norm().item(),flush=True)


if __name__ == '__main__':
    _test()
