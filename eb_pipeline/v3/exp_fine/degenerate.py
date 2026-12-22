import sys, numpy as np, torch
sys.path.insert(0, '/home/user/visual-bci-competition/baseline'); from src.ocf.score import score
torch.set_num_threads(2)
G = np.load('/home/user/data/official/train/pictures.npz')['images']; rng = np.random.default_rng(0); idx = rng.choice(2748, 60, replace=False); T = G[idx]
yy, xx = np.mgrid[:64, :64]
C = {'all_black': np.zeros((64, 64)), 'all_white': np.full((64, 64), 255), 'gray128': np.full((64, 64), 128), 'gray1': np.full((64, 64), 1), 'gray254': np.full((64, 64), 254),
     'noise': rng.integers(0, 256, (64, 64)), 'checker1': ((yy + xx) % 2) * 255, 'checker4': (((yy // 4) + (xx // 4)) % 2) * 255, 'one_pixel': (yy == 32) * (xx == 32) * 255,
     'mean_glyph': G.mean(0), 'mean_glyph_bin': (G.mean(0) > G.mean()) * 255, 'inverted_truth': None, 'truth': None, 'other_glyph': None, 'border': ((yy < 2) | (yy > 61) | (xx < 2) | (xx > 61)) * 255,
     'hstripes': (yy % 4 < 2) * 255, 'grid': ((yy % 8 < 2) | (xx % 8 < 2)) * 255}
for k, v in C.items():
    if k == 'truth': P = T.copy()
    elif k == 'inverted_truth': P = 255 - T
    elif k == 'other_glyph': P = G[(idx + 1) % 2748]
    else: P = np.repeat(np.asarray(v, np.uint8)[None], len(T), 0)
    try:
        r = score(P.astype(np.float32) / 255, T >= 128, batch_size=64); r = np.asarray(r if not isinstance(r, dict) else list(r.values())[0], dtype=float).ravel()
        print(f'{k:16s} mean {np.nanmean(r):7.2f} min {np.nanmin(r):7.2f} max {np.nanmax(r):7.2f} nan {int(np.isnan(r).sum())}', flush=True)
    except Exception as e: print(k, 'ERROR', repr(e)[:150], flush=True)
