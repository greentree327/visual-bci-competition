"""Step 0: raw competition files -> 5-ms spike-count cache + exact 340-glyph Task-1 dictionary.

  python prep.py --data DATA --cache CACHE --font FONT [--level1 level-1.txt] [--only train/mice1/session1]

Writes into CACHE:
  train_{mouse}_{s}.npz  X uint8 [10992 trials, units, 50 bins of 5 ms], ids (pic number), y (char index 0..2747)
  t3_{mouse}_{s}.npz     X [2748, units, 50], ids                      (Task 3: one held-out trial per char)
  t1_{mouse}_{s}.npz     X [340, 20, units, 50], ids (one per group)   (Task 1: 340 unseen chars x 20 trials)
  t2_{mouse}_5.npz       X [2748, 4, units, 50], ids                   (Task 2: session 5, 4 trials)
  dict340.npz            img uint8 [340,64,64] (gray render; binarise with >=128), names, train_chars
Raw format: spikes are stored as (trial_ptr, spike_samples at 30 kHz, unit_index); 7500 samples = 250 ms.
The Task-1/2 files hold `group_ptr`; trials of a group are consecutive, so a plain reshape recovers the groups
(asserted below).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg


def load(path, nu, bins=50):
    d = np.load(path)
    tp, ss, ui = d["trial_ptr"], d["spike_samples"], d["unit_index"]
    nt = len(tp) - 1
    tr = np.repeat(np.arange(nt), np.diff(tp))
    b = np.minimum(ss // (7500 // bins), bins - 1)
    X = np.zeros((nt, nu, bins), np.uint8)
    np.add.at(X, (tr, ui, b), 1)
    ids = np.array([int(str(s).split("pic")[1]) for s in d["sample_ids"]])
    return X, ids, (d["target"] if "target" in d.files else None), (d["group_ptr"] if "group_ptr" in d.files else None)


def grouped(X, ids, g, per):
    """reshape trials into [groups, per, ...] after checking that groups are consecutive blocks of `per` trials."""
    n = len(X) // per
    assert n * per == len(X)
    if g is not None:
        assert len(g) == n + 1 and (np.diff(g) == per).all(), "groups are not uniform consecutive blocks"
    assert len(ids) == n, (len(ids), n)          # one sample id per group
    return X.reshape(n, per, *X.shape[1:]), ids


def convert(kind, m, s):
    nu = cfg.MICE[m]; R = cfg.DATA
    if kind == "train":
        X, ids, t, g = load(f"{R}/train/{m}/session{s}.npz", nu); np.savez(cfg.cache(f"train_{m}_{s}.npz"), X=X, ids=ids, y=t)
    elif kind == "task3":
        X, ids, t, g = load(f"{R}/test/task3/{m}/session{s}.npz", nu); np.savez(cfg.cache(f"t3_{m}_{s}.npz"), X=X, ids=ids)
    elif kind == "task1":
        X, ids, t, g = load(f"{R}/test/task1/{m}/session{s}.npz", nu); X, ids = grouped(X, ids, g, 20)
        assert X.shape[0] == 340; np.savez(cfg.cache(f"t1_{m}_{s}.npz"), X=X, ids=ids)
    elif kind == "task2":
        X, ids, t, g = load(f"{R}/test/task2/{m}/session{s}.npz", nu); X, ids = grouped(X, ids, g, 4)
        assert X.shape[0] == 2748; np.savez(cfg.cache(f"t2_{m}_{s}.npz"), X=X, ids=ids)
    return X.shape


def build_dict():
    """Render the Level-1 list with Source Han Sans SC, match the 2748 training glyphs exactly, keep the unseen
    300 (first 3048 entries) + the 40 rare two-component characters."""
    from PIL import ImageFont
    from scipy.optimize import linear_sum_assignment
    import common as C
    RP = C.RP
    font = ImageFont.truetype(cfg.FONT, 1600)
    L1 = [l.strip() for l in open(cfg.LEVEL1, encoding="utf8") if l.strip()][:3048]
    G = np.stack([RP.render(c, font) for c in L1]); Rr = np.stack([RP.render(c, font) for c in RP.RARE40])
    tr = np.load(os.path.join(cfg.DATA, "train", "pictures.npz"))["images"]
    a = (tr >= 128).reshape(2748, -1).astype(np.float32); b = (G >= 128).reshape(len(G), -1).astype(np.float32)
    d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    r, c = linear_sum_assignment(d)
    assert d[r, c].max() == 0, "font renderer does not reproduce the training glyphs exactly (need Source Han Sans SC 2.005)"
    seen = np.zeros(len(G), bool); seen[c] = True; un = np.flatnonzero(~seen)
    cand = np.concatenate([G[un], Rr]); names = [L1[i] for i in un] + RP.RARE40
    assert len(cand) == 340
    np.savez(cfg.cache("dict340.npz"), img=cand, names=np.array(names), train_chars=np.array([L1[j] for j in c]))
    return len(cand)


if __name__ == "__main__":
    ap = cfg.parser(__doc__)
    ap.add_argument("--only", help="convert a single file, e.g. train/mice1/session1 or task2/mice2/session5 or dict")
    a = cfg.parse(ap)
    if a.only:
        if a.only == "dict":
            print("dict340", build_dict())
        else:
            kind, m, s = a.only.split("/"); print(a.only, convert(kind, m, int(s.replace("session", ""))))
        sys.exit()
    for m in cfg.MICE:
        for s in range(1, 5):
            for kind in ("train", "task3", "task1"):
                convert(kind, m, s)
        convert("task2", m, 5)
        print(m, "cached", flush=True)
    print("dict340", build_dict())
