"""Render score-optimised images for the rows in a job file. Standalone (numpy, scipy, torch on CPU).
usage: python run_render.py JOBS.npz OUT.npz --pictures PATH/train/pictures.npz --baseline PATH/baseline [--workers 16]
Resumable: rerun the same command to continue. Settings are the ones fixed on held-out data (do not change)."""
import os, sys, argparse, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
TOPK = 32; ROUNDS = 3; STEPS = 10; LR = 0.35; REG_ITERS = 30; POWER = 1.6; GATE_ITERS = 40; SKIP_ABOVE = 0.4
_G = None
def _init(G, baseline):
    global _G
    for p in (os.path.dirname(os.path.abspath(__file__)), baseline):
        if p not in sys.path: sys.path.insert(0, p)
    import torch; torch.set_num_threads(1); _G = G
def _row(a):
    r, idx, w, crisp = a
    import torch, olib2 as o
    T = _G[idx]; init = (T * w[:, None, None]).sum(0); init = init / max(init.max(), 1e-6)
    img = o.optimise(T, w, init, rounds=ROUNDS, steps=STEPS, lr=LR, reg_iters=REG_ITERS)
    out = o.finish(img, POWER); Tt = torch.tensor(T)
    eo = float((o.fscore((out / 255.).astype(np.float32), Tt, GATE_ITERS) * w).sum())
    ec = float((o.fscore(_G[crisp], Tt, GATE_ITERS) * w).sum())
    return r, out, eo, ec
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('jobs'); ap.add_argument('out'); ap.add_argument('--pictures', required=True); ap.add_argument('--baseline', required=True)
    ap.add_argument('--workers', type=int, default=16); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    G = (np.load(a.pictures, allow_pickle=False)['images'] >= 128).astype(np.float32); J = dict(np.load(a.jobs, allow_pickle=False))   # read fully: lazy reads from two threads can fail; n = len(J['crisp'])
    opt = np.zeros((n, 64, 64), np.uint8); Eo = np.full(n, np.nan); Ec = np.full(n, np.nan)
    if os.path.exists(a.out):
        with np.load(a.out, allow_pickle=False) as d:      # close the file: Windows cannot replace an open file
            if np.array_equal(d['crisp'], J['crisp']): opt, Eo, Ec = d['opt'].copy(), d['Eo'].copy(), d['Ec'].copy()
    todo = [r for r in range(n) if J['maxp'][r] < SKIP_ABOVE and np.isnan(Eo[r])]
    if a.limit: todo = todo[:a.limit]
    print('rows', n, 'to do', len(todo), 'workers', a.workers, flush=True)
    def jobs():
        for r in todo:
            w = J['w'][r].astype(np.float64); yield r, J['idx'][r].astype(np.int64), w / w.sum(), int(J['crisp'][r])
    def save():
        np.savez_compressed(a.out + '.tmp.npz', opt=opt, Eo=Eo, Ec=Ec, crisp=J['crisp'], sid=J['sid']); os.replace(a.out + '.tmp.npz', a.out)
    t0 = time.time()
    if todo:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(a.workers, initializer=_init, initargs=(G, a.baseline)) as pool:
            for k, (r, im, eo, ec) in enumerate(pool.imap_unordered(_row, jobs(), chunksize=4)):
                opt[r] = im; Eo[r] = eo; Ec[r] = ec
                if k % 200 == 199:
                    save(); el = time.time() - t0; print(f'{k + 1}/{len(todo)} done, {el / 60:.0f} min elapsed, about {el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left', flush=True)
        save()
    print('finished; rows where the optimised image wins by more than 2 points: %d of %d' % (int(np.nansum(Eo - Ec > 2.0)), n), flush=True)
