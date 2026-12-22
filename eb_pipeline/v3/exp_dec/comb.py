# Combine decoder scores with the real Task-3 proxy pipeline likelihood.  usage: python comb.py KERNEL GROUP [GROUP ...]
# pLL rows = chars (repeat-3 trial), truth = diagonal. Weights (pipeline temperature a, decoder weight w, recon weight v) are fitted by NLL on one
# random half of the rows and scored on the other half, both ways (2-fold cross-fit) -> every reported number is on rows not used for fitting.
import numpy as np, torch, glob, sys, os
torch.set_num_threads(4); K = sys.argv[1]; D = f'/home/user/work/exp_dec/dl/{K}/'; ar = torch.arange(2748)
half = torch.tensor(np.random.default_rng(0).permutation(2748) % 2 == 0)
def fit(mats, mask):
    p = torch.zeros(len(mats), requires_grad=True); p.data[0] = 0.; base = torch.tensor([0.] + [-3.] * (len(mats) - 1))
    opt = torch.optim.LBFGS([p], lr=.5, max_iter=60, line_search_fn='strong_wolfe'); ms = [m[mask] for m in mats]; idx = ar[mask]
    def cl():
        opt.zero_grad(); s = sum((p[i] + base[i]).exp() * ms[i] for i in range(len(ms))); l = -torch.log_softmax(s, 1)[torch.arange(len(idx)), idx].mean(); l.backward(); return l
    opt.step(cl); return (p.detach() + base).exp()
def cf(mats):
    """cross-fitted combined score: weights from the other half"""
    out = torch.zeros(2748, 2748); ws = []
    for mk in (half, ~half):
        w = fit(mats, ~mk); out[mk] = sum(w[i] * mats[i][mk] for i in range(len(mats))); ws.append(w)
    return out, torch.stack(ws).mean(0)
def sink(s, it=100):
    """balanced Sinkhorn (every glyph shown once) on scores -> argmax accuracy"""
    L = torch.log_softmax(s.double(), 1)
    for _ in range(it): L = L - torch.logsumexp(L, 0, keepdim=True); L = L - torch.logsumexp(L, 1, keepdim=True)
    return (L.argmax(1) == ar).float().mean().item()
top1 = lambda s: (s.argmax(1) == ar).float().mean().item(); nll = lambda s: -torch.log_softmax(s, 1)[ar, ar].mean().item()
rows = []; import json
for g in sys.argv[2:]:
    for m in ('mice1', 'mice2'):
        if not os.path.exists(D + f'C_{g}_{m}.npy'): continue
        C = torch.tensor(np.load(D + f'C_{g}_{m}.npy')).float(); R = torch.tensor(np.load(D + f'R_{g}_{m}.npy')).float() if os.path.exists(D + f'R_{g}_{m}.npy') else None
        for k, s in enumerate((0, 3)):
            LL = torch.tensor(np.load(glob.glob(f'/home/user/work/exp_t3c/tmp/pLL_{m}_{s}_i-*_v6.npy')[0])).float()
            P, wp = cf([LL]); Dc, wd = cf([C[k]]); Cb, wc = cf([LL, C[k]]); ok_p = P.argmax(1) == ar; ok_c = Cb.argmax(1) == ar
            r = dict(g=g, m=m, s=s + 1, sk=(sink(P), sink(Cb)), pipe=(top1(LL), nll(LL)), pipeT=(top1(P), nll(P)), dec=(top1(Dc), nll(Dc)), comb=(top1(Cb), nll(Cb)), w=wc.tolist(), gain=int((ok_c & ~ok_p).sum()), loss=int((ok_p & ~ok_c).sum()))
            if R is not None:
                Rc, _ = cf([R[k]]); C3, w3 = cf([LL, C[k], R[k]]); CR, _ = cf([LL, R[k]]); r.update(rec=(top1(Rc), nll(Rc)), comb_rec=(top1(CR), nll(CR)), comb3=(top1(C3), nll(C3)), w3=w3.tolist())
            rows.append(r)
            print(f"{g} {m} s{s+1} | pipeline {r['pipe'][0]:.4f}/{r['pipe'][1]:.3f} (T-tuned {r['pipeT'][0]:.4f}/{r['pipeT'][1]:.3f}) | decoder {r['dec'][0]:.4f}/{r['dec'][1]:.3f} | combined {r['comb'][0]:.4f}/{r['comb'][1]:.3f} w={wc[0]:.2f},{wc[1]:.3f} flips +{r['gain']}/-{r['loss']} | Sinkhorn top-1 pipe {r['sk'][0]:.4f} comb {r['sk'][1]:.4f}"
                  + (f" | recon {r['rec'][0]:.4f}/{r['rec'][1]:.3f} pipe+recon {r['comb_rec'][0]:.4f}/{r['comb_rec'][1]:.3f} all3 {r['comb3'][0]:.4f}/{r['comb3'][1]:.3f}" if R is not None else ''), flush=True)
json.dump(rows, open(D + 'comb_' + '_'.join(sys.argv[2:]) + '.json', 'w'))
