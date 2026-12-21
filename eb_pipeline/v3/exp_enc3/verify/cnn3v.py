# ENC3 production in-sample encoder trainer (all chars; optional session-blind / repeat-blind). Model = exp_enc2/cnn2.Enc.
# usage: python cnn3.py SEED EPOCHS TAG        env: NT ARCH CH (STN=1 TLR=10 DW=0.3 T1X=2 forced defaults) SKIP=s (session idx never used)
#        REPX=r (repeat index r of every char in every session excluded from the targets)
import sys, os
for k, v in dict(STN='1', TLR='10', DW='0.3', T1X='2').items(): os.environ.setdefault(k, v)
sys.path.insert(0, '/home/user/work/exp_enc'); sys.path.insert(0, '/home/user/work/exp_enc2')
from common import *
import cnn2
from cnn2 import Enc, split, shift, HEADS, t1_targets, cfg_from_env
import time
torch.set_num_threads(NT)
OUT3 = '/home/user/work/exp_enc3/verify/'; S = 4
seed = int(sys.argv[1]); EP = int(sys.argv[2]); tag = sys.argv[3]
REPX = int(os.environ.get('REPX', '-1'))
cfg = cfg_from_env(); cfg['REPX'] = REPX; print(cfg, 'seed', seed, 'EP', EP, flush=True)
torch.manual_seed(seed); np.random.seed(seed)
keep = [r for r in range(4) if r != REPX]
Y = {}; Wh = {}; Y1 = {}
for h in HEADS:
    t1 = t1_targets(h)
    for m in MICE:
        Z, _, _ = load_train(m, h); Y[m, h] = torch.tensor(Z[:, :, keep].mean(2).transpose(1, 0, 2).copy()); Y1[m, h] = torch.tensor(t1[m])
        ws = []; CC = np.load(OUT + f'zc/C_{m}_{h}.npy').mean(0).astype(np.float64)
        for s in range(S):
            C = CC[s]; dg = np.diag(np.diag(C)); W_ = cfg['WHITE']
            ev, V = torch.linalg.eigh(torch.tensor(W_ * C + (1 - W_) * dg)); ws.append(((V / ev.sqrt()) @ V.T).numpy())
        Wh[m, h] = torch.tensor(np.stack(ws), dtype=torch.float32); del Z
net = Enc(cfg); X = torch.tensor(IMG)[:, None]; XC = torch.tensor(CAND)[:, None]
items = np.concatenate([np.arange(2748), 2748 + np.arange(340)]); nbat = (len(items) + 63) // 64
pg = [{'params': [p for n_, p in net.named_parameters() if n_ not in ('th', 'th1')]}, {'params': [net.th1], 'weight_decay': 0.0}, {'params': [net.th], 'weight_decay': 0.0}]
mlr = [3e-3, 3e-3 * cfg['TLR'], 3e-3 * cfg['TLR']]
opt = torch.optim.AdamW(pg, 3e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, mlr, total_steps=EP * nbat)
t0 = time.time()


def wloss(p, y, W): return torch.einsum('bsd,sde->bse', p - y, W).pow(2).mean(2)[:, net.act].mean(1)


curve = []
for ep in range(EP):
    net.train(); pm = np.random.permutation(items); tot = 0; tota = 0; na_tot = 0
    for i in range(0, len(items), 64):
        idx = pm[i:i + 64]; a = torch.tensor(idx[idx < 2748]); c = torch.tensor(idx[idx >= 2748] - 2748)
        dy, dx = np.random.randint(-1, 2, 2); xb = torch.cat([X[a], XC[c]]); na = len(a); loss = 0; la = 0
        f = net.core(shift(xb, int(dy), int(dx)))
        out = torch.cat([net.readout(f[:na]), net.readout(f[na:], th_override=net.th + net.th1) + net.b1[None]]) if len(c) else net.readout(f)
        o = split(out)
        for (m, h), p in o.items():
            l0 = wloss(p[:na], Y[m, h][a], Wh[m, h]).sum(); l = l0; la += l0.item() / len(o)
            if len(c): l = l + cfg['T1W'] * wloss(p[na:], Y1[m, h][c], Wh[m, h]).sum()
            loss = loss + l / (na + cfg['T1W'] * len(c))
        loss = loss / len(o); tot += loss.item() * len(idx); tota += la; na_tot += na
        opt.zero_grad(); (loss + net.reg()).backward(); opt.step(); sched.step()
    curve.append((tot / len(items), tota / na_tot))
    ths = ' th ' + np.array2string(net.th.detach().numpy().reshape(8, -1), precision=2, separator=',').replace('\n', '') if ep % 10 == 0 or ep == EP - 1 else ''
    print(f'ep {ep} loss {tot / len(items):.4f} trainchar {tota / na_tot:.4f} {time.time() - t0:.0f}s{ths}', flush=True)
torch.save({'cfg': cfg, 'state': net.state_dict(), 'fold': -1, 'seed': seed, 'ep': EP, 'curve': np.array(curve)}, OUT3 + f'models/{tag}_s{seed}.pt')
# in-sample predictions of the 2748 train glyphs, each session readout at its own transform (9-shift TTA on core features)
net.eval()
with torch.no_grad():
    F_ = torch.cat([sum(net.core(shift(X[i:i + 256], a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9 for i in range(0, 2748, 256)])
    own = split(net.readout(F_))
np.savez(OUT3 + f'raw/{tag}_s{seed}.npz', curve=np.array(curve), **{f'{m}_{h}_in': v.numpy().transpose(1, 0, 2).astype(np.float32) for (m, h), v in own.items()})
for m in MICE:      # quick fit report: FEV of the in-sample prediction vs the training target (and vs held-out repeat if REPX)
    Z, _, _ = load_train(m, 'b5'); P = own[m, 'b5'].numpy().transpose(1, 0, 2); msg = []
    for s in range(S):
        nv1 = Z[s].var(1, ddof=1).mean(0); yk = Z[s][:, keep].mean(1); sv = (Z[s].mean(1).var(0) - nv1 / 4).sum()
        fe = 1 - (((P[s] - yk) ** 2).mean(0) - nv1 / len(keep)).sum() / sv; t = f's{s + 1} fit {fe:.3f}'
        if REPX >= 0: t += f' heldout-rep {1 - (((P[s] - Z[s][:, REPX]) ** 2).mean(0) - nv1).sum() / sv:.3f}'
        msg.append(t)
    print(f'FEV {tag} s{seed} {m} b5:', ' | '.join(msg), flush=True)
