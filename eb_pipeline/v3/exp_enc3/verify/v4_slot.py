# verifier: re-run of the fake-session-5 slot LOTO experiment with a FRESH row shuffle (seed from argv) + wrong-truth control
import sys, os; os.environ['NT'] = '1'; os.environ['PTEMP'] = '1'; os.environ['ROUNDS'] = '1'; os.environ['LAM'] = '1'; sys.path.insert(0, '/home/user/work/exp_enc3')
from lib3 import *
torch.set_num_threads(1)
from slot import *
m = sys.argv[1]; seed = int(sys.argv[2]); mi = list(MICE).index(m); fl = model_files('nos4', m)
d = np.load(O + f'train_{m}_4.npz'); o = np.argsort(d['y'], kind='stable'); F = {fs: zs(feat(d['X'][o], fs).reshape(2748, 4, -1)) for fs in HEADS}
perm = np.random.default_rng(seed).permutation(2748); F = {k: v[perm] for k, v in F.items()}; wrong = np.random.default_rng(seed + 1).permutation(2748)
models = [(n_, corefeat(n_)) for n_ in map(load, fl)]; act = models[0][0].act; print(m, [os.path.basename(f) for f in fl], 'act', act, 'seed', seed, flush=True)
h = herr(m, act); C1 = noise_cov(F['b5']); x4 = torch.tensor(F['b5'].mean(1)); Lw4 = whit(C1, 4, h); Lw1 = whit(C1, 1, h)
delta = fit_delta(models, mi, x4, Lw4, np.zeros(3, np.float32), labels=None, log=f' {m} label-free fit (no labels passed):')
Ps = [pooled(n_, F_, mi, n_.th[mi, n_.act].mean(0).detach() + delta) for n_, F_ in models]; inits = [init_slot(n_, mi, 3) for n_, _ in models]
sh = sum(readout_common(n_, F_, mi, n_.th[mi, n_.act].mean(0).detach() + delta)[:, 4] for n_, F_ in models) / len(models); Tsh = tosets(sh); del models
def t1(LL, tr=perm): return '%.3f / %.3f' % (float((LL.argmax(1).numpy() == tr).mean()), float((sinkhorn(LL, 1.0).argmax(1).numpy() == tr).mean()))
LL = loglik(Tsh['b5'], x4, Lw4); print(f' shared readout at fit: top1/sink {t1(LL)} | wrong-truth {t1(LL, wrong)}', flush=True)
LLr = [0, 0]
for j in range(4):
    keep = [k for k in range(4) if k != j]; hist = chain(Ps, inits, {fs: v[:, keep] for fs, v in F.items()}, C1, h, 1.0, 1.0, 1); xj = torch.tensor(F['b5'][:, j])
    for rd in range(2): LLr[rd] = LLr[rd] + loglik(hist[rd]['b5'], xj, Lw1)
for rd in range(2): print(f' LOTO round {rd}: top1/sink {t1(LLr[rd])} | wrong-truth {t1(LLr[rd], wrong)}', flush=True)
c0 = LLr[0].argmax(1).numpy() == perm; c1 = LLr[1].argmax(1).numpy() == perm; a = int((c1 & ~c0).sum()); b = int((c0 & ~c1).sum()); print(f' paired round1 vs round0 top1: gained {a} lost {b} z={(a - b) / max(np.sqrt(a + b), 1):.2f}')
