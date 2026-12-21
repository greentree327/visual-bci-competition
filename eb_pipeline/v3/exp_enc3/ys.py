# ONE-OFF external yardstick (run with python -I): agreement of plain 2748-way argmax on real session-5 rows with the public release's
# crisp rows, for the enc3 session-5 templates. Measurement only: nothing is tuned on it, nothing from the release is saved.
import sys, os; sys.path.insert(0, '/home/user/work/exp_enc3'); os.environ.setdefault('NT', '1')
from lib3 import *
from slot import loglik, sinkhorn
import csv


def refidx(m):
    off = 0 if m == "mice1" else 2748; r = -np.ones(2748, int)
    for row in csv.DictReader(open("/home/user/kaggle_ds/release/predictions_index.csv")):
        if row["sample_id"].startswith("test_task2_pic") and row["kind"] == "index":
            i = int(row["sample_id"].split("pic")[1]) - off
            if 0 <= i < 2748: r[i] = int(row["train_index"])
    return r


for m in MICE:
    lab = refidx(m); keep = lab >= 0; d = np.load(O + f't2_{m}_5.npz'); F = zs(feat(d['X'], 'b5')); o = np.load(OUT3 + f's5in_{m}.npz')
    h = herr(m, [0, 1, 2, 3]); C1 = noise_cov(F); x4 = torch.tensor(F.mean(1)); Lw4 = whit(C1, 4, h); Lw1 = whit(C1, 1, h)
    def ag(LL): return '%.3f / sinkhorn-argmax %.3f' % ((LL.argmax(1).numpy()[keep] == lab[keep]).mean(), (sinkhorn(LL, 1.0).argmax(1).numpy()[keep] == lab[keep]).mean())
    T = {'shared readout, mean transform (no shift)': o['b5_shift'][3, 3, 4].astype(np.float32), 'shared readout at delta_fit': o['b5_fit'][4],
         'session-4 readout at delta_fit': o['b5_fit'][3], 's5slot init (gap-weighted)': o['s5slot_b5_init'], 's5slot trained on all 4 trials (self-confirming)': o['s5slot_b5']}
    print(m, 'models', list(o['models']), 'n yardstick rows', keep.sum())
    for k, t in T.items(): print(f'  {k}: {ag(loglik(torch.tensor(t), x4, Lw4))}')
    xs = [torch.tensor(F[:, j]) for j in range(4)]
    print('  LOTO-scored (sum of 4 single-trial LLs) slot init:', ag(sum(loglik(torch.tensor(o['s5slot_b5_init']), xs[j], Lw1) for j in range(4))),
          '| slot trained without the scored trial:', ag(sum(loglik(torch.tensor(o['s5slot_b5_loto'][j]), xs[j], Lw1) for j in range(4))), flush=True)
