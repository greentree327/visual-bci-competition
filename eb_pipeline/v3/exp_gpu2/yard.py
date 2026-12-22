# ONE-OFF external yardstick (run with python -I): agreement of the real session-5 argmax with the public release's crisp rows.
# Measurement only: nothing is tuned on it, nothing from the release is saved or used as labels.
import csv, sys, numpy as np, torch
f = sys.argv[1]; d = np.load(f)


def sinkhorn(LL, temp, it=30):
    a = (torch.tensor(LL.astype(np.float32)) / temp).double()
    for _ in range(it): a = a - torch.logsumexp(a, 1, keepdim=True); a = a - torch.logsumexp(a, 0, keepdim=True)
    return (a - torch.logsumexp(a, 1, keepdim=True)).exp().numpy()


ref = {}
for row in csv.DictReader(open('/home/user/kaggle_ds/release/predictions_index.csv')):
    if row['sample_id'].startswith('test_task2_pic') and row['kind'] == 'index': ref[int(row['sample_id'].split('pic')[1])] = int(row['train_index'])
for m in ('mice1', 'mice2'):
    ids = d[f'ids_{m}']; lab = np.array([ref.get(int(i), -1) for i in ids]); k = lab >= 0; out = [f'{m}: yardstick rows {k.sum()}']
    for key, L in (('round 0 b5', d[f'LL0_{m}']), ('final b5', d[f'LL_{m}']), ('final mean(b5,w4)', (d[f'LL_{m}'].astype(np.float32) + d[f'LLw4_{m}'].astype(np.float32)) / 2)):
        L = L.astype(np.float32); out.append(f'{key}: argmax {(L.argmax(1)[k] == lab[k]).mean():.3f} / sinkhorn(1.5)-argmax {(sinkhorn(L, 1.5).argmax(1)[k] == lab[k]).mean():.3f}')
    print(' | '.join(out))
