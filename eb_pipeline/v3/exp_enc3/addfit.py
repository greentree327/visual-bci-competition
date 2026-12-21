# add {fs}_fit [5,2748,D] + delta_fit (label-free fake-session-5 = session-4 transform, from slot.py fake logs) to s4blind_{mouse}.npz
from lib3 import *
DEL = {'mice1': [2.5, -0.25, 0.03], 'mice2': [0.0, 1.25, -0.05]}
for mi, m in enumerate(MICE):
    models = []
    for f in model_files('nos4', m): n = load(f); models.append((n, corefeat(n)))
    dl = torch.tensor(DEL[m]); y = sum(readout_common(n, F_, mi, n.th[mi, n.act].mean(0).detach() + dl) for n, F_ in models) / len(models)
    sv = {}
    for fs, v in heads(y, mi).items(): sv[f'{fs}_fit'] = v.numpy().astype(np.float32)
    sv['delta_fit'] = dl.numpy(); sv['delta_doc'] = 'dx right px, dy down px, log-scale; rel. to the mean transform of sessions 1-3; label-free fit on session-4 rows (4-trial means, labels unused)'
    npz_append(OUT3 + f's4blind_{m}.npz', sv, OUT3 + f'tmp/s4b_{m}.npz'); print(m, 'ok', flush=True)
