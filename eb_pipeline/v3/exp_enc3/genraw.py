# import an external all-char model of the same class (exp_enc2 p1_f-1_s0, 30 epochs) as an extra seed: copy + in-sample raw predictions
from lib3 import *
import shutil
src, name = sys.argv[1], sys.argv[2]
shutil.copy(src, OUT3 + f'models/{name}.pt'); net = load(OUT3 + f'models/{name}.pt')
with torch.no_grad(): own = split(net.readout(corefeat(net)))
np.savez(OUT3 + f'raw/{name}.npz', **{f'{m}_{h}_in': v.numpy().transpose(1, 0, 2).astype(np.float32) for (m, h), v in own.items()})
