"""Write the final submission zip: base zip + rendered rows.
usage: python make_submission.py BASE.zip OUT.zip --pictures PATH/train/pictures.npz RESULT.npz [RESULT2.npz ...]
For every row in a result file: image = optimised gray image where its expected score beats the crisp glyph by more than MARGIN, else the crisp glyph.
All other rows are copied from BASE.zip unchanged."""
import sys, io, csv, zipfile, base64, argparse, json, os
import numpy as np
from PIL import Image
MARGIN = 2.0
def b64(img):
    b = io.BytesIO(); Image.fromarray(np.asarray(img, np.uint8), mode='L').save(b, format='PNG'); return base64.b64encode(b.getvalue()).decode('ascii')
ap = argparse.ArgumentParser(); ap.add_argument('base'); ap.add_argument('out'); ap.add_argument('--pictures', required=True); ap.add_argument('results', nargs='+'); a = ap.parse_args()
csv.field_size_limit(10 ** 9)
rows = list(csv.reader(io.StringIO(zipfile.ZipFile(a.base).read('submission.csv').decode()))); assert rows[0] == ['sample_id', 'prediction']
ids = [r[0] for r in rows[1:]]; pred = {r[0]: r[1] for r in rows[1:]}; assert len(pred) == len(ids) == 30200
G = (np.load(a.pictures, allow_pickle=False)['images'] >= 128).astype(np.uint8) * 255; rep = {}
for f in a.results:
    with np.load(f, allow_pickle=False) as z_: d = {k: z_[k] for k in z_.files}   # load once: indexing the npz re-reads the whole array
    sid = [str(s) for s in d['sid']]; assert set(sid) <= set(ids) and len(set(sid)) == len(sid)
    done = ~np.isnan(d['Eo']); use = done & (d['Eo'] - d['Ec'] > MARGIN); n_gray = 0
    for k, s in enumerate(sid):
        img = d['opt'][k] if use[k] else G[int(d['crisp'][k])]; pred[s] = b64(img); n_gray += int(use[k])
    rep[os.path.basename(f)] = dict(rows=len(sid), optimised=int(done.sum()), gray_used=n_gray, gray_fraction=round(n_gray / len(sid), 4))
buf = io.StringIO(); w = csv.writer(buf); w.writerow(['sample_id', 'prediction'])
for s in ids: w.writerow([s, pred[s]])
with zipfile.ZipFile(a.out + '.tmp', 'w', zipfile.ZIP_DEFLATED) as z: z.writestr('submission.csv', buf.getvalue())
os.replace(a.out + '.tmp', a.out)
chk = list(csv.reader(io.StringIO(zipfile.ZipFile(a.out).read('submission.csv').decode())))
ok = [r[0] for r in chk[1:]] == ids and all(Image.open(io.BytesIO(base64.b64decode(r[1]))).size == (64, 64) and Image.open(io.BytesIO(base64.b64decode(r[1]))).mode == 'L' for r in chk[1:])
new_, old_ = dict(chk[1:]), dict(rows[1:])
rep.update(rows=len(chk) - 1, unique=len(set(r[0] for r in chk[1:])), same_ids_and_order_as_base=[r[0] for r in chk[1:]] == ids, all_64x64_gray_png=bool(ok),
           unchanged_task1=all(new_[s] == old_[s] for s in ids if 'task1' in s))
print(json.dumps(rep, indent=1))
