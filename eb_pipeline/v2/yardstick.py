"""MEASUREMENT ONLY: agreement of a submission zip with an external reference release (e.g. the public 59.31 team's
released predictions). The reference is never used as a label, target or tuning signal anywhere in this pipeline.
The release directory is untrusted downloaded data: run isolated, e.g.

  python -I yardstick.py --sub out/submission_v2.zip --release /path/to/release --cache CACHE --data DATA

Expects in --release: predictions_index.csv (sample_id, kind, train_index; kind == 'index' -> crisp train glyph) and
own_pixels.npz (sample_ids, images) for the rows that are not train glyphs (Task 1 and gray rows).
Prints, per task x mouse cell, the fraction of the reference's CRISP rows on which the submission shows the same glyph.
"""
import argparse, base64, csv, io, zipfile
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--sub", required=True, nargs="+"); ap.add_argument("--release", required=True)
ap.add_argument("--cache", required=True); ap.add_argument("--data", required=True)
a = ap.parse_args()
csv.field_size_limit(10 ** 9)


def read_zip(p):
    rows = list(csv.reader(io.StringIO(zipfile.ZipFile(p).read("submission.csv").decode())))[1:]
    return [r[0] for r in rows], np.stack([np.asarray(Image.open(io.BytesIO(base64.b64decode(r[1])))) for r in rows]) > 0


gl = np.load(f"{a.data}/train/pictures.npz")["images"] >= 128
ids, _ = read_zip(a.sub[0]); pos = {s: i for i, s in enumerate(ids)}
task = np.array([s.split("_")[1] for s in ids]); mouse = np.empty(len(ids), object)
for m in ("mice1", "mice2"):
    for s in range(1, 5):
        for t, pre in (("task1", "t1"), ("task3", "t3")):
            mouse[[pos[f"test_{t}_pic{i}"] for i in np.load(f"{a.cache}/{pre}_{m}_{s}.npz")["ids"]]] = m
    mouse[[pos[f"test_task2_pic{i}"] for i in np.load(f"{a.cache}/t2_{m}_5.npz")["ids"]]] = m
ref = np.zeros((len(ids), 64, 64), bool); has = np.zeros(len(ids), bool)
for r in csv.DictReader(open(f"{a.release}/predictions_index.csv")):
    if r["kind"] == "index" and r["sample_id"].split("_")[1] in ("task2", "task3"):
        ref[pos[r["sample_id"]]] = gl[int(r["train_index"])]; has[pos[r["sample_id"]]] = True
R = np.load(f"{a.release}/own_pixels.npz")
for s, im in zip(R["sample_ids"], R["images"]):
    s = str(s)
    if s.startswith("test_task1_"):
        ref[pos[s]] = im >= 128; has[pos[s]] = True
for p in a.sub:
    i2, im = read_zip(p); assert i2 == ids
    ag = (im == ref).all((1, 2))
    print(p)
    for t in ("task1", "task2", "task3"):
        for m in ("mice1", "mice2"):
            k = (task == t) & (mouse == m); kc = k & has
            print(f"  {t} {m}: rows {k.sum():6d}  crisp reference rows {kc.sum():6d}  agreement {ag[kc].mean():.4f}")
