"""Assemble the Kaggle submission (zip with submission.csv: sample_id,prediction; prediction = base64 PNG, 64x64, mode L,
ink = 255 on black) from the per-task assignment files.

  python write_submission.py --work WORK --cache CACHE --data DATA --out out/submission_v2.zip [--like old_submission.zip]

Inputs (defaults are the files written by run_t1.py / run_t2.py / run_t3.py into WORK; each can be overridden):
  --t1  t1_final.npz           keys sample_id, cand_index (index into CACHE/dict340.npz img)
  --t2  t2_{mouse}.npz         keys sample_ids, assign_sinkhorn_argmax (train char index)      [--t2-key to change]
  --t3  t3_{mouse}_{s}.npz     keys ids (pic number), mbr_hung (train char index)              [--t3-key to change]
--like: a previously accepted submission; the new file must have exactly the same sample_id list in the same order,
        and the per-task fraction of changed images is reported.
"""
import base64, csv, io, json, os, sys, zipfile
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg

EXPECT = {"task1": 2720, "task2": 5496, "task3": 21984}


def png_b64(img_bool):
    b = io.BytesIO()
    Image.fromarray((np.asarray(img_bool) > 0).astype(np.uint8) * 255, mode="L").save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode("ascii")


def sort_key(sid):
    return (sid.split("_pic")[0], int(sid.split("_pic")[1]))


def write_zip(path, preds):
    """preds: dict sample_id -> (64,64) bool image. Same writer conventions as eb_pipeline/run_pipeline.write_submission."""
    order = sorted(preds, key=sort_key)
    buf = io.StringIO(); w = csv.writer(buf); w.writerow(["sample_id", "prediction"])
    for sid in order:
        w.writerow([sid, png_b64(preds[sid])])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", buf.getvalue())
    os.replace(tmp, path)
    return order


def read_zip(path):
    """-> (list of ids in file order, uint8 array [n,64,64])"""
    csv.field_size_limit(10 ** 9)
    rows = list(csv.reader(io.StringIO(zipfile.ZipFile(path).read("submission.csv").decode())))
    assert rows[0] == ["sample_id", "prediction"], rows[0]
    ids, ims = [], []
    for sid, b in rows[1:]:
        im = Image.open(io.BytesIO(base64.b64decode(b)))
        assert im.mode == "L" and im.size == (64, 64), (sid, im.mode, im.size)
        ids.append(sid); ims.append(np.asarray(im))
    return ids, np.stack(ims)


def collect(a):
    glyph = np.load(os.path.join(cfg.DATA, "train", "pictures.npz"))["images"] >= 128
    cand = np.load(cfg.cache("dict340.npz"))["img"] >= 128
    assert glyph.shape == (2748, 64, 64) and cand.shape == (340, 64, 64)
    preds = {}
    d = np.load(a.t1 or cfg.work("t1_final.npz"))
    for sid, c in zip(d["sample_id"], d["cand_index"]):
        preds[str(sid)] = cand[int(c)]
    for m in cfg.MICE:
        d = np.load((a.t2 or cfg.work("t2_{mouse}.npz")).format(mouse=m))
        for sid, c in zip(d["sample_ids"], d[a.t2_key]):
            preds[str(sid)] = glyph[int(c)]
        for s in range(1, 5):
            d = np.load((a.t3 or cfg.work("t3_{mouse}_{s}.npz")).format(mouse=m, s=s))
            for i, c in zip(d["ids"], d[a.t3_key]):
                preds[f"test_task3_pic{int(i)}"] = glyph[int(c)]
    return preds


def validate(path, like=None):
    ids, ims = read_zip(path)
    rep = {"rows": len(ids), "unique_ids": len(set(ids)), "all_64x64_L": True,
           "pixel_values": sorted(int(v) for v in np.unique(ims)),
           "per_task": {t: sum(s.startswith(f"test_{t}_") for s in ids) for t in EXPECT}}
    assert rep["rows"] == rep["unique_ids"] == 30200 and rep["per_task"] == EXPECT, rep
    assert rep["pixel_values"] == [0, 255], rep["pixel_values"]
    assert ids == sorted(ids, key=sort_key)
    if like:
        oid, oim = read_zip(like)
        rep["same_id_set_as_reference_file"] = set(oid) == set(ids)
        rep["same_row_order_as_reference_file"] = oid == ids
        assert rep["same_row_order_as_reference_file"]
        rep["reference_pixel_values"] = sorted(int(v) for v in np.unique(oim))
        ch = (ims != oim).any((1, 2)); t = np.array([s.split("_")[1] for s in ids])
        rep["fraction_rows_changed_vs_reference"] = {k: float(ch[t == k].mean()) for k in EXPECT}
        rep["ink_fraction"] = {"new": float((ims > 0).mean()), "reference": float((oim > 0).mean())}
    return rep


if __name__ == "__main__":
    ap = cfg.parser(__doc__)
    ap.add_argument("--out", required=True); ap.add_argument("--like")
    ap.add_argument("--t1"); ap.add_argument("--t2"); ap.add_argument("--t3")
    ap.add_argument("--t2-key", default="assign_sinkhorn_argmax"); ap.add_argument("--t3-key", default="mbr_hung")
    a = cfg.parse(ap)
    preds = collect(a)
    n = {t: sum(k.startswith(f"test_{t}_") for k in preds) for t in EXPECT}
    assert n == EXPECT, n
    write_zip(a.out, preds)
    rep = validate(a.out, a.like)
    json.dump(rep, open(os.path.splitext(a.out)[0] + "_validation.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))
