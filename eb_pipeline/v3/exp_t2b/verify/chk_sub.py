import csv, io, zipfile, base64, numpy as np, sys
from PIL import Image
OUT="/home/user/visual-bci-competition/eb_pipeline/out/"
def rd(p):
    csv.field_size_limit(10**9)
    raw=zipfile.ZipFile(p).read("submission.csv").decode()
    rows=list(csv.reader(io.StringIO(raw))); assert rows[0]==["sample_id","prediction"]
    ids=[r[0] for r in rows[1:]]; b64=[r[1] for r in rows[1:]]
    ims=[]
    for b in b64:
        im=Image.open(io.BytesIO(base64.b64decode(b))); assert im.mode=="L" and im.size==(64,64); ims.append(np.asarray(im))
    return ids,b64,np.stack(ims),raw
i3,b3,m3,r3=rd(OUT+"submission_v3.zip"); i2,b2,m2,r2=rd(OUT+"submission_v2.zip")
print("rows",len(i3),"unique",len(set(i3)),"same ids/order as v2",i3==i2, "CRLF v3/v2", r3.count("\r\n"), r2.count("\r\n"), "values", np.unique(m3))
t=np.array([s.split("_pic")[0] for s in i3]); print({k:int((t==k).sum()) for k in np.unique(t)})
same=np.array([a==b for a,b in zip(b3,b2)])
for k in np.unique(t): print(k,"byte-identical to v2:",same[t==k].mean())
gl=np.load("/home/user/data/official/train/pictures.npz")["images"]>=128
pos={s:i for i,s in enumerate(i3)}; img=m3>0
assert set(np.unique(m3))<={0,255}
seen=set()
for m in ("mice1","mice2"):
    d=np.load(f"/home/user/work/exp_t2b/t2_{m}.npz"); c=np.load(f"/home/user/work/cache/t2_{m}_5.npz")
    assert (d["ids"]==c["ids"]).all() and all(s==f"test_task2_pic{i}" for s,i in zip(d["sample_ids"],d["ids"]))
    rows=np.array([pos[s] for s in d["sample_ids"]]); seen|=set(rows.tolist())
    for key in ("assign","assign_sinkhorn_argmax","assign_mbr","assign_mbr_hung","assign_hungarian"):
        print("T2",m,key,"rows equal:",(img[rows]==gl[d[key]]).all((1,2)).mean())
    for s in range(1,5):
        d=np.load(f"/home/user/work/exp_t3b/t3_{m}_{s}.npz"); c=np.load(f"/home/user/work/cache/t3_{m}_{s}.npz"); assert (d["ids"]==c["ids"]).all()
        rows=np.array([pos[f"test_task3_pic{i}"] for i in d["ids"]]); seen|=set(rows.tolist())
        print("T3",m,s,{key:float((img[rows]==gl[d[key]]).all((1,2)).mean()) for key in ("assign","hung","argmax")}, "LL finite",np.isfinite(d["LL"]).all(), "uniq",len(np.unique(d["assign"])))
print("T2+T3 rows covered",len(seen),"of",int((t!="test_task1").sum()))
# T1 vs t1_final
d=np.load("/home/user/work/exp_t1/t1_final.npz"); print("t1 keys",d.files)
cand=np.load("/home/user/work/cache/dict340.npz")["img"]>=128
if "sample_id" in d.files:
    rows=np.array([pos[str(s)] for s in d["sample_id"]]); print("T1 rows equal t1_final cand:",(img[rows]==cand[d["cand_index"]]).all((1,2)).mean(), len(rows))
