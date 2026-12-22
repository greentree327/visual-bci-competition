# v5 = v5a (Task 3 pipeline+decoder) with Task 2 rows replaced by pipeline+decoder decisions (v5/t2_{mouse}.npz). Task 1 unchanged.
import sys, numpy as np, json
sys.path.insert(0,'/home/user/visual-bci-competition/eb_pipeline/v2'); import write_submission as W
OUT='/home/user/visual-bci-competition/eb_pipeline/out/'
ids,ims=W.read_zip(OUT+'submission_v5a.zip'); glyph=np.load('/home/user/data/official/train/pictures.npz')['images']>=128
pos={s:i for i,s in enumerate(ids)}; new={s:ims[i]>0 for s,i in pos.items()}; rep={}
for m in ('mice1','mice2'):
    d=np.load(f'/home/user/work/v5/t2_{m}.npz'); a=d['assign']; sid=[str(x) for x in d['sample_ids']]
    assert len(sid)==2748 and sorted(a.tolist())==list(range(2748)) and all(s in pos for s in sid)
    old=np.array([ims[pos[s]]>0 for s in sid]); rep[f't2_{m}_same_as_v4']=float((old==glyph[a]).all((1,2)).mean())
    for s,c in zip(sid,a): new[s]=glyph[int(c)]
W.write_zip(OUT+'submission_v5.zip',new); i2,im2=W.read_zip(OUT+'submission_v5.zip')
same=lambda t: bool(all((im2[k]==ims[k]).all() for k,s in enumerate(ids) if t in s))
rep.update(rows=len(i2),unique=len(set(i2)),same_order=i2==ids,pixel_values=np.unique(im2).tolist(),t1_identical=same('task1'),t3_identical_to_v5a=same('task3'),counts={t:sum(t in s for s in i2) for t in ('task1','task2','task3')})
json.dump(rep,open(OUT+'submission_v5_validation.json','w'),indent=1); print(json.dumps(rep,indent=1))
