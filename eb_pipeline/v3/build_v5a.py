# v5a = v4 with Task 3 rows replaced by pipeline+decoder decisions (v5/t3_{mouse}_{s}.npz). Task 1 and Task 2 unchanged.
import sys, numpy as np, json
sys.path.insert(0,'/home/user/visual-bci-competition/eb_pipeline/v2')
import write_submission as W
OUT='/home/user/visual-bci-competition/eb_pipeline/out/'; NAME=sys.argv[1]
ids,ims=W.read_zip(OUT+'submission_v4.zip')
glyph=np.load('/home/user/data/official/train/pictures.npz')['images']>=128
pos={s:i for i,s in enumerate(ids)}; new={s:ims[i]>0 for s,i in pos.items()}; rep={}; seen=set()
for m in ('mice1','mice2'):
    for s in range(1,5):
        d=np.load(f'/home/user/work/v5/t3_{m}_{s}.npz'); a=d['assign']; i=d['ids']
        assert sorted(a.tolist())==list(range(2748)) and len(i)==2748
        sid=[f'test_task3_pic{int(x)}' for x in i]; assert not seen&set(sid); seen|=set(sid)
        old=np.array([ims[pos[x]]>0 for x in sid]); rep[f't3_{m}_{s}_same_as_v4']=float((old==glyph[a]).all((1,2)).mean())
        for x,c in zip(sid,a): new[x]=glyph[int(c)]
assert set(new)==set(ids) and len(seen)==21984
W.write_zip(OUT+NAME+'.zip',new); i2,im2=W.read_zip(OUT+NAME+'.zip')
same=lambda t: bool(all((im2[k]==ims[k]).all() for k,s in enumerate(ids) if t in s))
rep.update(rows=len(i2),unique=len(set(i2)),same_order_as_v4=i2==ids,pixel_values=np.unique(im2).tolist(),t1_identical=same('task1'),t2_identical=same('task2'),
  counts={t:sum(t in s for s in i2) for t in ('task1','task2','task3')})
json.dump(rep,open(OUT+NAME+'_validation.json','w'),indent=1); print(json.dumps(rep,indent=1))
