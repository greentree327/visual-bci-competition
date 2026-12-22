import sys, numpy as np, json
sys.path.insert(0,'/home/user/visual-bci-competition/eb_pipeline/v2')
import write_submission as W
OUT='/home/user/visual-bci-competition/eb_pipeline/out/'
ids,ims=W.read_zip(OUT+'submission_v3.zip')
glyph=np.load('/home/user/data/official/train/pictures.npz')['images']>=128
pos={s:i for i,s in enumerate(ids)}
new={s:ims[i]>0 for s,i in pos.items()}
rep={}
for m in ('mice1','mice2'):
    d=np.load(f'exp_t2c/t2gpu_{m}.npz'); a=d['assign']; sid=[str(x) for x in d['sample_ids']]
    assert len(sid)==2748 and all(s.startswith('test_task2_pic') for s in sid) and a.min()>=0 and a.max()<2748
    old=np.array([ims[pos[s]]>0 for s in sid]); rep[f't2_{m}_same_as_v3']=float((old==glyph[a]).all((1,2)).mean())
    rep[f't2_{m}_unique']=int(len(set(a.tolist())))
    for s,c in zip(sid,a): new[s]=glyph[int(c)]
    seen=set()
    for s in range(1,5):
        d=np.load(f'exp_t3c/t3_{m}_{s}.npz'); a=d['assign']; i=d['ids']
        assert sorted(a.tolist())==list(range(2748)) and len(i)==2748
        sid=[f'test_task3_pic{int(x)}' for x in i]; assert not seen&set(sid); seen|=set(sid)
        old=np.array([ims[pos[x]]>0 for x in sid]); rep[f't3_{m}_{s}_same_as_v3']=float((old==glyph[a]).all((1,2)).mean())
        for x,c in zip(sid,a): new[x]=glyph[int(c)]
assert set(new)==set(ids)
order=W.write_zip(OUT+'submission_v4.zip',new)
i2,im2=W.read_zip(OUT+'submission_v4.zip')
rep.update(rows=len(i2),unique=len(set(i2)),same_order_as_v3=i2==ids,pixel_values=np.unique(im2).tolist(),
  t1_identical=bool(all((im2[k]==ims[k]).all() for k,s in enumerate(ids) if 'task1' in s)),
  counts={t:sum(t in s for s in i2) for t in ('task1','task2','task3')})
json.dump(rep,open(OUT+'submission_v4_validation.json','w'),indent=1); print(json.dumps(rep,indent=1))
