import numpy as np
K=96; num=lambda s:np.array([int(str(x).split('pic')[-1]) for x in s])
def pk(rows,out):
    D={q:np.concatenate([r[q] for r in rows]) for q in rows[0]}; w=D['w']; r=np.log(np.maximum(w/w[:,:1],1e-6)); q8=np.clip(np.round(-r/13.9*255),0,255).astype(np.uint8)
    np.savez_compressed(out,sid=D['sid'],idx=D['idx'],q8=q8,w0=w[:,0].astype(np.float16) if False else w[:,0],crisp=D['crisp'],maxp=D['maxp']); print(out,len(w),'rows,',(D['maxp']<.4).sum(),'to optimise, top-96 mass %.3f'%w.sum(1).mean())
def row(task,ids,f):
    z=np.load(f); P=z['P']; i=np.argsort(-P,1)[:,:K]; return dict(sid=np.array([f'test_{task}_pic{n}' for n in num(ids)]),idx=i.astype(np.int16),w=np.take_along_axis(P,i,1).astype(np.float32),crisp=z['crisp'].astype(np.int16),maxp=P.max(1).astype(np.float32))
pk([row('task2',np.load(f'/home/user/work/exp_gaze/P_{m}_4.npz')['ids'],f'real_{m}_5.npz') for m in('mice1','mice2')],'jobs9_t2.npz')
R=[]
for m in('mice1','mice2'):
    for s in(1,2,3,4):
        ids=np.load(f'/home/user/work/exp_t3c/t3_{m}_{s}.npz')['ids']; raw=np.load(f'/home/user/data/official/test/task3/{m}/session{s}.npz')['sample_ids']; assert (num(ids)==num(raw)).all(); R.append(row('task3',ids,f'real_{m}_{s}.npz'))
raw=[np.load(f'/home/user/data/official/test/task2/{m}/session5.npz')['sample_ids'] for m in('mice1','mice2')]; assert all((num(r)==num(np.load(f'/home/user/work/exp_gaze/P_{m}_4.npz')['ids'])).all() for r,m in zip(raw,('mice1','mice2'))); pk(R,'jobs9_t3.npz')
o=np.load('../v14/jobs9_t3.npz'); print('ids equal to the v9 job list:',(o['sid']==np.load('jobs9_t3.npz')['sid']).all())
