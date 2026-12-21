# is the repeat index (file order within a char) informative? is T3 test (5th repeat) shifted relative to train?
import numpy as np
ZC='/home/user/work/exp_enc/zc/'; O='/home/user/work/cache/'
import sys; sys.path.insert(0,'/home/user/work/exp_enc'); 
for m,U in (('mice1',134),('mice2',78)):
    Z=np.load(ZC+f'Z_{m}_b5.npy'); st=np.load(ZC+f'stat_{m}_b5.npz'); D=Z.shape[-1]
    for s in range(4):
        mr=Z[s].mean(0)                       # (4,D) mean per repeat idx; null: var 1/2748 per dim (z-scored), minus global
        stat=(mr**2).sum(1)*2748/D            # ~ chi2/D -> expect ~0.75 under null (after removing grand mean: (1-1/4))
        d=np.load(O+f't3_{m}_{s+1}.npz'); X=d['X'].astype(np.float32); e=[8,16,25,33,42,50]
        f=np.sqrt(np.stack([X[...,a:b].sum(-1) for a,b in zip(e[:-1],e[1:])],-1)+.375).reshape(len(X),-1); zt=(f-st['mu'][s])/st['sd'][s]
        mt=zt.mean(0); stt=(mt**2).sum()*2748/D   # null expect ~1.25 (1 + 1/4)
        # ids ordering of train repeats
        tr=np.load(O+f'train_{m}_{s+1}.npz'); o=np.argsort(tr['y'],kind='stable'); ids=tr['ids'][o].reshape(2748,4)
        print(m,s+1,'repeat-mean stat (null .75):',np.round(stat,2),'| test-mean stat (null 1.25): %.2f'%stt,'| max |test mean z| %.3f'%np.abs(mt).max(),'test var ratio %.3f'%zt.var(0).mean(), '| ids of repeats ex:',ids[0], 'sorted within char:',(np.diff(ids,axis=1)>0).all())
