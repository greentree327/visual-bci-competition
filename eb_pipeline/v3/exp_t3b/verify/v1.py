# deliverable checks: shapes, finiteness, ids vs cache, hung/argmax/assign reproduce from LL, comparison with round-1 and enc1
import sys,os,numpy as np
sys.path.insert(0,'/home/user/work/exp_t3'); 
import torch; torch.set_num_threads(1)
from scipy.optimize import linear_sum_assignment
import decide as DC
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128
O='/home/user/work/cache/'; allids=[]
for sub in ('','enc1/'):
    for m in ('mice1','mice2'):
        for s in range(1,5):
            z=np.load(f'/home/user/work/exp_t3b/{sub}t3_{m}_{s}.npz'); L=z['LL']; c=np.load(O+f't3_{m}_{s}.npz')
            ok=dict(shape=L.shape==(2748,2748),dtype=str(L.dtype),finite=bool(np.isfinite(L).all()),ids=bool((z['ids']==c['ids']).all()),
                    perm=len(set(z['assign'].tolist()))==2748 and z['assign'].min()==0 and z['assign'].max()==2747,
                    argmax=bool((z['argmax']==L.argmax(1)).all()))
            h=linear_sum_assignment(-L.astype(np.float64))[1]; ok['hung']=float((h==z['hung']).mean())
            if sub=='' :
                o=DC.decide(L,G,mode='mbr_hung',T=float(z['T'])); ok['assign_repro']=float((o['assign']==z['assign']).mean()); ok['maxp_repro']=float(np.abs(o['maxp']-z['maxp']).max())
                r1=np.load(f'/home/user/work/exp_t3/t3_{m}_{s}.npz'); ok['agree_r1']=float((r1['mbr_hung']==z['assign']).mean())
                e1=np.load(f'/home/user/work/exp_t3b/enc1/t3_{m}_{s}.npz'); ok['agree_enc1']=float((e1['assign']==z['assign']).mean()); ok['corr_enc1']=float(np.corrcoef(L[::7].ravel(),e1['LL'][::7].ravel())[0,1])
                allids+=[f'{m}_{s}_{i}' for i in z['ids']]
            ok['maxp']=float(z['maxp'].mean()); ok['views']=list(z['views']); ok['T']=float(z['T'])
            print(sub,m,s,ok,flush=True)
print('unique ids',len(set(allids)),len(allids))
