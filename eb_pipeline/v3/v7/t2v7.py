# Task 2 for v7: v5 pipeline LL + 21-ms view (LL0 of exp_t2h, production Huber models) + decoder; cross-fitted weights from the session-4 proxy (exp_t2h/comb0.py, Huber rows)
import numpy as np, sys
sys.path.insert(0,'/home/user/work/exp_t3'); from decide import sinkhorn_posterior, build_utility
from scipy.optimize import linear_sum_assignment
W={'mice1':(0.291,0.173,0.374),'mice2':(0.363,0.154,0.403)}; K=32
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=build_utility(G,cache='/home/user/work/exp_t3/U.npy').astype(np.float32); np.fill_diagonal(U,100)
sid=[];IDX=[];WW=[];CR=[];MP=[]
for m in ('mice1','mice2'):
    d=np.load(f'/home/user/work/exp_t2c/t2gpu_{m}.npz'); H=np.load(f'/home/user/work/exp_dec/dl/t2final/H5_{m}.npy',allow_pickle=False)[0].astype(np.float32); ids=np.load(f'/home/user/work/exp_dec/dl/t2final/ids5_{m}.npy',allow_pickle=False)
    b=np.load(f'/home/user/work/exp_t2h/LL_{m}_4_full_b10.npz'); names=[str(s) for s in d['sample_ids']]
    assert [f'test_task2_pic{int(i)}' for i in ids]==names==[f'test_task2_pic{int(i)}' for i in b['ids']] and np.isfinite(H).all() and np.isfinite(b['LL0']).all()
    c=lambda L:L-L.max(1,keepdims=True); a,q,w=W[m]; S=a*c(d['LL'])+q*c(b['LL0'])+w*H
    P=sinkhorn_posterior(S,T=1.0).astype(np.float32); P/=P.sum(1,keepdims=True); rr,cc=linear_sum_assignment(-(P@U.T).astype(np.float64)); crisp=np.empty(2748,int); crisp[rr]=cc
    v5=np.load(f'/home/user/work/v5/t2_{m}.npz'); am=lambda x:x.argmax(1)
    print(m,'changed vs v5 %.3f'%(crisp!=v5['assign']).mean(),'| maxp %.3f (v5 %.3f)'%(P.max(1).mean(),v5['maxp'].mean()),'| argmax agreement pipe-b10 %.3f dec-b10 %.3f dec-pipe %.3f'%((am(d['LL'])==am(b['LL0'])).mean(),(am(H)==am(b['LL0'])).mean(),(am(H)==am(d['LL'])).mean()),'top32 mass %.3f'%np.sort(P,1)[:,-K:].sum(1).mean())
    np.savez(f't2_{m}.npz',sample_ids=d['sample_ids'],assign=crisp,maxp=P.max(1)); idx=np.argsort(-P,1)[:,:K]
    sid+=names; IDX.append(idx.astype(np.int16)); WW.append(np.take_along_axis(P,idx,1)); CR.append(crisp.astype(np.int16)); MP.append(P.max(1))
np.savez_compressed('jobs_t2.npz',sid=np.array(sid),idx=np.concatenate(IDX),w=np.concatenate(WW).astype(np.float32),crisp=np.concatenate(CR),maxp=np.concatenate(MP).astype(np.float32))
