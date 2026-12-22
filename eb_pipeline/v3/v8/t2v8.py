# Task 2 for v8 = v7 rule + the real-trial b5 decoder (exp_syn/syn3.py) on mice1 only (weights exp_syn/comb2.py 'v7 + dec real'; mice2 unchanged). v7 text: v5 pipeline LL + 21-ms view (LL0 of exp_t2h, production Huber models) + decoder; cross-fitted weights from the session-4 proxy (exp_t2h/comb0.py, Huber rows)
import numpy as np, sys
sys.path.insert(0,'/home/user/work/exp_t3'); from decide import sinkhorn_posterior, build_utility
from scipy.optimize import linear_sum_assignment
W={'mice1':(0.28,0.16,0.25,0.27),'mice2':(0.363,0.154,0.403,0.)}; K=32
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=build_utility(G,cache='/home/user/work/exp_t3/U.npy').astype(np.float32); np.fill_diagonal(U,100)
sid=[];IDX=[];WW=[];CR=[];MP=[]
for m in ('mice1','mice2'):
    d=np.load(f'/home/user/work/exp_t2c/t2gpu_{m}.npz'); H=np.load(f'/home/user/work/exp_dec/dl/t2final/H5_{m}.npy',allow_pickle=False)[0].astype(np.float32); ids=np.load(f'/home/user/work/exp_dec/dl/t2final/ids5_{m}.npy',allow_pickle=False)
    b=np.load(f'/home/user/work/exp_t2h/LL_{m}_4_full_b10.npz'); names=[str(s) for s in d['sample_ids']]
    assert [f'test_task2_pic{int(i)}' for i in ids]==names==[f'test_task2_pic{int(i)}' for i in b['ids']] and np.isfinite(H).all() and np.isfinite(b['LL0']).all()
    c=lambda L:L-L.max(1,keepdims=True); a,q,w,y=W[m]; z=np.load(f'/home/user/work/exp_syn/dl3/T2_{m}.npz',allow_pickle=False); assert (z['ids']==ids).all(); N_=z['L'].astype(np.float32); assert np.isfinite(N_).all(); S=a*c(d['LL'])+q*c(b['LL0'])+w*H+y*N_
    P=sinkhorn_posterior(S,T=1.0).astype(np.float32); P/=P.sum(1,keepdims=True); rr,cc=linear_sum_assignment(-(P@U.T).astype(np.float64)); crisp=np.empty(2748,int); crisp[rr]=cc
    v7=np.load(f'/home/user/work/v7/t2_{m}.npz'); am=lambda x:x.argmax(1)
    print(m,'changed vs v7 %.3f'%(crisp!=v7['assign']).mean(),'| maxp %.3f (v7 %.3f)'%(P.max(1).mean(),v7['maxp'].mean()),'| argmax agreement pipe-b10 %.3f dec-b10 %.3f dec-pipe %.3f'%((am(d['LL'])==am(b['LL0'])).mean(),(am(H)==am(b['LL0'])).mean(),(am(H)==am(d['LL'])).mean()),'top32 mass %.3f'%np.sort(P,1)[:,-K:].sum(1).mean())
    np.savez(f't2_{m}.npz',sample_ids=d['sample_ids'],assign=crisp,maxp=P.max(1)); idx=np.argsort(-P,1)[:,:K]
    sid+=names; IDX.append(idx.astype(np.int16)); WW.append(np.take_along_axis(P,idx,1)); CR.append(crisp.astype(np.int16)); MP.append(P.max(1))
np.savez_compressed('jobs_t2.npz',sid=np.array(sid),idx=np.concatenate(IDX),w=np.concatenate(WW).astype(np.float32),crisp=np.concatenate(CR),maxp=np.concatenate(MP).astype(np.float32))
