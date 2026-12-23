"""Task 2 for v9: per-trial-gaze pipeline (exp_gaze/g2.py) + decoder H + contrastive network (exp_nc/nc2.py, 8 nets per mouse); 'early' variant adds the 0-40 ms fingerprint on mice1. Weights: exp_gaze/w2.py (held-out session 4)."""
import numpy as np, sys
sys.path.insert(0,'/home/user/work/exp_t3'); from decide import sinkhorn_posterior, build_utility
from scipy.optimize import linear_sum_assignment
GK={'mice1':'g1.5s','mice2':'g1'}; W={('mice1','v9'):(.4379,.1332,.3654,0),('mice2','v9'):(.4868,.1934,.2443,0),('mice1','early'):(.4393,.1315,.3651,.9119)}; K=96
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=build_utility(G,cache='/home/user/work/exp_t3/U.npy').astype(np.float32); np.fill_diagonal(U,100); c=lambda L:L-L.max(1,keepdims=True); am=lambda x:x.argmax(1)
num=lambda s:np.array([int(str(x).split('pic')[-1]) for x in s])
for var in('v9','early'):
    sid=[];IDX=[];WW=[];CR=[];MP=[]
    for m in('mice1','mice2'):
        w=W.get((m,var),W[(m,'v9')]); g=np.load(f'/home/user/work/exp_gaze/P_{m}_4.npz'); n=np.load(f'/home/user/work/exp_nc/dl/N_real_{m}.npz',allow_pickle=False); f=np.load(f'/home/user/work/exp_prev/fp5_{m}.npz'); H=np.load(f'/home/user/work/exp_dec/dl/t2final/H5_{m}.npy',allow_pickle=False)[0].astype(np.float32); ids=np.load(f'/home/user/work/exp_dec/dl/t2final/ids5_{m}.npy',allow_pickle=False)
        assert all((num(q)==num(ids)).all() for q in(g['ids'],n['T2_ids'],f['ids'])) and int(n['n'])>=6
        P_,N_=c(g[GK[m]].astype(np.float32)),c(n['T2_gaze'].astype(np.float32)); S=w[0]*P_+w[1]*c(H)+w[2]*N_+w[3]*f['T2_6'].astype(np.float32); assert np.isfinite(S).all()
        P=sinkhorn_posterior(S,T=1.0).astype(np.float32); P/=P.sum(1,keepdims=True); rr,cc=linear_sum_assignment(-(P@U.T).astype(np.float64)); crisp=np.empty(2748,int); crisp[rr]=cc
        v8=np.load(f'/home/user/work/v8/t2_{m}.npz'); names=[f'test_task2_pic{i}' for i in num(ids)]; assert names==[str(s) for s in v8['sample_ids']]
        print(var,m,'nets',int(n['n']),'changed vs v8 %.3f | maxp %.3f (v8 %.3f) | argmax agreement pipe-dec %.3f pipe-net %.3f dec-net %.3f | top96 mass %.3f'%((crisp!=v8['assign']).mean(),P.max(1).mean(),v8['maxp'].mean(),(am(P_)==am(H)).mean(),(am(P_)==am(N_)).mean(),(am(H)==am(N_)).mean(),np.sort(P,1)[:,-K:].sum(1).mean()),flush=True)
        np.savez(f't2_{var}_{m}.npz',sample_ids=np.array(names),assign=crisp,maxp=P.max(1)); idx=np.argsort(-P,1)[:,:K]; sid+=names; IDX.append(idx.astype(np.int16)); WW.append(np.take_along_axis(P,idx,1)); CR.append(crisp.astype(np.int16)); MP.append(P.max(1))
    np.savez_compressed(f'jobs_t2_{var}.npz',sid=np.array(sid),idx=np.concatenate(IDX),w=np.concatenate(WW).astype(np.float16),crisp=np.concatenate(CR),maxp=np.concatenate(MP).astype(np.float32))
