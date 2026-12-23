"""Task 3 for v9: per-trial-gaze pipeline on mice1 (exp_gaze/g3.py), pipeline of exp_t3c on mice2, decoder C, and (weight 0 = off) the contrastive network. usage: t3v9.py  (weights from w3.json, written from exp_nc/c3n.py)"""
import numpy as np, sys, json
sys.path.insert(0,'/home/user/work/exp_t3'); from decide import sinkhorn_posterior, build_utility
from scipy.optimize import linear_sum_assignment
W=json.load(open('/home/user/work/v9/w3.json')); K=96; num=lambda s:np.array([int(str(x).split('pic')[-1]) for x in s]); c=lambda L:L-L.max(1,keepdims=True)
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=build_utility(G,cache='/home/user/work/exp_t3/U.npy').astype(np.float32); np.fill_diagonal(U,100)
sid=[];IDX=[];WW=[];CR=[];MP=[]
for m in('mice1','mice2'):
    C=np.load(f'/home/user/work/exp_dec/dl/final/C_final_{m}.npy',allow_pickle=False); n=np.load(f'/home/user/work/exp_nc/dl/N_real_{m}.npz',allow_pickle=False); a,w,y=W[m]
    for s in range(4):
        d=np.load(f'/home/user/work/exp_t3c/t3_{m}_{s+1}.npz'); ids=d['ids']; L=d['LL']
        if m=='mice1': g=np.load(f'/home/user/work/exp_gaze/T3_{m}_{s}_real.npz'); assert (num(g['ids'])==num(ids)).all(); chk=np.mean(g['none'].argmax(1)==L.argmax(1)); L=g['g1s'].astype(np.float32); print(m,s+1,'no-gaze argmax equals v8 pipeline %.4f'%chk)
        assert (num(n[f'T3_{s}_ids'])==num(ids)).all(); N_=n[f'T3_{s}_{W["key"]}'].astype(np.float32); S=a*c(L)+w*c(C[s].astype(np.float32))+y*c(N_); assert np.isfinite(S).all()
        P=sinkhorn_posterior(S,T=1.0).astype(np.float32); P/=P.sum(1,keepdims=True); rr,cc=linear_sum_assignment(-(P@U.T).astype(np.float64)); crisp=np.empty(2748,int); crisp[rr]=cc; v5=np.load(f'/home/user/work/v5/t3_{m}_{s+1}.npz')
        idx=np.argsort(-P,1)[:,:K]; ww=np.take_along_axis(P,idx,1); print(m,s+1,'changed vs v8 %.3f | maxp %.4f (v8 %.4f) | top96 mass %.3f'%((crisp!=v5['assign']).mean(),P.max(1).mean(),v5['maxp'].mean(),ww.sum(1).mean()),flush=True)
        sid+=[f'test_task3_pic{i}' for i in num(ids)]; IDX.append(idx.astype(np.int16)); WW.append(ww); CR.append(crisp.astype(np.int16)); MP.append(P.max(1))
np.savez_compressed('jobs_t3.npz',sid=np.array(sid),idx=np.concatenate(IDX),w=np.concatenate(WW).astype(np.float16),crisp=np.concatenate(CR),maxp=np.concatenate(MP).astype(np.float32))
