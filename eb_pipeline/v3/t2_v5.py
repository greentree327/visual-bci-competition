# Task 2 for v5: pipeline LL (exp_t2c/t2gpu) + decoder ensemble score H5[0] (label-free position fit), weights from the session-4 proxy, MBR one-to-one decision; also writes the render job list.
import numpy as np, sys
sys.path.insert(0,'/home/user/work/exp_t3'); from decide import sinkhorn_posterior, build_utility
from scipy.optimize import linear_sum_assignment
W={'mice1':(0.39,0.43),'mice2':(0.46,0.46)}; K=32
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=build_utility(G,cache='/home/user/work/exp_t3/U.npy').astype(np.float32); np.fill_diagonal(U,100)
sid=[];IDX=[];WW=[];CR=[];MP=[]
for m in ('mice1','mice2'):
    d=np.load(f'/home/user/work/exp_t2c/t2gpu_{m}.npz'); H=np.load(f'/home/user/work/exp_dec/dl/t2final/H5_{m}.npy',allow_pickle=False)[0].astype(np.float32); ids=np.load(f'/home/user/work/exp_dec/dl/t2final/ids5_{m}.npy',allow_pickle=False)
    assert [f'test_task2_pic{int(i)}' for i in ids]==[str(s) for s in d['sample_ids']] and np.isfinite(H).all()
    a,w=W[m]; LL=d['LL']-d['LL'].max(1,keepdims=True); S=a*LL+w*H
    P=sinkhorn_posterior(S,T=1.0).astype(np.float32); P/=P.sum(1,keepdims=True); EU=P@U.T; rr,cc=linear_sum_assignment(-EU.astype(np.float64)); crisp=np.empty(2748,int); crisp[rr]=cc
    P0=sinkhorn_posterior(d['LL'],T=float(d['temperature']))
    print(m,'pipeline T',float(d['temperature']),'decision',d['decision'],'| changed vs v4 %.3f'%(crisp!=d['assign']).mean(),'| maxp mean %.3f (v4 %.3f)'%(P.max(1).mean(),P0.max(1).mean()),'| dec argmax==new %.3f, ==v4 %.3f'%((H.argmax(1)==crisp).mean(),(H.argmax(1)==d['assign']).mean()),'| maxp<0.4: %d'%(P.max(1)<.4).sum(),flush=True)
    np.savez(f't2_{m}.npz',sample_ids=d['sample_ids'],assign=crisp,maxp=P.max(1))
    idx=np.argsort(-P,1)[:,:K]; sid+=[str(s) for s in d['sample_ids']]; IDX.append(idx.astype(np.int16)); WW.append(np.take_along_axis(P,idx,1)); CR.append(crisp.astype(np.int16)); MP.append(P.max(1))
np.savez_compressed('/home/user/work/render_job/jobs_t2.npz',sid=np.array(sid),idx=np.concatenate(IDX),w=np.concatenate(WW).astype(np.float32),crisp=np.concatenate(CR),maxp=np.concatenate(MP).astype(np.float32))
