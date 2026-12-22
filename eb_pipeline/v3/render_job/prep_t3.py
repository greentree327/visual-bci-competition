# Build the Task-3 render job list: per row top-32 posterior glyphs + weights and the crisp (mbr_hung) glyph, exactly as exp_img/render.py computes them.
import numpy as np, sys
sys.path.insert(0,'/home/user/work/exp_t3'); from decide import sinkhorn_posterior, build_utility
from scipy.optimize import linear_sum_assignment
W={'mice1':(0.35,0.50),'mice2':(0.49,0.47)}; K=32
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128
U=build_utility(G,cache='/home/user/work/exp_t3/U.npy').astype(np.float32); np.fill_diagonal(U,100)
sid=[];IDX=[];WW=[];CR=[];MP=[]
for m in ('mice1','mice2'):
    C=np.load(f'/home/user/work/exp_dec/dl/final/C_final_{m}.npy',allow_pickle=False); a,w=W[m]
    for s in range(1,5):
        d=np.load(f'/home/user/work/exp_t3c/t3_{m}_{s}.npz'); S=a*d['LL']+w*C[s-1].astype(np.float32)
        P=sinkhorn_posterior(S,T=1.0).astype(np.float32); P/=P.sum(1,keepdims=True)
        EU=P@U.T; rr,cc=linear_sum_assignment(-EU.astype(np.float64)); crisp=np.empty(2748,int); crisp[rr]=cc
        idx=np.argsort(-P,1)[:,:K]; ww=np.take_along_axis(P,idx,1)
        sid+= [f'test_task3_pic{int(x)}' for x in d['ids']]; IDX.append(idx.astype(np.int16)); WW.append(ww.astype(np.float32)); CR.append(crisp.astype(np.int16)); MP.append(P.max(1))
        v5=np.load(f'/home/user/work/v5/t3_{m}_{s}.npz')['assign']; print(m,s,'crisp==v5a %.3f'%(crisp==v5).mean(),'maxp<0.4: %d'%(P.max(1)<.4).sum(),flush=True)
np.savez_compressed('jobs_t3.npz',sid=np.array(sid),idx=np.concatenate(IDX),w=np.concatenate(WW),crisp=np.concatenate(CR),maxp=np.concatenate(MP).astype(np.float32))
