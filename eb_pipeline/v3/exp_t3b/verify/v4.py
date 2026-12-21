# U-proxy OCF (U.npy, corr .91 with official) over ALL 2748 rows: t3r1 vs t3b_k, hung and mbr_hung; stream's proxy LLs + my fresh ones
import sys,glob,numpy as np
sys.path.insert(0,'/home/user/work/exp_t3'); import torch; torch.set_num_threads(1)
from scipy.optimize import linear_sum_assignment
import decide as DC
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; U=np.load('/home/user/work/exp_t3/U.npy').astype(np.float32); t=np.arange(2748)
sets=[('stream',f'/home/user/work/exp_t3b/proxyLL_r1_{m}_{s}_3.npy',f'/home/user/work/exp_t3b/proxyLL_k_{m}_{s}_3.npy',f'{m} s{s+1} rep3') for m in ('mice1','mice2') for s in (0,3)]
for f in sorted(glob.glob('/home/user/work/exp_t3b/verify/LLk_*.npy')): sets.append(('fresh',f.replace('LLk_','LLr1_'),f,f.split('LLk_')[1][:-4]))
tot={}
for src,fr,fk,nm in sets:
    out=[]
    for L in (np.load(fr),np.load(fk)):
        h=linear_sum_assignment(-L.astype(np.float64))[1]; a=DC.decide(L,G,mode='mbr_hung',T=1.5)['assign']
        out+=[(h==t).mean()*100,U[h,t].mean(),(a==t).mean()*100,U[a,t]]
    d=out[7]-out[3]; row=[out[0],out[1],out[2],out[3].mean(),out[4],out[5],out[6],out[7].mean(),d.mean(),d.std()/np.sqrt(2748)]
    tot.setdefault(src,[]).append(row)
    print(src,nm,'| r1 hung acc %.2f U %.2f, mbr acc %.2f U %.2f | t3b_k hung acc %.2f U %.2f, mbr acc %.2f U %.2f | mbr diff %+.2f +- %.2f'%tuple(row),flush=True)
for k,v in tot.items(): print('MEAN',k,np.round(np.mean(v,0),2))
