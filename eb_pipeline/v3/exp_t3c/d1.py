# d1: decision rules on saved proxy LLs (truth = diagonal). U-proxy OCF on all rows; official scorer on NR rows (if NR>0).
# usage: d1.py NR T1,T2,.. file.npy [file.npy ...]
import sys,os,time,numpy as np,torch
torch.set_num_threads(1)
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
from scipy.optimize import linear_sum_assignment
NR=int(sys.argv[1]); Ts=[float(t) for t in sys.argv[2].split(',')]; files=sys.argv[3:]
G=np.load('/home/user/data/official/train/pictures.npz')['images']>=128; Gf=G.astype(np.float32); U=np.load('/home/user/work/exp_t3/U.npy').astype(np.float32); t=np.arange(2748)
if NR:
    sys.path.insert(0,'/home/user/visual-bci-competition/baseline'); from src.ocf.ocf_native import score_image
R=np.random.default_rng(7).permutation(2748)[:NR]; cache={}
def off(a):
    out=[]
    for r in R:
        k=(int(a[r]),int(r))
        if k not in cache: cache[k]=score_image(Gf[k[0]],Gf[k[1]])
        out.append(cache[k])
    return np.array(out)
for fn in files:
    LL=np.load(fn).astype(np.float64); res={}
    res['hung']=linear_sum_assignment(-LL)[1]
    for T in Ts:
        P=DC.sinkhorn_posterior(LL,T); EU=P.astype(np.float32)@U.T
        res[f'argmax T{T}']=P.argmax(1); res[f'mbr T{T}']=EU.argmax(1); res[f'mbr_hung T{T}']=linear_sum_assignment(-EU.astype(np.float64))[1]
        print(os.path.basename(fn),f'T{T}: mean true posterior {P[t,t].mean():.4f} mean maxp {P.max(1).mean():.4f} acc(argmax) {(P.argmax(1)==t).mean():.4f} rowNLL {-np.log(P[t,t]+1e-300).mean():.3f}',flush=True)
    base=None; sav={}
    for nm,a in res.items():
        u=U[a,t]; s=f'{os.path.basename(fn)} {nm:16s} acc {(a==t).mean():.4f} Uproxy {u.mean():.2f} distinct {len(set(a.tolist()))}'
        if NR:
            o=off(a); sav[nm]=o; base=o if base is None else base; d=o-base; s+=f' | official({NR}) {o.mean():.2f} se {o.std()/np.sqrt(NR):.2f} vs hung {d.mean():+.2f}+-{d.std()/np.sqrt(NR):.2f}'
        print(s,flush=True)
    if NR: np.savez('/home/user/work/exp_t3c/tmp/d1_'+os.path.basename(fn)[:-4]+'.npz',rows=R,**{k.replace(' ','_'):v for k,v in sav.items()})
