# verifier: official scorer on fresh rows. usage: v5_ocf.py NR seed fileA.npy [fileB.npy]  (truth = diagonal). paired diff A-B if two files
import sys,numpy as np,torch
torch.set_num_threads(1)
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,'/home/user/work/exp_t3'); import decide as DC
sys.path.insert(0,'/home/user/visual-bci-competition/baseline'); from src.ocf.ocf_native import score_image
NR=int(sys.argv[1]); R=np.random.default_rng(int(sys.argv[2])).permutation(2748)[:NR]; t=np.arange(2748)
Gi=np.load('/home/user/data/official/train/pictures.npz')['images']; G=Gi>=128; Gf=G.astype(np.float32); res={}
for fn in sys.argv[3:]:
    L=np.load(fn).astype(np.float64); P=DC.sinkhorn_posterior(L,1.5)
    A={'hung':linear_sum_assignment(-L)[1],'argmax1.5':P.argmax(1),'mbr_hung1.5':DC.decide(L.astype(np.float32),G,mode='mbr_hung',T=1.5)['assign']}
    for k,a in A.items():
        o=np.array([score_image(Gf[a[r]],Gf[r]) for r in R]); res[fn,k]=o; acc=(a==t).mean(); w=o[a[R]!=R]
        print(fn.split('/')[-1][:60],f'{k:12s} acc_all {acc:.4f} official({NR}) {o.mean():.2f}+-{o.std()/np.sqrt(NR):.2f} wrong-row mean {w.mean():.2f} est {100*acc+(1-acc)*w.mean():.2f} | true-post mean {P[t,t].mean():.4f}',flush=True)
if len(sys.argv)>4:
    a,b=sys.argv[3],sys.argv[4]
    for k in ('hung','argmax1.5','mbr_hung1.5'): d=res[a,k]-res[b,k]; print('paired A-B',k,'%+.2f +- %.2f'%(d.mean(),d.std()/np.sqrt(NR)),flush=True)
