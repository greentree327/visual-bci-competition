"""Is the single Task-3 trial of a character preceded by the SAME character on every day? Early vectors (0-30 ms, white) of Task-3 rows, paired across days/through their posterior identity; null = scrambled characters."""
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
N=2748; rng=np.random.default_rng(0); sq=lambda x,a,b:np.sqrt(x[...,a:b].sum(-1).astype(np.float32)+.375); R=7500; NB=50
def raw(f,U):
    d=np.load(f,allow_pickle=False); n=len(d['trial_ptr'])-1; tr=np.repeat(np.arange(n),np.diff(d['trial_ptr'])); b=np.minimum(d['spike_samples'].astype(int)*NB//R,NB-1); x=np.zeros((n,U,NB),np.uint8); np.add.at(x,(tr,d['unit_index'].astype(int),b),1); return x,d
for m in MICE:
    U=MICE[m]; Xt=raw_train(m); early=lambda x:np.concatenate([sq(x,0,3),sq(x,3,6)],-1); E=[];Tb=[]
    for s in range(4):
        y=early(Xt[s]); mu=y.mean((0,1)); r=(y-y.mean(1,keepdims=True)).reshape(-1,2*U); S=np.cov(r.T)*4/3; S=.95*S+.05*np.diag(np.diag(S)); L=np.linalg.cholesky(np.linalg.inv(S)); x,d=raw(f'/home/user/data/official/test/task3/{m}/session{s+1}.npz',U)
        e=early(x); E.append((e-e.mean(0))@L); Tb.append((y-mu)@L)
    P=[np.load(f'PT3_{m}_{s}.npy') for s in range(4)]
    for th in(0,.1,.3,.6):
        Q=[np.where(p>th,p,0) if th else p for p in P]; V=[q.T@e for q,e in zip(Q,E)]; w=[q.sum(0) for q in Q]
        def st(pi): a=sum(((V[s]*V[q][pi]).sum(1)).sum() for s in range(4) for q in range(s)); b=sum((w[s]*w[q][pi]).sum() for s in range(4) for q in range(s)); return a/b
        nu=[st(rng.permutation(N)) for _ in range(200)]; r=st(np.arange(N))
        def tb(pi): return sum((V[s]*Tb[q].mean(1)[pi]).sum() for s in range(4) for q in range(4) if q!=s)/(3*sum(x.sum() for x in w))
        nb=[tb(rng.permutation(N)) for _ in range(200)]; rb=tb(np.arange(N))
        print(m,f'posterior > {th}: Task-3 vs Task-3 other day, early similarity {r:.3f} null {np.mean(nu):.3f} +- {np.std(nu):.3f} z {(r-np.mean(nu))/np.std(nu):.1f} (training pairs, any round: about 0.39/0.20) | Task-3 vs training trials of other days {rb:.3f} null sd {np.std(nb):.3f} z {(rb-np.mean(nb))/np.std(nb):.1f} | rows used {sum((q>0).any(1).sum() for q in Q) if th else 4*N}',flush=True)
