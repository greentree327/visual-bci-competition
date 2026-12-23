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
    def run(P,E,S_,lab):
        V={s:P[s].T@E[s] for s in S_}; pr=[(s,q) for s in S_ for q in S_ if q<s]; st=lambda pi:sum((V[s]*V[q][pi]).sum() for s,q in pr)/N/len(pr); nu=[st(rng.permutation(N)) for _ in range(200)]; r=st(np.arange(N)); print(m,lab,'similarity %.4f +- %.4f (null %.4f) z %.1f'%(r-np.mean(nu),np.std(nu),np.mean(nu),(r-np.mean(nu))/np.std(nu)),flush=True); return r
    PR={s:np.load(f'PR3_{m}_{s}.npy') for s in(0,3)}; PT={s:np.load(f'PT3_{m}_{s}.npy') for s in range(4)}
    run(PR,{s:Tb[s][:,3] for s in(0,3)},(0,3),'REFERENCE training repeat 4, days 1&4'); run({s:PT[s] for s in(0,3)},{s:E[s] for s in(0,3)},(0,3),'REAL Task 3, days 1&4             '); run(PT,{s:E[s] for s in range(4)},(0,1,2,3),'REAL Task 3, all days')
    I_={s:np.eye(N,dtype=np.float32) for s in(0,3)}; run(I_,{s:Tb[s][:,3] for s in(0,3)},(0,3),'training repeat 4, true identities   '); 
