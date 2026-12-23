"""Same-round test, cleaned: early vectors (0-30 ms) minus everything linearly predictable from the row's own 30-250 ms activity (fitted on all training trials); similarity measured in the metric C = training cross-day covariance
(= directions the neighbour effect uses). Expected value computed from the training reference: w * 5<C,C> if Task 3 is one round reused daily, w * <C,C> if rounds are mixed. Null = 100 scrambles AND training-repeat controls."""
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
exec(open('tt.py').read().split("for m in MICE:")[0].split("N=2748;")[1].join(["N=2748;",""])); PRS=[(s,q) for s in range(4) for q in range(s)]; tot=[]
for m in MICE:
    U=MICE[m]; X=raw_train(m); D=2*U; ea=lambda x:np.concatenate([sq(x,0,3),sq(x,3,6)],-1); la=lambda x:np.concatenate([sq(x,a,b) for a,b in((6,8),(8,12),(12,16),(16,20),(20,26),(26,34),(34,42),(42,50))]+[np.log(x.reshape(*x.shape[:-2],-1).sum(-1,dtype=np.float32)+1)[...,None],sq(x,6,50)**2],-1); TR=[];TE=[]
    for s in range(4):
        e=ea(X[s]).reshape(-1,D).astype(np.float64); l=la(X[s]).reshape(4*N,-1).astype(np.float64); me,ml,sl=e.mean(0),l.mean(0),l.std(0)+1e-6; l=(l-ml)/sl; e=e-me; W=np.linalg.solve(l.T@l+1500*np.eye(l.shape[1]),l.T@e); r=e-l@W; S=np.cov(r.T); S=.95*S+.05*np.diag(np.diag(S)); L=np.linalg.cholesky(np.linalg.inv(S)); TR.append((r@L).reshape(N,4,D))
        x,d=raw(f'/home/user/data/official/test/task3/{m}/session{s+1}.npz',U); et=ea(x).astype(np.float64); lt=(la(x).astype(np.float64)-ml)/sl; rt=et-et.mean(0)-(lt-lt.mean(0))@W; TE.append(rt@L)
    def C(ix): b=[t[ix].mean(1) for t in TR]; return sum(b[s].T@b[q]+b[q].T@b[s] for s,q in PRS)/(12*len(ix))
    hs=[(lambda h:(h[:N//2],h[N//2:]))(rng.permutation(N)) for _ in range(6)]; CC=np.mean([(C(a)*C(b)).sum() for a,b in hs]); M=C(np.arange(N)); PR={s:np.load(f'PR3_{m}_{s}.npy') for s in(0,3)}; PT=[np.load(f'PT3_{m}_{s}.npy') for s in range(4)]; w=(PR[0]*PR[3]).sum(1).mean()-1/N; print(m,'cleaned: trace(C) %.3f <C,C> %.5f, overlap w %.4f'%(np.trace(M),CC,w))
    def st(P,E,prs): V={s:P[s].T@E[s] for s in P}; f=lambda pi:np.mean([((V[s]@M)*V[q][pi]).sum()/N for s,q in prs]); r=f(np.arange(N)); nu=np.array([f(rng.permutation(N)) for _ in range(100)]); return r-nu.mean(),nu.std()
    ctl=[st(PR,{0:TR[0][:,a]-TR[0][:,a].mean(0),3:TR[3][:,b]-TR[3][:,b].mean(0)},[(3,0)])[0] for a in range(4) for b in range(4)]; r,sd=st(dict(enumerate(PT)),TE,PRS)
    print(m,'REAL all days %.6f (scramble sd %.6f) | expected: one shared round %.6f, mixed rounds %.6f | training controls (one day pair) mean %.6f sd %.6f'%(r,sd,5*w*CC,w*CC,np.mean(ctl),np.std(ctl)),flush=True); [print('   day pair',s+1,q+1,'%.6f'%st({s:PT[s],q:PT[q]},{s:TE[s],q:TE[q]},[(s,q)])[0]) for s,q in PRS]
