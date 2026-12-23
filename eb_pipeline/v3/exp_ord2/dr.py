"""Session clock. (1) drift direction = most negative within-character repeat covariance (shrunk, cross-fitted). (2) mean activity of the Task-3 rows minus mean of the training trials of the same session (same 2,748 characters, so equal if the
Task-3 repeat was drawn at random from the rounds). Null: training repeat k against the other three."""
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
exec(open('tt.py').read().split("for m in MICE:")[0].split("N=2748;")[1].join(["N=2748;",""]))
for m in MICE:
    U=MICE[m]; X=raw_train(m)
    for s in range(4):
        y=np.concatenate([sq(X[s],0,25),sq(X[s],25,50)],-1).astype(np.float64); x,d=raw(f'/home/user/data/official/test/task3/{m}/session{s+1}.npz',U); t=np.concatenate([sq(x,0,25),sq(x,25,50)],-1).astype(np.float64); D=2*U
        r=(y-y.mean(1,keepdims=True)).reshape(-1,D); Sw=r.T@r/(3*N); Sw=.9*Sw+.1*np.diag(np.diag(Sw)); L=np.linalg.cholesky(np.linalg.inv(Sw)); z=(y-y.mean((0,1)))@L; zt=(t-y.mean((0,1)))@L
        h=rng.permutation(N); o=[];V_=[]
        for A,B in((h[:N//2],h[N//2:]),(h[N//2:],h[:N//2])):
            q=z-0; Rr=lambda ix:(lambda S_,T_:(S_.T@S_-T_)/(12*len(ix)))(q[ix].sum(1),np.einsum('nri,nrj->ij',q[ix],q[ix])); w,V=np.linalg.eigh(Rr(A)); v=V[:,0]; V_.append(v); p=q[B]@v; o.append(np.mean([np.corrcoef(p[:,i],p[:,j])[0,1] for i in range(4) for j in range(i)]))
        v=np.linalg.eigh((lambda S_,T_:(S_.T@S_-T_)/(12*N))(z.sum(1),np.einsum('nri,nrj->ij',z,z)))[1][:,0]
        dm=zt.mean(0); chi=(dm**2).sum()/(1/N+1/(4*N)); nul=[((z[:,k].mean(0)-z[:,[j for j in range(4) if j!=k]].mean((0,1)))**2).sum()/(1/N+1/(3*N)) for k in range(4)]
        print(m,'s',s+1,'clock: held-out repeat correlation %.3f %.3f (perfect 5-block clock = -0.25), two halves agree %.2f'%(*o,abs(V_[0]@V_[1])),'| Task-3 mean shift: chi2/df %.2f (training repeats 1-4: %s) | shift along clock %.3f sd, se %.3f'%(chi/D,' '.join('%.2f'%(q/D) for q in nul),dm@v/(z@v).std(),(1/N+1/(4*N))**.5),flush=True)
