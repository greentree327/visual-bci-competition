# slow drift + blocked repeats? directions in which same-character repeats of one session are ANTI-correlated (each repeat in another time block). Split-half over characters.
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
np.set_printoptions(linewidth=200,precision=4,suppress=True); N=2748; rng=np.random.default_rng(0)
for m in MICE:
    X=raw_train(m); U=MICE[m]; d=np.load(f'/home/user/work/exp_gpu/pred_{m}.npz',allow_pickle=False); E=d['b5_cnn2_cf']
    for s in range(4):
        y=np.sqrt(X[s].sum(-1).astype(np.float64)+.375); y=(y-y.mean((0,1)))/y.std((0,1)); P=E[s].reshape(N,-1); P=np.c_[P,np.ones(N)]     # full-window rate, minus the cross-fitted encoder prediction
        B=np.linalg.solve(P.T@P+100*np.eye(P.shape[1]),P.T@y.mean(1)); r=y-(P@B)[:,None]; r-=r.mean((0,1))
        h=rng.permutation(N); A,Te=h[:N//2],h[N//2:]
        def mom(ix,x): q=x[ix]; S=q.sum(1); T=np.einsum('nri,nrj->ij',q,q); return (S.T@S-T)/(len(ix)*12),T/(len(ix)*4)
        Q,C=mom(A,r); C=.95*C+.05*np.diag(np.diag(C)); L=np.linalg.cholesky(np.linalg.inv(C)); w,V=np.linalg.eigh(L.T@Q@L); V=L@V
        Qt,Ct=mom(Te,r); te=np.einsum('ik,ij,jk->k',V,Qt,V)/np.einsum('ik,ij,jk->k',V,Ct,V); se=1/np.sqrt(len(Te)*6)
        print(m,'s',s+1,'train eig (most negative)',w[:5],'| held-out',te[:5],'| top positive held-out',te[-3:],'se %.4f'%se,flush=True)
