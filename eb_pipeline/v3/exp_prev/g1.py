# how many nats does the last part of a trial carry about the next 40 ms? surrogate inside trials: history up to 210 ms -> 210-250 ms. Held-out trials (other characters).
import sys,numpy as np; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
N=2748; m=sys.argv[1]; U=MICE[m]; X=raw_train(m); rng=np.random.default_rng(0)
sq=lambda x,a,b:np.sqrt(x[...,a:b].sum(-1).astype(np.float32)+.375)
for s in (1,3):
    x=X[s]; h=rng.permutation(N); A,B=h[:N//2],h[N//2:]
    def run(H,Y,lab):
        H=np.concatenate(H,-1); H=H-H.mean((0,1)); H/=H.std((0,1))+1e-6; Y=Y-Y.mean((0,1)); d=H.shape[-1]
        a,y=H[A].reshape(-1,d),Y[A].reshape(-1,U); best=None
        G=a.T@a; C=a.T@y
        for lam in(1e3,1e4):
            W=np.linalg.solve(G+lam*np.eye(d),C); r=y-a@W; at,yt=H[B].reshape(-1,d),Y[B].reshape(-1,U); rt=yt-at@W; sh=lambda S:.95*S+.05*np.diag(np.diag(S)); S0,S1=sh(y.T@y/len(y)),sh(r.T@r/len(r))
            q=lambda v,S:np.einsum('ij,jk,ik->i',v,np.linalg.inv(S),v)+np.linalg.slogdet(S)[1]
            true=.5*(q(yt,S0)-q(rt,S1)); p=rng.permutation(len(yt)); fal=.5*(q(yt,S0)-q(yt-at[p]@W,S1))
            # rank of the true predecessor among 2000 wrong ones
            iS=np.linalg.inv(S1); L=np.linalg.cholesky(iS); a1=yt[:2000]@L; b1=(at[:2000]@W)@L; D=-.5*((a1**2).sum(1)[:,None]-2*a1@b1.T+(b1**2).sum(1)); rk=(D>np.diag(D)[:,None]).sum(1)
            v=(true.mean(),fal.mean(),(rk==0).mean(),np.median(rk)); best=v if best is None or v[0]>best[0] else best
        print(m,'s',s+1,lab,'LLR true %.2f nats, wrong %.2f | top-1 of 2000 %.3f median rank %.0f'%best,flush=True)
    H=[sq(x,38,42),sq(x,30,38),sq(x,8,30)]; run(H,sq(x,42,50),'0 gap: history 40-210 -> 210-250')
    run([sq(x,38,42)],sq(x,42,50),'last 20 ms only')
    mu=[np.repeat(k.mean(1,keepdims=True),4,1) for k in H]; run(mu,sq(x,42,50),'character mean only (incl own trial)')
    run([a-b for a,b in zip(H,mu)],sq(x,42,50),'residual only')
