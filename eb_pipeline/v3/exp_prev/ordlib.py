import sys,numpy as np,torch; sys.path.insert(0,'/home/user/work/exp_t3b'); from t3b import raw_train,MICE
torch.set_num_threads(1); N=2748; T=torch.tensor
sq=lambda x,a,b:np.sqrt(x[...,a:b].sum(-1).astype(np.float32)+.375)
hist=lambda x,e:np.concatenate([sq(x,e-4,e),sq(x,e-12,e-4),sq(x,e-34,e-12)],-1)
sh=lambda S,a=.05:(1-a)*S+a*np.diag(np.diag(S))
def link(x,U,alpha,len_=8,lam=3e3,cuts=None):
    """white early vectors a, white predictions b, per-trial constants: LLR(i after j)=a_i.b_j+c0_i-|b_j|^2/2"""
    cuts=cuts or [(0,len_)]; t0=50-len_; H=hist(x,t0); f=lambda o:np.concatenate([sq(x,o+a,o+b) for a,b in cuts],-1); Y=f(t0); D=Y.shape[-1]
    H=H-H.mean((0,1)); sd=H.std((0,1))+1e-6; H=(H/sd).reshape(4*N,-1); Y=(Y-Y.mean((0,1))).reshape(4*N,D)
    W=np.linalg.solve(H.T@H+lam*np.eye(H.shape[1]),H.T@Y); hb=hist(x,50); hb=(hb-hb.mean((0,1)))/sd; e=f(0); e=(e-e.mean((0,1))).reshape(-1,D); pr=(hb@W).reshape(-1,D)*alpha
    return gauss(e,pr)
def gauss(e,pr):
    e=e.astype(np.float64); pr=pr.astype(np.float64); D=e.shape[1]; S0=sh(np.cov(e.T)); P=np.cov(pr.T); L0=np.linalg.cholesky(np.linalg.inv(S0)); w,V=np.linalg.eigh(L0.T@P@L0); w=np.clip(w,0,.9); R=L0@V         # in this basis total=I, signal=diag(w)
    keep=w>1e-3; R=R[:,keep]; w=w[keep]; a=e@R; b=pr@R; n=1-w
    c=.5*(a**2).sum(1)-.5*(a**2/n).sum(1)-.5*np.log(n).sum(); f=lambda q:T(q.astype(np.float32)); return f(a/np.sqrt(n)),f(b/np.sqrt(n)),f(c)
def pairE(a,b,c,perm=None,cl=12.):
    E=torch.zeros(N,N); bb=.5*(b**2).sum(1); ix=torch.arange(4*N) if perm is None else perm
    for i in range(0,N,229):
        j=ix[4*i:4*min(i+229,N)]; D=a[j]@b.T+c[j][:,None]-bb; E[i:i+229]=torch.log(.36+.04*torch.exp(D.clamp(max=cl)).view(-1,4,N,4).sum((1,3)))
    return E
def dc(E): E=E.clone(); d=torch.arange(len(E)); E[d,d]=0; E-=E.mean(1,keepdim=True); E-=E.mean(0,keepdim=True); E[d,d]=0; return E
def z(A,B): A,B=dc(A),dc(B); return float((A*B).sum()/(A.norm()*B.norm()))*N
