"""STREAM T3C library. Builds on exp_t3b (lib.py, t3b.py, own.py).
Regressor families for a view v (all in the z-space of the view, shape (4 sessions, N chars, D=U*nbv, K)):
  krr_cf  : own Gabor-KRR, 4 penalties, cross-fitted over chars (cv_cache folds), fitted on the repeats in keep
  krr_in  : same two-stage KRR fitted IN-SAMPLE on all chars (kernel smoother of the kept-repeat means), several penalties
  cnn heads (cross-fitted or in-sample) mapped to the view through the 9 heads (w4+b5) of the same unit
  ybar    : kept-repeat trial means of each session
"""
import sys
sys.path.insert(0,'/home/user/work/exp_t3b')
from t3b import *          # lib (FOLDS, view_Z, templates, base_ll, met...), own
torch.set_num_threads(1)
C3='/home/user/work/exp_t3c/'
_k={}
def full_kernel():
    if 'ev' not in _k:
        OWN.get_cv(); F=OWN._cv['F']; A=torch.tensor((F-F.mean(0))/(F.std(0)+1e-6),dtype=torch.float64); K=A@A.T
        _k['ev'],_k['V']=torch.linalg.eigh(K)
    return _k['ev'],_k['V']
def krr_in(Zv,keep,lams):
    """in-sample two-stage KRR (RP.enc_two_stage, train-side prediction). Zv (4,N,R,D). -> (4,N,D,len(lams)) float32"""
    ev,V=full_kernel(); ev=ev[:,None]; ys=[T64(Zv[k][:,keep[k]].mean(1)) for k in range(4)]; ntot=sum(len(k) for k in keep)
    pooled=T64(sum(Zv[k][:,keep[k]].sum(1) for k in range(4))/ntot); D=pooled.shape[1]; out=np.zeros((4,2748,D,len(lams)),np.float32)
    mp=pooled.mean(0); Qp=V.T@(pooled-mp); ms=[y.mean(0) for y in ys]; Qs=[V.T@(y-m_) for y,m_ in zip(ys,ms)]
    for i,(l0,l1) in enumerate(lams):
        G=(ev/(ev+l0))*Qp
        for k in range(4):
            a=(G*Qs[k]).sum(0)/(G**2).sum(0); R=Qs[k]-a*G
            out[k][:,:,i]=(ms[k]+V@(a*G+(ev/(ev+l1))*R)).numpy()
    return out
def unit_heads(P4,P5,U,nbv):
    """cnn heads w4 (4,N,U*4), b5 (4,N,U*5) -> (4,N,U*nbv,9): the 9 head outputs of the unit repeated over the view's bins"""
    H=np.concatenate([P4.reshape(4,2748,U,4),P5.reshape(4,2748,U,5)],-1)
    return np.repeat(H[:,:,:,None,:],nbv,3).reshape(4,2748,U*nbv,9)
def native(P4,P5,v):
    return {'w4':P4,'b5':P5}[v][...,None]
def shr_cov(R,g=0.5,ridge=0.1):
    S=R.T@R/len(R); dS=torch.diag(torch.diag(S)); return (1-g)*S+g*dS+ridge*dS
def ridge_fit(X,Y,lam,w0=None):
    """X (n,D,K) regressors per dim (incl. no intercept; centred inside), Y (n,D). per-dim ridge towards w0 (K,) global weights.
    returns W (D,K), b (D,)"""
    mx=X.mean(0); my=Y.mean(0); Xc=X-mx; Yc=Y-my
    K=X.shape[2]
    if w0 is None: w0=torch.zeros(K,dtype=X.dtype)
    r=Yc-Xc@w0
    G=torch.einsum('ndk,ndl->dkl',Xc,Xc)+lam*torch.eye(K,dtype=X.dtype)[None]; rhs=torch.einsum('ndk,nd->dk',Xc,r)
    W=w0[None]+torch.linalg.solve(G,rhs[...,None])[...,0]
    return W,my-(mx*W).sum(1)
def global_fit(X,Y,lam=1.0):
    """one weight vector shared by all dims (regressors and targets in z units)"""
    Xc=X-X.mean(0); Yc=Y-Y.mean(0); K=X.shape[2]
    G=torch.einsum('ndk,ndl->kl',Xc,Xc)+lam*torch.eye(K,dtype=X.dtype); return torch.linalg.solve(G,torch.einsum('ndk,nd->k',Xc,Yc))
def dsr_ll(X,y,x=None,lam=300.,glob=True,folds=FOLDS,g=0.5,ridge=0.1,ret=False):
    """Direct single-trial regression re-stack (honest proxy form).
    X (N,D,K) regressors for the block's session (must be blind to y), y (N,D) held-out single trials (targets AND test rows).
    For each char fold f: weights from chars not in f, templates for ALL candidates with those weights, predictive covariance from the
    training-fold residuals; rows of fold f scored against all candidates.  -> LL (N,N)"""
    X=T64(X); y=T64(y); N=len(y); LL=torch.zeros(N,N,dtype=torch.float64); Ws=[]
    for f in range(5):
        tr=torch.as_tensor(folds!=f); te=~tr
        w0=global_fit(X[tr],y[tr]) if glob else None
        W,b=ridge_fit(X[tr],y[tr],lam,w0); T=(X*W[None]).sum(2)+b
        Sn=shr_cov(y[tr]-T[tr],g,ridge); LL[te]=gauss_ll(y[te],T,Sn); Ws.append(W)
    return (LL,Ws) if ret else LL
def templates_ms(trials,s,E,nb,shr=0.0,floor=0.0):
    """Full multi-session per-unit EB: joint signal covariance of the encoder residual over the 4 sessions x nb bins of one unit
    (pair-specific cross-session covariances = position-aware weights), unbiased moment estimates, PSD-projected.
    shr: shrink the pair-specific cross-session blocks towards their mean over pairs (0 = fully pair-specific, 1 = t3b-like shared A)."""
    tw=[T64(t) for t in trials]; es=[T64(e) for e in E]; D=tw[0].shape[2]; U=D//nb; N=tw[0].shape[0]; S=len(tw)
    ns=[t.shape[1] for t in tw]; Ss=ncov([tw[s]]); So=ncov([t for k,t in enumerate(tw) if k!=s])
    rw=[(t-es[k][:,None]).reshape(N,-1,U,nb) for k,t in enumerate(tw)]
    yb=torch.stack([r.mean(1) for r in rw],2)                            # N,U,S,nb
    Sig=torch.einsum('nukb,nulc->ukblc',yb,yb)/N                         # U,S,nb,S,nb  (diagonal blocks biased by noise -> replace)
    Nz=torch.zeros(U,S,nb,S,nb,dtype=torch.float64)
    for k in range(S):
        n=ns[k]; sm=rw[k].sum(1); ss=torch.einsum('nub,nuc->ubc',sm,sm); zz=torch.einsum('nrub,nruc->ubc',rw[k],rw[k])
        Sig[:,k,:,k,:]=(ss-zz)/(n*(n-1))/N
        c=rw[k]-rw[k].mean(1,keepdim=True); Nz[:,k,:,k,:]=torch.einsum('nrub,nruc->ubc',c,c)/(N*(n-1))/n
    if shr>0:
        off=[(k,l) for k in range(S) for l in range(S) if k!=l]; mo=sum(Sig[:,k,:,l,:] for k,l in off)/len(off); mo=(mo+mo.transpose(1,2))/2
        for k,l in off: Sig[:,k,:,l,:]=(1-shr)*Sig[:,k,:,l,:]+shr*mo
    Sg=Sig.reshape(U,S*nb,S*nb); Sg=(Sg+Sg.transpose(1,2))/2; ev,V=torch.linalg.eigh(Sg); Sg=(V*ev.clamp_min(floor)[:,None,:])@V.transpose(1,2)
    Kt=Sg+Nz.reshape(U,S*nb,S*nb)+1e-9*torch.eye(S*nb,dtype=torch.float64)
    Cs=Sg.reshape(U,S,nb,S*nb)[:,s]                                      # U,nb,S*nb
    Gm=torch.linalg.solve(Kt,Cs.transpose(1,2)).transpose(1,2)           # U,nb,S*nb
    T=es[s].reshape(N,U,nb)+torch.einsum('nuj,ubj->nub',yb.reshape(N,U,S*nb),Gm)
    Vu=Sg.reshape(U,S,nb,S,nb)[:,s,:,s,:]-Gm@Cs.transpose(1,2)
    Vp=torch.zeros(D,D,dtype=torch.float64)
    for u in range(U): Vp[u*nb:(u+1)*nb,u*nb:(u+1)*nb]=Vu[u]
    return dict(T=T.reshape(N,D),Vp=(Vp+Vp.T)/2,Ss=Ss,So=So,e=es[s],Sig=Sg)
def templates_h(trials,s,E,nb,rho=0.0,kap=0.0,sA=1.0,sD=1.0,AB=None):
    """t3b.templates with hierarchical shrinkage of the per-unit signal covariances: A_u -> (1-rho) A_u + rho a_u Abar (Abar = mean
    over units, a_u = unit scale tr(A_u)/tr(Abar) shrunk towards 1 by kap); same for D_u = B_u - A_u."""
    tw=[T64(t) for t in trials]; es=[T64(e) for e in E]; D=tw[0].shape[2]; U=D//nb
    ns=[t.shape[1] for t in tw]; n1=ns[s]; n2=sum(ns)-n1
    Ss=ncov([tw[s]]); So=ncov([t for k,t in enumerate(tw) if k!=s])
    rw=[t-es[k][:,None] for k,t in enumerate(tw)]
    A,B=crosscov(rw) if AB is None else AB; e=es[s]
    y1=rw[s].mean(1); y2=sum(t.sum(1) for k,t in enumerate(rw) if k!=s)/n2
    Au=torch.stack([A[u*nb:(u+1)*nb,u*nb:(u+1)*nb] for u in range(U)]); Bu=torch.stack([B[u*nb:(u+1)*nb,u*nb:(u+1)*nb] for u in range(U)])
    def shrink(M):
        M=(M+M.transpose(1,2))/2; Mb=M.mean(0); a=torch.einsum('ubb->u',M)/torch.trace(Mb); a=((1-kap)*a+kap).clamp_min(0)
        M=(1-rho)*M+rho*a[:,None,None]*Mb[None]; ev,V=torch.linalg.eigh(M); return (V*ev.clamp_min(0)[:,None,:])@V.transpose(1,2)
    Au_=shrink(Au)*sA; Du_=shrink(Bu-Au)*sD
    T=e.clone(); Vp=torch.zeros(D,D,dtype=torch.float64); f2=sum(n*n for k,n in enumerate(ns) if k!=s)/n2**2
    for u in range(U):
        ix=slice(u*nb,(u+1)*nb); a_=Au_[u]; d_=Du_[u]; b_=a_+d_
        K=torch.cat([torch.cat([b_+Ss[ix,ix]/n1,a_],1),torch.cat([a_,a_+So[ix,ix]/n2+d_*f2],1)],0)+1e-9*torch.eye(2*nb,dtype=torch.float64)
        C=torch.cat([b_,a_],1); Gm=torch.linalg.solve(K,C.T).T
        T[:,ix]+=torch.cat([y1[:,ix],y2[:,ix]],1)@Gm.T; Vp[ix,ix]=b_-Gm@C.T
    return dict(T=T,Vp=(Vp+Vp.T)/2,Ss=Ss,So=So,e=e,A=A,B=B)
def krr_cf(m,v,keep,tag):
    """cached (in exp_t3c/tmp) cross-fitted own KRR at the 4 penalties K4"""
    fn=C3+f'tmp/krrcf_{tag}_{m}_{v}.npy'
    if os.path.exists(fn): return np.load(fn)
    K=OWN.own_krr(view_Z(m,v)[0],keep,K4); os.makedirs(C3+'tmp',exist_ok=True); np.save(fn,K); return K
def load_raw(tag,fold,seed=0,dir_=None,key='all'):
    """raw CNN predictions -> dict m -> (w4 (4,N,U*4), b5 (4,N,U*5)). fold -1: in-sample 'all_' ; fold 'cf': assemble the 5 folds"""
    dir_=dir_ or C3+'raw/'; out={}
    if fold=='cf':
        ds=[np.load(dir_+f'{tag}_f{f}_s{seed}.npz') for f in range(5)]
        for m in MICE:
            o=[]
            for h in ('w4','b5'):
                P=np.zeros((4,2748,MICE[m]*NB[h]),np.float32)
                for d in ds: P[:,d['te']]=d[f'te_{m}_{h}']
                o.append(P)
            out[m]=tuple(o)
    else:
        d=np.load(dir_+f'{tag}_f{fold}_s{seed}.npz')
        for m in MICE: out[m]=(d[f'{key}_{m}_w4'],d[f'{key}_{m}_b5'])
    return out
def heads_to_view(P45,m,v,Zd,keep,lam_map=30.):
    """9 heads of the unit -> one regressor in view v by a cross-fitted per-dim ridge on the kept-repeat means. -> (4,N,D,1)"""
    U=MICE[m]; nbv=len(VIEWS[v][0])-1; H=np.concatenate([P45[0].reshape(4,2748,U,4),P45[1].reshape(4,2748,U,5)],-1)
    return restack(H,Zd.reshape(4,2748,Zd.shape[2],-1),nbv,keep,lam=lam_map)[...,None]
def templates_pair(trials,s,E,nb,rho=1.0,kap=0.25,sD=0.5,pair=True,cpow=1.0,verbose=False):
    """templates_h generalised to pair-specific cross-session sharing: signal covariance of the encoder residual of unit u between sessions
    k!=l is c_kl * A_u (c_kl = scalar per session pair, pooled over all units/bins, mean 1), within a session A_u + D_u.
    Position-aware cross-session evidence: sessions whose glyph position is close share more residual."""
    tw=[T64(t) for t in trials]; es=[T64(e) for e in E]; D=tw[0].shape[2]; U=D//nb; N=tw[0].shape[0]; S=len(tw)
    ns=[t.shape[1] for t in tw]; Ss=ncov([tw[s]]); So=ncov([t for k,t in enumerate(tw) if k!=s])
    rw=[t-es[k][:,None] for k,t in enumerate(tw)]; A,B=crosscov(rw)
    blk=lambda M: torch.stack([M[u*nb:(u+1)*nb,u*nb:(u+1)*nb] for u in range(U)])
    def shrink(M):
        M=(M+M.transpose(1,2))/2; Mb=M.mean(0); a=torch.einsum('ubb->u',M)/torch.trace(Mb); a=((1-kap)*a+kap).clamp_min(0)
        M=(1-rho)*M+rho*a[:,None,None]*Mb[None]; ev,V=torch.linalg.eigh(M); return (V*ev.clamp_min(0)[:,None,:])@V.transpose(1,2)
    Au=shrink(blk(A)); Du=shrink(blk(B)-blk(A))*sD
    ym=[r.mean(1) for r in rw]; c=torch.ones(S,S,dtype=torch.float64)
    if pair:
        for k in range(S):
            for l in range(k+1,S): c[k,l]=c[l,k]=(ym[k]*ym[l]).sum()/N
        off=c[~torch.eye(S,dtype=torch.bool)]; c=(c/off.mean()).clamp_min(0)**cpow; c.fill_diagonal_(1.0)
        if verbose: print('   pair scalars c_kl:',np.round(c.numpy(),2).tolist(),flush=True)
    Sig=torch.einsum('kl,ubc->ukblc',c,Au)
    Nz=torch.zeros(U,S,nb,S,nb,dtype=torch.float64)
    for k in range(S):
        Sig[:,k,:,k,:]=Au+Du; Nz[:,k,:,k,:]=blk(ncov([tw[k]]))/ns[k]
    Sg=Sig.reshape(U,S*nb,S*nb); Kt=Sg+Nz.reshape(U,S*nb,S*nb)+1e-9*torch.eye(S*nb,dtype=torch.float64)
    Cs=Sig[:,s].reshape(U,nb,S*nb); Gm=torch.linalg.solve(Kt,Cs.transpose(1,2)).transpose(1,2)
    yb=torch.stack([y.reshape(N,U,nb) for y in ym],2).reshape(N,U,S*nb)
    T=es[s].reshape(N,U,nb)+torch.einsum('nuj,ubj->nub',yb,Gm); Vu=(Au+Du)-Gm@Cs.transpose(1,2); Vp=torch.zeros(D,D,dtype=torch.float64)
    for u in range(U): Vp[u*nb:(u+1)*nb,u*nb:(u+1)*nb]=Vu[u]
    return dict(T=T.reshape(N,D),Vp=(Vp+Vp.T)/2,Ss=Ss,So=So,e=es[s],c=c)
