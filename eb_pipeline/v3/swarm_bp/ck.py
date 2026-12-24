"""New session clock. x_ck = m_c + O(t_k) + p_c*G(t_k) + noise; m_c ~ N(p_c, B) with p_c predicted from the other sessions of the mouse. EM, cross-fitted over characters (4 folds)."""
import os; os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,numpy as np,itertools,time; sys.path.insert(0,'/home/user/work/exp_link'); from data import *
N=2748; B=3; TT=15; tt=(np.arange(TT)+.5)/TT; PM=np.array(list(itertools.permutations(range(5),4)))
CF=np.array([[p[k]*B+w[k] for k in range(4)] for p in PM for w in itertools.product(range(B),repeat=4)]); NC=len(CF); PR=[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
LGa=np.stack([np.polynomial.legendre.Legendre.basis(k)(2*tt-1)*(2*k+1)**.5 for k in range(1,8)],1)
CR=(CF//B); RI=[np.stack([(CF[:,k]==t) for t in range(TT)],1).astype(np.float32) for k in range(4)]
def feats(c,win): return np.concatenate([np.sqrt(c[...,b]-c[...,a]+.375) for a,b in win],1).astype(np.float32)
def norm(x): x=x.reshape(N,4,-1); return (x-x.mean((0,1)))/(x.std((0,1))+1e-2)
def raw(m,s,win):
    f='/dev/shm/g_%s_%s_%s.npy'%(m,s,'_'.join(f'{a}-{b}' for a,b in win))
    if not os.path.exists(f): np.save(f,feats(cum(load(m,s)[0]),win))
    return norm(np.load(f))
FO=np.random.default_rng(0).permutation(N)%4
def prior(m,s,win,x):   # cross-fitted ridge prediction of the character mean from the other sessions
    Z=np.concatenate([raw(m,o,win).mean(1) for o in(1,2,3,4) if o!=s],1); Y=x.mean(1); p=np.zeros_like(Y); D=Y.shape[1]
    for f in range(4):
        a=FO!=f; best=None; A=Z[a].T@Z[a]; b=Z[a].T@Y[a]; p[~a]=Z[~a]@np.linalg.solve(A+300*np.eye(len(A)),b)
    return p
def shr(M,s=.05): return (1-s)*M+s*np.diag(np.diag(M))
def estep(e,d,p,mu,mg,S,M,want=None):   # e: n,4,D contrasts; d: n,D mean minus prior (or None); mu,mg: TT x D offset and gain curves; want: basis matrix for moments
    n=len(e); D=e.shape[2]; iS=np.linalg.inv(S); iM=np.linalg.inv(M) if d is not None else None; g=np.zeros((n,4,TT),np.float32); ll=np.zeros(n); Mc=Mm=None
    if want is not None: F=want[CF]; K=F.shape[2]; fb=F.mean(1); Qc=(np.einsum('qki,qkj->qij',F,F)-4*fb[:,:,None]*fb[:,None]).reshape(NC,-1).astype(np.float32); Qm=(fb[:,:,None]*fb[:,None]).reshape(NC,-1).astype(np.float32); Mc=np.zeros((n,K*K),np.float32); Mm=np.zeros((n,K*K),np.float32)
    for i in range(0,n,200):
        E=e[i:i+200]; q=len(E); mc=mu[None]+p[i:i+200,None]*mg[None] if mg is not None else np.broadcast_to(mu,(1,)+mu.shape)
        h=mc@iS; l=np.einsum('nkd,ntd->nkt',E,h,optimize=True) if mg is not None else E@h[0].T; H=np.einsum('ntd,nsd->nts',h,mc,optimize=True); V=.25*H; u=-.375*H[:,range(TT),range(TT)]
        if d is not None: hm=mc@iM; l=l+.25*(np.einsum('nd,ntd->nt',d[i:i+200],hm,optimize=True) if mg is not None else d[i:i+200]@hm[0].T)[:,None]; HM=np.einsum('ntd,nsd->nts',hm,mc,optimize=True); V=V-HM/16; u=u-HM[:,range(TT),range(TT)]/32
        l=(l+u[:,None]).astype(np.float32); V=V.astype(np.float32); a=np.zeros((q,NC),np.float32)
        for k in range(4): a+=l[:,k][:,CF[:,k]]
        for k,j in PR: a+=V[:,CF[:,k],CF[:,j]]
        m=a.max(1,keepdims=True); a=np.exp(a-m); z=a.sum(1,keepdims=True); a/=z; ll[i:i+200]=np.log(z[:,0])+m[:,0]-np.log(NC)
        for k in range(4): g[i:i+200,k]=a@RI[k]
        if want is not None: Mc[i:i+200]=a@Qc; Mm[i:i+200]=a@Qm
    return g,ll,Mc,Mm
def moments(g,L):   # approximate, from per-trial posteriors
    b=g@L; q=np.einsum('nkt,ti,tj->nij',g,L,L,optimize=True); o=np.einsum('nki,nkj->nij',b,b); s=b.sum(1); F=q-o+s[:,:,None]*s[:,None]; K=L.shape[1]; return (q-F/4).reshape(-1,K*K).astype(np.float32),(F/16).reshape(-1,K*K).astype(np.float32)
def mstep(e,d,p,g,Mc,Mm,L,S,M,gain,lam):
    n,_,D=e.shape; K=L.shape[1]; b=g@L; bm=b.mean(1); bc=b-bm[:,None]; vS=np.diag(S); C=np.zeros((D,K*(2 if gain else 1))); w=vS/np.diag(M) if d is not None else np.zeros(D)
    ye=np.einsum('nkj,nkd->njd',bc,e,optimize=True); 
    if d is not None: ym=bm[:,:,None]*d[:,None]
    A0=Mc.sum(0).reshape(K,K); A1=Mm.sum(0).reshape(K,K); yy=ye.sum(0)+(ym.sum(0)*w if d is not None else 0)
    if gain: y2=np.einsum('njd,nd->jd',ye,p)+(np.einsum('njd,nd->jd',ym,p)*w if d is not None else 0); G1c=(p.T@Mc).reshape(D,K,K); G2c=((p*p).T@Mc).reshape(D,K,K); G1m=(p.T@Mm).reshape(D,K,K); G2m=((p*p).T@Mm).reshape(D,K,K)
    for u in range(D):
        A=A0+w[u]*A1; y=yy[:,u]
        if gain: X=G1c[u]+w[u]*G1m[u]; A=np.block([[A,X],[X,G2c[u]+w[u]*G2m[u]]]); y=np.concatenate([y,y2[:,u]])
        C[u]=np.linalg.solve(A+vS[u]*np.diag(np.tile(lam,2 if gain else 1)),y)
    mu=L@C[:,:K].T; mg=L@C[:,K:].T if gain else None
    return mu,mg,C
def newcov(e,d,p,g,mu,mg,S,M,L,C,Mc,Mm):   # residual covariances by total moments: Cov(e)-explained
    K=L.shape[1]; b=g@L; bm=b.mean(1); bc=b-bm[:,None]; n=len(e)
    if mg is None: f=bc@C.T; fm=bm@C.T; V=C@Mc.sum(0).reshape(K,K)@C.T; Vm=C@Mm.sum(0).reshape(K,K)@C.T
    else:
        Cn=C[:,:K][None]+p[:,:,None]*C[:,K:][None]; f=np.einsum('nkj,ndj->nkd',bc,Cn,optimize=True); fm=np.einsum('nj,ndj->nd',bm,Cn,optimize=True); D=C.shape[0]
        q=np.einsum('ndi,nij->ndj',Cn,Mc.reshape(n,K,K),optimize=True); V=np.einsum('ndj,nej->de',q,Cn,optimize=True); q=np.einsum('ndi,nij->ndj',Cn,Mm.reshape(n,K,K),optimize=True); Vm=np.einsum('ndj,nej->de',q,Cn,optimize=True)
    er=e.reshape(-1,e.shape[2]); X=er.T@f.reshape(er.shape); S=(er.T@er-X-X.T+V)/(3*n)
    if d is not None: X=d.T@fm; M=(d.T@d-X-X.T+Vm)/n
    return S,M
def ld(e,M,k): return -.5*np.einsum('nkd,de,nke->n',e,np.linalg.inv(M),e,optimize=True)-k/2*np.linalg.slogdet(M)[1]
def fit(x,p,K=2,gain=0,useM=1,its=12,lam0=30.,AM=(.4,.55,.7,.85,1.),sk=.05,folds=(0,1,2,3),verb=0,ref=None,init=None):
    L=LGa[:,:K]; e=x-x.mean(1,keepdims=True); d=x.mean(1)-p if useM else None; D=x.shape[2]; G=np.zeros((len(AM),N,4,TT),np.float32); LB=np.full((len(AM),N),np.nan); pars=[]
    for f in folds:
        a=np.where(FO!=f)[0]; b=np.where(FO==f)[0]; ea=e[a]; da=d[a] if useM else None; pa=p[a]; W=shr(np.einsum('nki,nkj->ij',ea,ea,optimize=True)/(3*len(a)),sk); M0=shr(da.T@da/len(a),sk) if useM else None
        Bc=4*np.cov((da if useM else x[a].mean(1)).T); Li=np.linalg.inv(np.linalg.cholesky(W)); ev,V=np.linalg.eigh(Li@Bc@Li.T); q=Li.T@V[:,0]; amp=max(1-ev[0]*(1 if not useM else 1),.15)**.5
        v=W@q/np.sqrt(q@W@q); mu=np.outer(LGa[:,0]*amp,v); mg=None; S=W.copy(); M=M0
        if init is not None: S,M=W,M0
        for it in range(its):
            k=K if init is not None else 1 if it<4 else min(K,1+(it-2)//2); Lk=L[:,:k]; gn=gain and (it>=3 or init is not None)
            if init is not None and it==0: g,l,Mc,Mm=init[f][0],np.zeros(1),*moments(init[f][0],Lk)
            else: g,l,Mc,Mm=estep(ea,da,pa,mu,mg,shr(S,sk),shr(M,sk) if useM else None,want=Lk)
            lam=lam0*(np.arange(1,k+1)**2)
            mu,mg,C=mstep(ea,da,pa,g,Mc,Mm,Lk,S,M,gn,lam); S,M=newcov(ea,da,pa,g,mu,mg,S,M,Lk,C,Mc,Mm)
            if verb: print('  fold',f,'it',it,'train ll %.3f'%l.mean(),flush=True)
        g0=g; S=shr(S,sk); M=shr(M,sk) if useM else None
        if ref is None: ref=mu if init is None else mu
        elif ((mu-mu.mean(0))*ref).sum()<((mu[::-1]-mu.mean(0))*ref).sum(): mu=mu[::-1]; mg=mg[::-1] if mg is not None else None
        nul=ld(e[b],W,3)+(ld(d[b][:,None],M0,1) if useM else 0); X=mu.T@mu/TT
        if mg is not None: X=X+mg.T@mg/TT*(p[a].T@p[a]/len(a))
        for i,am in enumerate(AM):
            Sb=S+(1-am*am)*X; Mb=M+(1-am*am)*X*.25 if useM else None; g,l,_,_=estep(e[b],d[b] if useM else None,p[b],mu*am,mg*am if mg is not None else None,Sb,Mb); G[i][b]=g; LB[i][b]=l+ld(e[b],Sb,3)+(ld(d[b][:,None],Mb,1) if useM else 0)-nul
        pars.append((g0,mu,mg,S,M))
    return G,LB,pars
def info(g): q=g.reshape(-1,TT//3 if 0 else 5,B).sum(2)+1e-9; q=q/q.sum(1,keepdims=True); return np.log(5)+(q*np.log(q)).sum(1).mean()
