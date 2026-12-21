"""STREAM T3B pipeline: Task-3 single-trial log-likelihoods.
  per view (temporal feature set): prior = cross-fitted per-unit ridge RE-STACK of encoder predictions onto the training-trial means,
  per-unit block empirical-Bayes template (exp_t3 model), shrunk full noise covariance Gaussian LL, optional per-direction discriminative
  calibration; final LL = mean over views.
"""
from lib import *
VIEWS={'w4':([9,19,29,39,50],0.0),'b5':([8,16,25,33,42,50],0.375),'c6':([8,15,22,29,36,43,50],0.375),'c3':([8,22,36,50],0.375),
       's5':([10,18,26,34,42,50],0.375),'e4':([6,17,28,39,50],0.375)}
DEFVIEWS=('w4','b5','c6','c3','s5','e4')
HERE='/home/user/work/exp_t3b/'
_raw={}
def raw_train(m):
    if m not in _raw:
        out=[]
        for s in range(1,5):
            d=np.load(O+f'train_{m}_{s}.npz'); o=np.argsort(d['y'],kind='stable'); out.append(d['X'][o].reshape(2748,4,MICE[m],50))
        _raw[m]=out
    return _raw[m]
def vfeat(X,v):
    e,off=VIEWS[v]; Xf=X.astype(np.float32); return np.sqrt(np.stack([Xf[...,a:b].sum(-1) for a,b in zip(e[:-1],e[1:])],-1)+off).reshape(*X.shape[:-2],-1)
_vz={}
def view_Z(m,v):
    """-> Z (4,2748,4,D) z-scored per session with train-trial stats, mu, sd (4,D)"""
    if (m,v) not in _vz:
        fn=HERE+f'cache_Z_{m}_{v}.npz'
        if os.path.exists(fn): d=np.load(fn); _vz[(m,v)]=(d['Z'],d['mu'],d['sd'])
        else:
            Zr=np.stack([vfeat(raw_train(m)[s],v) for s in range(4)]); mu=Zr.mean((1,2)); sd=Zr.std((1,2))+1e-6
            Z=((Zr-mu[:,None,None])/sd[:,None,None]).astype(np.float32); np.savez(fn,Z=Z,mu=mu,sd=sd); _vz[(m,v)]=(Z,mu,sd)
    return _vz[(m,v)]
def enc_predictors(m,kinds=('cnn','krr'),srcs=('w4','b5','b10'),path=None):
    """(4,N,U,K) encoder predictions per unit (all heads of all encoder kinds), cross-fitted over chars (exp_enc pred file format)"""
    d=np.load(path or ENC+f'pred_{m}.npz'); U=MICE[m]
    return np.concatenate([d[f'{f}_{k}_cf'].reshape(4,2748,U,-1) for k in kinds for f in srcs],-1)
def restack(P,Zv,nbv,keep,lam=30.):
    """P (4,N,U,K) predictors; Zv (4,N,R,U*nbv); keep[s] = repeat indices usable as training targets. Cross-fitted over char FOLDS. -> E (4,N,U*nbv)"""
    _,N,U,K=P.shape; E=np.zeros((4,N,U*nbv),np.float32); Lm=torch.diag(torch.tensor([lam]*K+[1e-6],dtype=torch.float64))
    for s in range(4):
        Yt=torch.as_tensor(Zv[s][:,keep[s]].mean(1).reshape(N,U,nbv),dtype=torch.float64).permute(1,0,2)
        Xs=torch.cat([torch.as_tensor(P[s],dtype=torch.float64).permute(1,0,2),torch.ones(U,N,1,dtype=torch.float64)],2)
        for f in range(5):
            tr=torch.as_tensor(FOLDS!=f); A=Xs[:,tr]; W=torch.linalg.solve(A.transpose(1,2)@A+Lm,A.transpose(1,2)@Yt[:,tr])
            E[s][~tr.numpy()]=(Xs[:,~tr]@W).permute(1,0,2).reshape(-1,U*nbv).numpy()
    return E
# ---- per-direction discriminative calibration (slope/precision per direction of a fixed basis), CE within char folds on inner held-out repeats
def sqrtm_inv(Sn):
    ev,V=torch.linalg.eigh(Sn); return (V/torch.sqrt(ev))@V.T
def model_cov(tp,g=0.5,ridge=0.1):
    S=tp['Ss']; dS=torch.diag(torch.diag(S)); return (1-g)*S+g*dS+tp['Vp']+ridge*dS
def fit_calib(sets,l2=0.3,iters=60):
    D=sets[0][0].shape[1]; lu=torch.zeros(D,dtype=torch.float64,requires_grad=True); lv=torch.zeros(D,dtype=torch.float64,requires_grad=True)
    fidx=[torch.as_tensor(np.flatnonzero(FOLDS==f)) for f in range(5)]; data=[(q[ix],t[ix],t[ix]**2) for q,t in sets for ix in fidx]
    opt=torch.optim.LBFGS([lu,lv],max_iter=iters,history_size=20,line_search_fn='strong_wolfe')
    def loss():
        opt.zero_grad(); u=torch.exp(lu); v=torch.exp(lv); L=0; n=0
        for q,t,t2 in data:
            LL=(q*u)@t.T-0.5*(t2@v)[None]; L=L-torch.log_softmax(LL,1).diagonal().sum(); n+=len(q)
        L=L/n+l2*((lu**2).mean()+(lv**2).mean()); L.backward(); return L
    opt.step(loss); return torch.exp(lu).detach(),torch.exp(lv).detach()
def view_ll(P,Zv,nbv,s,keep,x,lam=30.,calib=0.0,E=None,ret_tp=False):
    """LL [M,2748] for test trials x (M,D) (z-scored with session-s train stats) of session s. keep[k] = usable training repeats of session k."""
    if E is None: E=restack(P,Zv,nbv,keep,lam)
    tr=[Zv[k][:,keep[k]] for k in range(4)]; tp=templates(tr,s,E,nbv); x=T64(x)
    if not calib: return (base_ll(x,tp),tp) if ret_tp else base_ll(x,tp)
    So=tp['So']; _,Vo=torch.linalg.eigh(0.5*So+0.5*torch.diag(torch.diag(So)))          # fixed basis from the OTHER sessions' noise
    W=sqrtm_inv(model_cov(tp))@Vo; sets=[]
    for ir in keep[s]:                                                                     # inner hold-out of each usable repeat of session s
        k2=list(keep); k2[s]=np.array([r for r in keep[s] if r!=ir]); tr2=[Zv[k][:,k2[k]] for k in range(4)]
        E2=restack(P,Zv,nbv,k2,lam) if P is not None else E
        tp2=templates(tr2,s,E2,nbv); W2=sqrtm_inv(model_cov(tp2))@Vo; sets.append((T64(Zv[s][:,ir])@W2,tp2['T']@W2))
    u,v=fit_calib(sets,calib); q=x@W; t=tp['T']@W
    LL=(q*u)@t.T-0.5*((t**2)@v)[None]
    return (LL,tp) if ret_tp else LL
def t3_ll(m,s,keep,xraw,P,views=DEFVIEWS,lam=30.,calib=0.0,verbose=False):
    """ensemble LL (mean over views). xraw uint8 [M,U,50] test trials of session s. P (4,N,U,K) predictors (must not have seen xraw's trials)."""
    out=0
    for v in views:
        t=time.time(); Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; x=(vfeat(xraw,v)-mu[s])/sd[s]
        out=out+view_ll(P,Z,nbv,s,keep,x,lam,calib)/len(views)
        if verbose: print('   view',v,f'{time.time()-t:.0f}s',flush=True)
    return out

# ---------------------------------------------------------------- final recipe: per-dim calibrated re-stack of [CNN, own multi-penalty KRR]
import own as OWN
K4=((1500,15000),(5000,50000),(15000,150000),(50000,500000))
CNN_NATIVE=('w4','b5')
def cnn_heads(m,path=None,key=None):
    """cross-fitted CNN predictions per head from an exp_enc-format pred file. key: 'cnn' (exp_enc) or 'cnn2' (exp_enc2); default = best available"""
    d=np.load(path or ENC+f'pred_{m}.npz')
    if 'folds' in d.files: assert (d['folds']==FOLDS).all(), 'pred file uses different char folds'
    if key is None: key='cnn2' if 'b5_cnn2_cf' in d.files else 'cnn'
    return {f:d[f'{f}_{key}_cf'] for f in ('w4','b5','b10') if f'{f}_{key}_cf' in d.files}
def view_prior(m,v,keep,cnn=None,lam_map=30.,tag=None):
    """cross-fitted prior E (4,N,D) for view v: per-dim ridge (lam 1) of the training-trial means on [cnn prediction, own KRR at 4 penalties].
    cnn: dict of cnn heads (cross-fitted (4,N,D_f)) or None (KRR only -> fully honest when keep excludes the held-out repeat).
    For views without a native CNN head the CNN regressor is itself a cross-fitted per-unit ridge map from the 19 CNN heads."""
    Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; U=MICE[m]; Zd=Z.reshape(4,2748,4,-1)
    K=OWN.own_krr(Z,keep,K4,tag=tag)
    if cnn is None: return restack(K,Zd,1,keep,lam=1.0)
    if v in cnn: c=cnn[v]
    else: c=restack(np.concatenate([cnn[f].reshape(4,2748,U,-1) for f in ('w4','b5','b10') if f in cnn],-1),Z,nbv,keep,lam=lam_map)
    return restack(np.concatenate([c[...,None],K],-1),Zd,1,keep,lam=1.0)
def t3_ll2(m,s,keep,xraw,cnn=None,views=DEFVIEWS,calib=0.0,verbose=False,ret_views=False,tagfn=None):
    out={}
    for v in views:
        t=time.time(); Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; x=(vfeat(xraw,v)-mu[s])/sd[s]
        E=view_prior(m,v,keep,cnn,tag=tagfn(v) if tagfn else None)
        out[v]=view_ll(None,Z,nbv,s,keep,x,E=E,calib=calib)
        if verbose: print('   view',v,f'{time.time()-t:.0f}s',flush=True)
    return out if ret_views else sum(out.values())/len(out)
