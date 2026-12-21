# idea 1: per-direction discriminative calibration (slope b_d and precision w_d in the eigenbasis of the model covariance), learned by
# within-fold cross-entropy on inner held-out repeats (never the outer held-out repeat), applied to the outer held-out repeat.
from lib import *
from e4_base import run
def basis(tp,g=0.5,ridge=0.1):
    S=tp['Ss']; dS=torch.diag(torch.diag(S)); Sn=(1-g)*S+g*dS+tp['Vp']+ridge*dS; ev,V=torch.linalg.eigh(Sn); return V/torch.sqrt(ev)   # x@W whitened
def fit_calib(sets,l2=1.0,iters=60,mode='uv'):
    """sets: list of (q [N,D] whitened held-out trials, t [N,D] whitened templates). CE within CV folds."""
    D=sets[0][0].shape[1]; lu=torch.zeros(D,dtype=torch.float64,requires_grad=True); lv=torch.zeros(D,dtype=torch.float64,requires_grad=True)
    fidx=[torch.as_tensor(np.flatnonzero(FOLDS==f)) for f in range(5)]
    data=[(q[ix],t[ix],t[ix]**2) for q,t in sets for ix in fidx]
    opt=torch.optim.LBFGS([lu,lv],max_iter=iters,history_size=20,line_search_fn='strong_wolfe')
    def loss():
        opt.zero_grad(); u=torch.exp(lu); v=torch.exp(lv) if mode=='uv' else torch.exp(lu); L=0; n=0
        for q,t,t2 in data:
            LL=(q*u)@t.T-0.5*(t2@v)[None]; L=L-torch.log_softmax(LL,1).diagonal().sum(); n+=len(q)
        L=L/n+l2*((lu**2).mean()+(lv**2).mean()); L.backward(); return L
    opt.step(loss); return torch.exp(lu).detach(),(torch.exp(lv) if mode=='uv' else torch.exp(lu)).detach()
def sqrtm_inv(Sn):
    ev,V=torch.linalg.eigh(Sn); return (V/torch.sqrt(ev))@V.T
def model_cov(tp,g=0.5,ridge=0.1):
    S=tp['Ss']; dS=torch.diag(torch.diag(S)); return (1-g)*S+g*dS+tp['Vp']+ridge*dS
def proxy(m,s,rep,fs,l2s=(0.3,1.0,3.0)):
    Z=getZ(m,fs); E=pred(m,f'{fs}_stack_cf'); nb=NB[fs]
    tr=[Z[k] for k in range(4)]; tr[s]=np.delete(Z[s],rep,1)
    tp=templates(tr,s,E,nb); So=tp['So']; _,Vo=torch.linalg.eigh(0.5*So+0.5*torch.diag(torch.diag(So)))   # fixed basis from OTHER sessions noise
    W=sqrtm_inv(model_cov(tp))@Vo; x=T64(Z[s][:,rep]); q=x@W; t=tp['T']@W; out={'base':q@t.T-0.5*(t**2).sum(1)[None]}
    sets=[]
    for ir in range(3):
        tr2=list(tr); tr2[s]=np.delete(tr[s],ir,1); tp2=templates(tr2,s,E,nb); W2=sqrtm_inv(model_cov(tp2))@Vo
        sets.append((T64(tr[s][:,ir])@W2,tp2['T']@W2))
    for l2 in l2s:
        u,v=fit_calib(sets,l2); out[f'cal{l2}']=(q*u)@t.T-0.5*((t**2)@v)[None]
    return out,(u,v)
if __name__=='__main__':
    acc={}
    for m,s in BLOCKS:
        for rep in (1,3):
            t0=time.time(); o5,(u,v)=proxy(m,s,rep,'b5')
            for k,L in o5.items(): r=met_fold(L); acc.setdefault(k,[]).append(r); print(m,s+1,rep,k,fmt(r),f'{time.time()-t0:.0f}s',flush=True)
            print('   u quantiles',np.round(np.quantile(u.numpy(),[0,.1,.5,.9,1]),2),'v',np.round(np.quantile(v.numpy(),[0,.1,.5,.9,1]),2),' u by eig decile (low->high noise):',np.round(u.numpy().reshape(10,-1).mean(1),2))
    for k,v in acc.items(): print('MEAN',k,fmt({q:np.mean([o[q] for o in v]) for q in v[0]}))
