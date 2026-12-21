# noise-model test: Poisson (count) likelihood with rates mapped from the Gaussian EB template, vs Gaussian, vs ensemble; also diag Gaussian
from lib import *
from e4_base import run
RAW={}
def raw(m):
    if m not in RAW:
        out=[]
        for s in range(1,5):
            d=np.load(O+f'train_{m}_{s}.npz'); o=np.argsort(d['y'],kind='stable'); out.append(d['X'][o].reshape(2748,4,MICE[m],50))
        RAW[m]=out
    return RAW[m]
def counts(X,fs):
    e,_=EDGES[fs]; Xf=X.astype(np.float32); return np.stack([Xf[...,a:b].sum(-1) for a,b in zip(e[:-1],e[1:])],-1).reshape(*X.shape[:-2],-1)
def rate_map(T,Cm,deg=2):
    """per-dim polynomial map z-template -> mean count, fitted over chars on training-trial mean counts Cm (N,D)"""
    T=T.numpy() if torch.is_tensor(T) else T; lam=np.zeros_like(T)
    for d in range(T.shape[1]):
        p=np.polyfit(T[:,d],Cm[:,d],deg); lam[:,d]=np.polyval(p,T[:,d])
    return np.clip(lam,1e-3,None)
if __name__=='__main__':
    acc={}
    for m,s in BLOCKS:
        for rep in (1,3):
            t0=time.time(); fs='b5'; tp,x=run(m,s,rep,fs); out={'gauss':base_ll(x,tp)}
            S=tp['Ss']; out['diag']=gauss_ll(x,tp['T'],torch.diag(torch.diag(S)*1.1)+tp['Vp'])
            C=counts(raw(m)[s],fs); Ctr=np.delete(C,rep,1).mean(1); n=T64(C[:,rep])
            for deg in (1,2):
                lam=T64(rate_map(tp['T'],Ctr,deg)); out[f'pois{deg}']=n@torch.log(lam).T-lam.sum(1)[None]
            for w in (0.3,0.5):
                a=out['gauss']; b=out['pois2']; out[f'ens{w}']=(1-w)*a+w*b
            for k,L in out.items(): r=met_fold(L); acc.setdefault(k,[]).append(r); print(m,s+1,rep,k,fmt(r),f'{time.time()-t0:.0f}s',flush=True)
    for k,v in acc.items(): print('MEAN',k,fmt({q:np.mean([o[q] for o in v]) for q in v[0]}))
