"""STREAM T3C recipe.  Task-3 single-trial log-likelihoods with IN-SAMPLE (all-char) CNN priors.
 per view: prior E = per-dim ridge re-stack (kept-repeat-mean targets, cross-fitted over char folds) of
           [in-sample CNN prediction (ensemble mean; native head for w4/b5, else 9-head map), own cross-fitted Gabor-KRR at 4 penalties]
           -> hierarchical per-unit block EB template (templates_h) -> shrunk full-covariance Gaussian LL; mean over views.
 Honest proxy: every CNN/KRR/statistic is fitted without the held-out repeat (repeat-blind models)."""
from c3 import *
HP=dict(rho=1.0,kap=0.25,sD=0.5)
def cnn_mean(models):
    """models: list of dict m->(w4,b5) -> same structure, ensemble mean"""
    return {m:(sum(d[m][0] for d in models)/len(models),sum(d[m][1] for d in models)/len(models)) for m in MICE}
def prior(m,v,keep,cnn=None,krr=None,sep=None):
    """cnn: (w4,b5) in-sample/cross-fitted CNN predictions (4,N,D_h) or None; krr (4,N,D,4) or None; sep: extra list of (w4,b5) regressors"""
    Z,mu,sd=view_Z(m,v); Zd=Z.reshape(4,2748,4,-1); R=[]
    for c in ([cnn] if cnn is not None else [])+list(sep or []):
        R.append(native(*c,v) if v in ('w4','b5') else heads_to_view(c,m,v,Zd,keep))
    if krr is not None: R.append(krr)
    return restack(np.concatenate(R,-1),Zd,1,keep,lam=1.0)
def block_ll(m,s,keep,x,E,v,hier=True):
    Z,mu,sd=view_Z(m,v); nbv=len(VIEWS[v][0])-1; Zd=Z.reshape(4,2748,4,-1); tr=[Zd[k][:,keep[k]] for k in range(4)]
    tp=templates_h(tr,s,E,nbv,**HP) if hier else templates(tr,s,E,nbv)
    if hier is None: tp['T']=tp['e']; tp['Vp']=tp['Vp']*0          # prior only (no EB)
    return base_ll(T64(x),tp)
