# STREAM T3B library: templates (EB around encoder prior), scoring, honest proxies
import os, sys
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np, torch, time
torch.set_num_threads(1)
from scipy.optimize import linear_sum_assignment
ZC='/home/user/work/exp_enc/zc/'; ENC='/home/user/work/exp_enc/'; O='/home/user/work/cache/'
MICE={'mice1':134,'mice2':78}; NB={'w4':4,'b5':5,'b10':10}
EDGES={'w4':([9,19,29,39,50],0.0),'b5':([8,16,25,33,42,50],0.375),'b10':([8,12,16,20,25,29,33,37,42,46,50],0.375)}
T64=lambda a: torch.as_tensor(np.asarray(a),dtype=torch.float64)
PERM=np.random.default_rng(0).permutation(2748); FOLDS=np.zeros(2748,int); FOLDS[PERM]=np.arange(2748)%5
_c={}
def getZ(m,fs):
    if (m,fs) not in _c: _c[(m,fs)]=np.load(ZC+f'Z_{m}_{fs}.npy')
    return _c[(m,fs)]
def stats(m,fs):
    st=np.load(ZC+f'stat_{m}_{fs}.npz'); return st['mu'],st['sd']
def feat(X,fs):
    e,off=EDGES[fs]; Xf=X.astype(np.float32)
    return np.sqrt(np.stack([Xf[...,a:b].sum(-1) for a,b in zip(e[:-1],e[1:])],-1)+off).reshape(*X.shape[:-2],-1)
def pred(m,key):
    k=('pred',m)
    if k not in _c: _c[k]=np.load(ENC+f'pred_{m}.npz')
    return _c[k][key]
def ncov(trs):
    D=trs[0].shape[2]; c=torch.zeros(D,D,dtype=torch.float64); n=0
    for t in trs:
        r=(t-t.mean(1,keepdim=True)).reshape(-1,D); c+=r.T@r*(t.shape[1]/(t.shape[1]-1)); n+=len(r)
    return c/n
def crosscov(trials):
    """trials: residuals around prior, list of (N,r,D). returns A (shared signal cov), B (same-session signal cov), unbiased"""
    N,_,D=trials[0].shape; sums=[t.sum(1) for t in trials]; ns=[t.shape[1] for t in trials]
    tot=sum(sums); A=tot.T@tot; den=sum(ns)**2
    B=torch.zeros(D,D,dtype=torch.float64); wB=0
    for t,sm,n in zip(trials,sums,ns):
        ss=sm.T@sm; A-=ss; den-=n*n
        z=t.reshape(-1,D); B+=ss-z.T@z; wB+=n*(n-1)
    return A/den/N, B/wB/N
def psd_small(M,floor=0.0):
    M=(M+M.T)/2; ev,V=torch.linalg.eigh(M); return (V*ev.clamp_min(floor))@V.T
def templates(trials,s,E,nb,sA=1.0,sD=1.0):
    """per-unit block EB (as exp_t3/model.t3_ll_z). trials list of (N,r_k,D) z-scored arrays; E list of (N,D) per-session priors.
    returns dict T (N,D) posterior mean for session s, Vp (D,D) block-diag posterior cov, Ss, So noise covs"""
    tw=[T64(t) for t in trials]; es=[T64(e) for e in E]; D=tw[0].shape[2]
    ns=[t.shape[1] for t in tw]; n1=ns[s]; n2=sum(ns)-n1
    Ss=ncov([tw[s]]); So=ncov([t for k,t in enumerate(tw) if k!=s])
    rw=[t-es[k][:,None] for k,t in enumerate(tw)]
    A,B=crosscov(rw); e=es[s]
    y1=rw[s].mean(1); y2=sum(t.sum(1) for k,t in enumerate(rw) if k!=s)/n2
    T=e.clone(); Vp=torch.zeros(D,D,dtype=torch.float64); f2=sum(n*n for k,n in enumerate(ns) if k!=s)/n2**2
    for u in range(D//nb):
        ix=slice(u*nb,(u+1)*nb)
        Au=psd_small(A[ix,ix])*sA; Du=psd_small(B[ix,ix]-A[ix,ix])*sD; Bu=Au+Du
        K=torch.cat([torch.cat([Bu+Ss[ix,ix]/n1,Au],1),torch.cat([Au,Au+So[ix,ix]/n2+Du*f2],1)],0)+1e-9*torch.eye(2*nb,dtype=torch.float64)
        C=torch.cat([Bu,Au],1); Gm=torch.linalg.solve(K,C.T).T
        T[:,ix]+=torch.cat([y1[:,ix],y2[:,ix]],1)@Gm.T; Vp[ix,ix]=Bu-Gm@C.T
    return dict(T=T,Vp=(Vp+Vp.T)/2,Ss=Ss,So=So,e=e,A=A,B=B)
def gauss_ll(x,T,Sn):
    Lam=torch.linalg.inv(Sn); TL=T@Lam; return (T64(x)@TL.T)-0.5*(TL*T).sum(1)[None]
def base_ll(x,tp,g=0.5,ridge=0.1,vscale=1.0):
    S=tp['Ss']; dS=torch.diag(torch.diag(S)); return gauss_ll(x,tp['T'],(1-g)*S+g*dS+vscale*tp['Vp']+ridge*dS)
def sinkhorn_log(L,it=60):
    L=torch.as_tensor(L,dtype=torch.float64); u=torch.zeros(L.shape[0],1,dtype=torch.float64); v=torch.zeros(1,L.shape[1],dtype=torch.float64)
    for _ in range(it):
        u=-torch.logsumexp(L+v,1,keepdim=True); v=-torch.logsumexp(L+u,0,keepdim=True)
    return L+u+v
def met(LL,idx=None,T=(1,1.5,2,3)):
    """rows of LL = samples whose true column is idx[row] (default arange). top1/5/20, best-T row NLL, Sinkhorn(T=1.5) mean true posterior"""
    LL=torch.as_tensor(LL,dtype=torch.float64); n=LL.shape[0]; t=torch.arange(n) if idx is None else torch.as_tensor(idx)
    tl=LL[torch.arange(n),t]; rk=(LL>tl[:,None]).sum(1)
    nll=min((float(-(torch.log_softmax(LL/tt,1)[torch.arange(n),t]).mean()),tt) for tt in T)
    r=dict(top1=float((rk==0).float().mean()),top5=float((rk<5).float().mean()),top20=float((rk<20).float().mean()),nll=nll[0],Tn=nll[1])
    if LL.shape[0]==LL.shape[1]:
        P=torch.exp(sinkhorn_log(LL/1.5)); r['psk']=float(P[torch.arange(n),t].mean())
    return r
def met_fold(LL,folds=(0,1,2,3,4)):
    """honest for cross-fitted external priors: identification within each CV fold (~550-way)"""
    out=[]
    for f in folds:
        t=np.flatnonzero(FOLDS==f); out.append(met(torch.as_tensor(LL)[np.ix_(t,t)]))
    return {k:float(np.mean([o[k] for o in out])) for k in out[0]}
def fmt(r): return ' '.join(f'{k} {v:.4f}' if k!='Tn' else f'@{v}' for k,v in r.items())
BLOCKS=(('mice1',0),('mice1',3),('mice2',0),('mice2',3))
