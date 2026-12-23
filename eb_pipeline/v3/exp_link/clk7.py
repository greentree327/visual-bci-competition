"""Cross-fitted session clock. Activity of a repeat = character mean + smooth drift curve(t) + noise. Curve = K Legendre polynomials x neurons, fitted by EM on the other characters; time posterior and log-likelihood ratio (against no drift) on characters not used in the fit.
clockcv(c) -> (4N x 25 posterior over time bins, held-out gain per character)"""
import numpy as np,itertools; from data import *; N=2748; B=3; TT=15; tt=(np.arange(TT)+.5)/TT; PM=np.array(list(itertools.permutations(range(5),4))); LG=np.stack([np.polynomial.legendre.Legendre.basis(k)(2*tt-1) for k in range(1,6)],1)
lse=np.logaddexp.reduce
CF=np.array([[5*0+p[k]*B+w[k] for k in range(4)] for p in PM for w in itertools.product(range(B),repeat=4)])   # every (round, position) of the 4 repeats: exact
def estep(e,mu,S):
    iS=np.linalg.inv(S); h=mu@iS; lp=(e@h.T-.5*(h*mu).sum(1)).astype(np.float32); sm=mu[CF].sum(1); bo=(.125*((sm@iS)*sm).sum(1)).astype(np.float32); n=len(e); g=np.zeros((n,4,TT)); ll=np.zeros(n); I=[[np.where(CF[:,k]==t)[0] for t in range(TT)] for k in range(4)]
    for i in range(0,n,300):
        l=lp[i:i+300]; a=l[:,0][:,CF[:,0]]+l[:,1][:,CF[:,1]]+l[:,2][:,CF[:,2]]+l[:,3][:,CF[:,3]]+bo; m=a.max(1,keepdims=True); a=np.exp(a-m); z=a.sum(1,keepdims=True); ll[i:i+300]=np.log(z[:,0])+m[:,0]; a/=z
        for k in range(4):
            for t in range(TT): g[i:i+300,k,t]=a[:,I[k][t]].sum(1)
    return g,ll-np.log(len(CF))
def feats(c,win): x=np.concatenate([np.sqrt(c[...,b]-c[...,a]+.375) for a,b in win],1).astype(np.float64); x=x.reshape(len(c)//4,4,-1); return (x-x.mean((0,1)))/(x.std((0,1))+1e-3)
def mstep(e,g,K):
    b=g@LG[:,:K]; b=b-b.mean(1,keepdims=True); f=b.reshape(-1,K); n_=len(f); G2=np.einsum('nkt,ti,tj->ij',g,LG[:,:K],LG[:,:K])*.75; C=np.linalg.solve(G2+n_*1e-3*np.eye(K),f.T@e.reshape(n_,-1)); mu=LG[:,:K]@C; mu=mu-mu.mean(0); r=(e-b@C).reshape(n_,-1); return mu,r
def fitcv(x,K=2,its=12,am=1.,folds=4,sk=.1,seed=0):
    n=len(x); D=x.shape[2]; e=x-x.mean(1,keepdims=True); fo=np.random.default_rng(seed).permutation(n)%folds; Gp=np.zeros((n,4,TT)); L=np.zeros(n); MU=[]
    ref=None
    for f in range(folds):
        a=np.where(fo!=f)[0]; b=np.where(fo==f)[0]; ea=e[a]; W=np.einsum('nki,nkj->ij',ea,ea)/(3*len(a)); m=x[a].mean(1); Bc=4*np.cov(m.T); Li=np.linalg.inv(np.linalg.cholesky(.95*W+.05*np.eye(D))); ev,V=np.linalg.eigh(Li@Bc@Li.T); d=Li.T@V[:,0]; z=ea@d; amp=np.sqrt(max(12*(1-min(ev[0]+.3,.95)),.3)); z=z/z.std(); mu=np.outer((tt-.5)*amp,(W@d)/np.sqrt(d@W@d)); S=W.copy()
        for i in range(its):
            g,_=estep(ea,mu,S); mu,r=mstep(ea,g,K if i>3 else 1); S=r.T@r/(3*len(a)); S=(1-sk)*S+sk*np.diag(np.diag(S))
        mu=mu*am
        if ref is None: ref=mu
        elif (mu*ref).sum()<(mu[::-1]*ref).sum(): mu=mu[::-1]     # time direction is arbitrary: align folds
        MU.append(mu); g,l=estep(e[b],mu,S); S0=(1-sk)*W+sk*np.diag(np.diag(W)); qd=lambda M:(-.5*np.einsum('nki,ij,nkj->n',e[b],np.linalg.inv(M),e[b])-1.5*np.linalg.slogdet(M)[1]); l=l+qd(S)-qd(S0); Gp[b]=g; L[b]=l
    return Gp,L,np.mean(MU,0)
if __name__=='__main__':
    import sys,time; from concurrent.futures import ProcessPoolExecutor as PP; import os
    def job(a):
        mm,s,K,am,sh=a; x=feats(cum(load(mm,s)[0]),((0,250),)); x=x.reshape(4*N,-1)[np.random.default_rng(1).permutation(4*N)].reshape(x.shape) if sh else x; G,L,mu=fitcv(x,K,am=am); return a,L.mean(),L.std()/N**.5,G
    J=[(m,s,K,am,sh) for m in('mice1','mice2') for s in(1,2,3,4) for K,am in((1,.8),(2,.8),(2,1.),(3,.8)) for sh in((0,1) if (K,am)!=(2,1.) else (0,))]; best={}; t0=time.time()
    with PP(4) as p:
        for a,l,se,G in p.map(job,J):
            print(a[0],a[1],f'curves {a[2]} scale {a[3]}','SHUFFLED' if a[4] else 'real    ',f'held-out gain {l:+.3f} +- {se:.3f}',f'info per trial {(G*np.log(np.maximum(G,1e-12)*TT)).sum(-1).mean():.3f}',f'{time.time()-t0:.0f}s',flush=True); k=a[:2]
            if not a[4] and (k not in best or l>best[k]): best[k]=l; np.save(f'clk_{k[0]}_{k[1]}.npy',G.reshape(4*N,TT).astype(np.float32))
