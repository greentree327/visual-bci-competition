"""Cross-fitted session clock. Activity of a repeat = character mean + smooth drift curve(t) + noise. Curve = K Legendre polynomials x neurons, fitted by EM on the other characters; time posterior and log-likelihood ratio (against no drift) on characters not used in the fit.
clockcv(c) -> (4N x 25 posterior over time bins, held-out gain per character)"""
import numpy as np,itertools; from data import *; N=2748; B=5; TT=25; tt=(np.arange(TT)+.5)/TT; PM=np.array(list(itertools.permutations(range(5),4))); LG=np.stack([np.polynomial.legendre.Legendre.basis(k)(2*tt-1) for k in range(1,6)],1)
lse=np.logaddexp.reduce
def estep(e,mu,S):   # e: n,4,D centred on the character mean
    iS=np.linalg.inv(S); h=mu@iS; a_=(h*mu).sum(1); lp=e@h.T-.5*a_; mr=mu.reshape(5,B,-1).mean(1); sm=mr[PM].sum(1); bo=.125*((sm@iS)*sm).sum(1); R=lp.reshape(len(e),4,5,B); rl=lse(R,-1); a=sum(rl[:,k][:,PM[:,k]] for k in range(4))+bo; ll=lse(a,1); w=np.exp(a-ll[:,None]); q=np.zeros((len(e),4,5))
    for k in range(4):
        for r in range(5): q[:,k,r]=w[:,PM[:,k]==r].sum(1)
    return (np.exp(R-rl[...,None])*q[...,None]).reshape(len(e),4,TT),ll-np.log(120)-4*np.log(B)
def feats(c,win): x=np.concatenate([np.sqrt(c[...,b]-c[...,a]+.375) for a,b in win],1).astype(np.float64); x=x.reshape(len(c)//4,4,-1); return (x-x.mean((0,1)))/(x.std((0,1))+1e-3)
def mstep(e,g,K):
    b=g@LG[:,:K]; b=b-b.mean(1,keepdims=True); f=b.reshape(-1,K); n_=len(f); G2=np.einsum('nkt,ti,tj->ij',g,LG[:,:K],LG[:,:K])*.75; C=np.linalg.solve(G2+n_*1e-3*np.eye(K),f.T@e.reshape(n_,-1)); mu=LG[:,:K]@C; mu=mu-mu.mean(0); r=(e-b@C).reshape(n_,-1); return mu,r
def fitcv(x,K=2,its=20,folds=4,sk=.1,seed=0):
    n=len(x); D=x.shape[2]; e=x-x.mean(1,keepdims=True); fo=np.random.default_rng(seed).permutation(n)%folds; Gp=np.zeros((n,4,TT)); L=np.zeros(n); MU=[]
    ref=None
    for f in range(folds):
        a=np.where(fo!=f)[0]; b=np.where(fo==f)[0]; ea=e[a]; W=np.einsum('nki,nkj->ij',ea,ea)/(3*len(a)); m=x[a].mean(1); Bc=4*np.cov(m.T); Li=np.linalg.inv(np.linalg.cholesky(.95*W+.05*np.eye(D))); ev,V=np.linalg.eigh(Li@Bc@Li.T); d=Li.T@V[:,0]; z=ea@d; amp=np.sqrt(max(12*(1-min(ev[0]+.3,.95)),.3)); z=z/z.std(); mu=np.outer((tt-.5)*amp,(W@d)/np.sqrt(d@W@d)); S=W.copy()
        for i in range(its):
            g,_=estep(ea,mu,S); mu,r=mstep(ea,g,K if i>3 else 1); S=r.T@r/(3*len(a)); S=(1-sk)*S+sk*np.diag(np.diag(S))
        if ref is None: ref=mu
        elif (mu*ref).sum()<(mu[::-1]*ref).sum(): mu=mu[::-1]     # time direction is arbitrary: align folds
        MU.append(mu); g,l=estep(e[b],mu,S); S0=(1-sk)*W+sk*np.diag(np.diag(W)); qd=lambda M:(-.5*np.einsum('nki,ij,nkj->n',e[b],np.linalg.inv(M),e[b])-1.5*np.linalg.slogdet(M)[1]); l=l+qd(S)-qd(S0); Gp[b]=g; L[b]=l
    return Gp,L,np.mean(MU,0)
if __name__=='__main__':
    import sys
    for mm in('mice1','mice2'):
        for s in(1,2,3,4):
            c=cum(load(mm,s)[0]); best=None
            for wn,win in(('0-250',((0,250),)),('2 windows',((0,125),(125,250)))):
                x=feats(c,win); y=x.reshape(4*N,-1)[np.random.default_rng(1).permutation(4*N)].reshape(x.shape); o=''
                for K in(1,2,4):
                    G,L,mu=fitcv(x,K); o+=f' | K{K} gain {L.mean():+.3f} +- {L.std()/N**.5:.3f}'
                    if best is None or L.mean()>best[0]: best=(L.mean(),G,wn,K)
                G1,L1,_=fitcv(y,1); G4,L4,_=fitcv(y,4); print(mm,s,wn,o,f'| shuffled K1 {L1.mean():+.3f} K4 {L4.mean():+.3f}',flush=True)
            G=best[1]; print('     best',best[2],'K',best[3],'info per trial %.3f nats'%(G*np.log(np.maximum(G,1e-12)*TT)).sum(-1).mean()); np.save(f'clk_{mm}_{s}.npy',G.reshape(4*N,TT).astype(np.float32))
