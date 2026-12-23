"""Cross-fitted session clock. Activity of a repeat = character mean + smooth drift curve(t) + noise. Curve = K Legendre polynomials x neurons, fitted by EM on the other characters; time posterior and log-likelihood ratio (against no drift) on characters not used in the fit.
clockcv(c) -> (4N x 25 posterior over time bins, held-out gain per character)"""
import numpy as np,itertools; from data import *; N=2748; B=3; TT=15; tt=(np.arange(TT)+.5)/TT; PM=np.array(list(itertools.permutations(range(5),3))); RP=3; LG=np.stack([np.polynomial.legendre.Legendre.basis(k)(2*tt-1) for k in range(1,6)],1)
lse=np.logaddexp.reduce; BS=(.15,.3,.45,.6,.8)
CF=np.array([[5*0+p[k]*B+w[k] for k in range(RP)] for p in PM for w in itertools.product(range(B),repeat=3)])   # every (round, position) of the 4 repeats: exact
def estep(e,mu,S):
    iS=np.linalg.inv(S); h=mu@iS; lp=(e@h.T-.5*(h*mu).sum(1)).astype(np.float32); sm=mu[CF].sum(1); bo=((1/6)*((sm@iS)*sm).sum(1)).astype(np.float32); n=len(e); g=np.zeros((n,RP,TT)); ll=np.zeros(n); I=[[np.where(CF[:,k]==t)[0] for t in range(TT)] for k in range(RP)]
    for i in range(0,n,300):
        l=lp[i:i+300]; a=l[:,0][:,CF[:,0]]+l[:,1][:,CF[:,1]]+l[:,2][:,CF[:,2]]+bo; m=a.max(1,keepdims=True); a=np.exp(a-m); z=a.sum(1,keepdims=True); ll[i:i+300]=np.log(z[:,0])+m[:,0]; a/=z
        for k in range(RP):
            for t in range(TT): g[i:i+300,k,t]=a[:,I[k][t]].sum(1)
    return g,ll-np.log(len(CF))
def feats(c,win): x=np.concatenate([np.sqrt(c[...,b]-c[...,a]+.375) for a,b in win],1).astype(np.float64); x=x.reshape(len(c)//4,4,-1); return (x-x.mean((0,1)))/(x.std((0,1))+1e-3)
def mstep(e,g,K):
    b=g@LG[:,:K]; b=b-b.mean(1,keepdims=True); f=b.reshape(-1,K); n_=len(f); G2=np.einsum('nkt,ti,tj->ij',g,LG[:,:K],LG[:,:K])*(2/3); C=np.linalg.solve(G2+n_*1e-3*np.eye(K),f.T@e.reshape(n_,-1)); mu=LG[:,:K]@C; mu=mu-mu.mean(0); r=(e-b@C).reshape(n_,-1); return mu,r
def fitcv(x,K=2,its=12,am=1.,folds=4,sk=.1,seed=0):
    n=len(x); D=x.shape[2]; e=x-x.mean(1,keepdims=True); fo=np.random.default_rng(seed).permutation(n)%folds; GB=np.zeros((len(BS),n,RP,TT),np.float32); LB=np.zeros((len(BS),n)); MU=[]
    ref=None
    for f in range(folds):
        a=np.where(fo!=f)[0]; b=np.where(fo==f)[0]; ea=e[a]; W=np.einsum('nki,nkj->ij',ea,ea)/(2*len(a)); m=x[a].mean(1); Bc=3*np.cov(m.T); Li=np.linalg.inv(np.linalg.cholesky(.95*W+.05*np.eye(D))); ev,V=np.linalg.eigh(Li@Bc@Li.T); d=Li.T@V[:,0]; z=ea@d; amp=np.sqrt(max(12*(1-min(ev[0]+.3,.95)),.3)); z=z/z.std(); mu=np.outer((tt-.5)*amp,(W@d)/np.sqrt(d@W@d)); S=W.copy()
        for i in range(its):
            g,_=estep(ea,mu,S); mu,r=mstep(ea,g,K if i>3 else 1); S=r.T@r/(2*len(a)); S=(1-sk)*S+sk*np.diag(np.diag(S))
        mu=mu*am
        if ref is None: ref=mu
        elif (mu*ref).sum()<(mu[::-1]*ref).sum(): mu=mu[::-1]     # time direction is arbitrary: align folds
        MU.append(mu); S0=(1-sk)*W+sk*np.diag(np.diag(W)); qd=lambda M:(-.5*np.einsum('nki,ij,nkj->n',e[b],np.linalg.inv(M),e[b])-1.*np.linalg.slogdet(M)[1])
        for ib,bb in enumerate(BS): m2=mu*bb; Sb=S+(1-bb*bb)*1.2*(mu.T@mu/TT); g,l=estep(e[b],m2,Sb); GB[ib][b]=g; LB[ib][b]=l+qd(Sb)-qd(S0)

    return GB,LB,np.mean(MU,0)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor as PP
    def job(a):
        mm,s=a; c=cum(load(mm,s)[0]); x=np.sqrt(c[...,250]+.375).astype(np.float64).reshape(N,4,-1)[:,:3]; x=(x-x.mean((0,1)))/(x.std((0,1))+1e-3); G,L,mu=fitcv(x,2,am=.9); i=L.mean(1).argmax(); g=G[i]; o=np.load(f'clk1/clk_{mm}_{s}.npy').reshape(N,4,TT)[:,:3]; f=(g*o).sum()>=(g[...,::-1]*o).sum(); return a,L.mean(1).round(3),g if f else g[...,::-1]
    with PP(4) as p:
        for a,l,g in p.map(job,[(m,s) for m in('mice1','mice2') for s in(4,1)]): print(a,l,flush=True); np.save(f'clk3_{a[0]}_{a[1]}.npy',g.reshape(3*N,TT).astype(np.float32))
