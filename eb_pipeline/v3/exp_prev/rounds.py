# label each training trial with one of 5 time blocks from slow drift (EM, shared covariance, the 4 repeats of a character must sit in 4 different blocks). Labels use 50-250 ms only; the across-day test uses 0-40 ms.
from ordlib import *
import itertools
np.set_printoptions(precision=2,suppress=True,linewidth=200)
m=sys.argv[1]; U=MICE[m]; X=raw_train(m); K=5; NC=12; PM=np.array(list(itertools.permutations(range(K),4))); rng=np.random.default_rng(0)
y=[np.concatenate([sq(x,10,30),sq(x,30,50)],-1) for x in X]; e=np.stack([sq(x,0,8) for x in X]); del X
y=[(q-q.mean((0,1))) for q in y]; mu_=[q.mean(1) for q in y]
IND=np.stack([(PM==k).any(1) for k in range(K)]); SEL=[[np.where(PM[:,r]==k)[0] for k in range(K)] for r in range(4)]
def estep(LL):
    J=sum(LL[:,r][:,PM[:,r]] for r in range(4)); mx=J.max(1,keepdims=True); P=np.exp(J-mx); Z=P.sum(1); P/=Z[:,None]; g=np.stack([np.stack([P[:,SEL[r][k]].sum(1) for k in range(K)],-1) for r in range(4)],1); return g,(np.log(Z)+mx[:,0]-np.log(120)).mean()
def ll(f,mu,iS): return np.einsum('nri,ij,kj->nrk',f,iS,mu,optimize=True)-.5*np.einsum('ki,ij,kj->k',mu,iS,mu)-(.5*np.einsum('nri,ij,nrj->nr',f,iS,f,optimize=True)-.5*np.linalg.slogdet(iS)[1])[...,None]
def fit(q,seed,it=40):
    n=len(q); rg=np.random.default_rng(seed); S=q.sum(1); W=np.einsum('nri,nrj->ij',q,q,optimize=True); Q=(S.T@S-W)/(12*n); C=sh(W/(4*n)); L=np.linalg.cholesky(np.linalg.inv(C)); w,V=np.linalg.eigh(L.T@Q@L); B=L@V[:,:NC]; f=q@B; p=f[...,:3]@rg.normal(size=3) if seed else f[...,0]
    rk=np.argsort(np.argsort(p.ravel())).reshape(p.shape)/p.size; g=np.eye(K)[np.clip((rk*K).astype(int),0,K-1)]*.6+.08
    for _ in range(it):
        nk=g.sum((0,1)); mu=np.einsum('nrk,nrd->kd',g,f)/nk[:,None]; Sg=np.einsum('nri,nrj->ij',f,f)/(4*n)-(mu.T*nk/(4*n))@mu; iS=np.linalg.inv(Sg+1e-6*np.eye(NC)); g,l=estep(ll(f,mu,iS))
    return (B,mu,iS),l
G=[]; h=rng.permutation(N); A,Bx=h[:N//2],h[N//2:]
for s in range(4):
    r=(y[s]-.85*np.mean([mu_[q] for q in range(4) if q!=s],0)[:,None]).astype(np.float64); r-=r.mean((0,1)); best=None
    for sd in range(4):
        M,l=fit(r[A],sd); _,te=estep(ll(r[Bx]@M[0],M[1],M[2])); best=(te,M) if best is None or te>best[0] else best
    M=best[1]; f=r[A]@M[0]; i0=np.linalg.inv(np.einsum('nri,nrj->ij',f,f)/(4*len(A))); f=r[Bx]@M[0]; nl=(-.5*np.einsum('nri,ij,nrj->nr',f,i0,f,optimize=True)+.5*np.linalg.slogdet(i0)[1]).sum(1).mean(); g,_=estep(ll(r@M[0],M[1],M[2])); G.append(g)
    print(m,'s',s+1,'held-out gain of block model over one Gaussian: %.3f nats per character | label certainty (chance .2) %.3f | block sizes'%(best[0]-nl,g.max(-1).mean()),g.sum((0,1))/N,flush=True)
np.save(f'G_{m}.npy',np.stack(G)); e-=e.mean((1,2),keepdims=True); R=e-e.mean(2,keepdims=True); L=np.linalg.cholesky(np.linalg.inv(sh(np.mean([np.cov(R[s].reshape(-1,U).T) for s in range(4)],0)))); z_=e@L
def best5(T5): return max(sum(T5[i,p[i]] for i in range(5)) for p in itertools.permutations(range(5)))/5**.5
for s in range(4):
    for q in range(s):
        a=np.einsum('nrk,nru->nku',G[s]-.2,z_[s]); b=np.einsum('nrk,nru->nku',G[q]-.2,z_[q]); f=lambda b:(lambda t:t.sum(0)/t.std(0)/N**.5)(np.einsum('nku,nju->nkj',a,b)); nu=[best5(f(b[rng.permutation(N)])) for _ in range(5)]; print(m,f's{q+1}-s{s+1} same-round match score: real %.1f, shuffled characters mean %.1f max %.1f'%(best5(f(b)),np.mean(nu),max(nu)),flush=True)
